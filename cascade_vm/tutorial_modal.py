"""Run TVM's optimize_llm.py tutorial on a Modal A100 and record data for KernelPerfModel.

    modal run -m cascade_vm.tutorial_modal

TVM is built from source at TVM_COMMIT because the tutorial imports tvm_tirx, which
the nightly wheel used by cascade_vm.modal_runner does not provide.
"""

import json
from pathlib import Path

import modal

TVM_REPO = "https://github.com/atoniolo76/tvm"
TVM_COMMIT = "b6db7ba"
HF_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
TVM_DIR = "/opt/tvm"
WEIGHTS_DIR = "/opt/tinyllama"
TUTORIAL = f"{TVM_DIR}/docs/how_to/tutorials/optimize_llm.py"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "results" / "tutorial_llm" / "profile.json"

PREFILL_TRAIN = [16, 32, 64, 128, 256, 512, 1024, 2048]
PREFILL_TEST = [24, 96, 192, 384, 768, 1536]
DECODE_TRAIN_DEPTHS = [16, 64, 256, 1024, 2000]
DECODE_TEST_DEPTHS = [32, 128, 512, 1536]
# (prompt tokens, generated tokens); prompt lengths are all profiled prefill shapes.
REQUESTS = [(16, 32), (16, 512), (128, 128), (512, 256), (1024, 64), (1536, 256), (96, 1024)]
CONCURRENT_REQUESTS = [(128, 64), (1024, 64)]
STREAM_COUNTS = [1, 2, 4, 8]

app = modal.App("cascade-vm-tutorial-llm")


def _build_tvm():
    import subprocess

    subprocess.run(
        f"""set -e
        git clone {TVM_REPO} {TVM_DIR}
        cd {TVM_DIR}
        git checkout {TVM_COMMIT}
        git submodule update --init --recursive
        cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
            -DPython_EXECUTABLE=$(which python) \
            -DTVM_TIRX_USE_LLVM=llvm-config-18 -DTVM_TIRX_USE_CUDA=ON \
            -DTVM_TIRX_USE_Z3=OFF -DTVM_TIRX_USE_RUST=OFF
        cmake --build build --parallel 16
        """,
        shell=True,
        check=True,
        executable="/bin/bash",
    )


def _download_weights():
    from huggingface_hub import snapshot_download

    snapshot_download(HF_MODEL, local_dir=WEIGHTS_DIR)


base_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "build-essential", "wget", "gnupg", "zlib1g-dev", "libzstd-dev")
    .apt_install("libxml2-dev", "libedit-dev")
    .run_commands(
        "wget -qO- https://apt.llvm.org/llvm-snapshot.gpg.key > /etc/apt/trusted.gpg.d/llvm.asc",
        "echo 'deb https://apt.llvm.org/jammy/ llvm-toolchain-jammy-18 main' "
        "> /etc/apt/sources.list.d/llvm.list",
        "apt-get update && apt-get install -y llvm-18-dev libpolly-18-dev",
    )
    .pip_install(
        "cmake",
        "ninja",
        "apache-tvm-ffi==0.1.16",
        "apache-tvm-ffi-orcjit",
        "cuda-bindings==12.8.0",
        "numpy",
        "ml_dtypes",
        "safetensors",
        "transformers<5",
        "sentencepiece",
        "jinja2",
        "huggingface_hub",
    )
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .run_function(_build_tvm, cpu=16, memory=32768)
    .run_function(_download_weights)
    .env(
        {
            "PYTHONPATH": f"{TVM_DIR}/python:{TVM_DIR}/3rdparty/tvm-tirx/python:/root",
            "TVM_TIRX_LIBRARY_PATH": f"{TVM_DIR}/build/lib",
        }
    )
)
image = base_image.add_local_python_source("cascade_vm")


def _run_tutorial(generate=True, executable=None):
    """Run the tutorial with local weights and optionally skip the generation demo."""
    import runpy
    import tempfile

    source = Path(TUTORIAL).read_text()
    placeholder = "HF_WEIGHT_PATH = None\n"
    if source.count(placeholder) != 1:
        raise RuntimeError("Tutorial weight path placeholder not found")
    source = source.replace(placeholder, f'HF_WEIGHT_PATH = Path("{WEIGHTS_DIR}")\n')
    if not generate:
        weights, demo = source.split("# Deploy the compiled model", 1)
        source = weights + "IS_IN_CI = True\n\n# Deploy the compiled model" + demo
    if executable is not None and executable.exists():
        definitions, export = source.split("# Export the model to Relax IRModule", 1)
        _, inference = export.split("vm = relax.VirtualMachine(ex, dev)\n", 1)
        names = json.loads(executable.with_suffix(".json").read_text())
        source = (
            definitions
            + "model_config = LlamaConfig()\n"
            + f"named_params = dict.fromkeys({names!r})\n"
            + f"ex = tvm_tirx.runtime.load_module({str(executable)!r})\n"
            + "vm = relax.VirtualMachine(ex, dev)\n"
            + inference
        )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "optimize_llm.py"
        path.write_text(source)
        return runpy.run_path(str(path))


@app.function(image=image, gpu="A100-80GB", cpu=8, memory=32768, timeout=3600)
def profile_tutorial_on_gpu(warmup=3, repeats=10, request_repeats=3):
    import contextlib
    import io
    import subprocess
    import threading
    from statistics import median
    from time import perf_counter

    import numpy as np
    import tvm
    import tvm_ffi
    import tvm_tirx
    from tvm_ffi import Shape

    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        ns = _run_tutorial()
    tutorial_stdout = stdout.getvalue()
    print(tutorial_stdout)

    # profiler.py looks up tensor classes on tvm.runtime, which moved to tvm_tirx.runtime;
    # without this alias it records empty shapes for every call.
    tvm.runtime.Tensor = tvm_tirx.runtime.Tensor
    from cascade_vm.profiler import VMProfilerInstrument, measure_e2e_gpu

    dev, ex, params = ns["dev"], ns["ex"], ns["params"]
    nd_view = ns["nd_view_func"]
    add_sequence, begin, end = (
        ns["add_sequence_func"],
        ns["begin_forward_func"],
        ns["end_forward_func"],
    )
    popn = tvm_ffi.get_global_func("vm.builtin.kv_state_popn")
    rng = np.random.default_rng(0)
    vocab = ns["model_config"].vocab_size

    def tokens(length):
        return tvm_tirx.runtime.tensor(
            rng.integers(0, vocab, size=(length,), dtype=np.int32), device=dev
        )

    class Session:
        """One VM plus one KV cache holding a single sequence."""

        def __init__(self):
            self.vm = tvm.relax.VirtualMachine(ex, dev)
            self.cache = self.vm["create_tir_paged_kv_cache"](
                Shape([1]), Shape([2048]), Shape([2048]), Shape([16])
            )
            add_sequence(self.cache, 0)
            self.depth = 0

        def forward(self, func_name, ids):
            hidden = self.vm["embed"](ids, params)
            hidden = nd_view(hidden, Shape([1, hidden.shape[0], hidden.shape[1]]))
            begin(self.cache, Shape([0]), Shape([ids.shape[0]]))
            logits, _ = self.vm[func_name](hidden, self.cache, params)
            end(self.cache)
            self.depth += ids.shape[0]
            return logits

        def rewind(self, depth):
            popn(self.cache, 0, self.depth - depth)
            self.depth = depth

        def fill(self, depth):
            self.rewind(0)
            if depth:
                self.forward("prefill", tokens(depth))
                dev.sync()

    clean, profiled = Session(), Session()
    instrument = VMProfilerInstrument(dev, sync_per_kernel=True)
    profiled.vm.set_instrument(instrument.__call__)

    def measure_step(phase, length, depth, split):
        func_name, ids = phase, tokens(length)
        clean.fill(depth)

        def step():
            clean.forward(func_name, ids)
            clean.rewind(depth)

        e2e = measure_e2e_gpu({"step": step}, "step", (), dev, warmup=warmup, repeats=repeats)
        profiled.fill(depth)
        for _ in range(2):
            profiled.rewind(depth)
            instrument.reset()
            profiled.forward(func_name, ids)
            dev.sync()
        if not any(event["input_shapes"] for event in instrument.kernel_events):
            raise RuntimeError("Instrumentation recorded no tensor shapes")
        return {
            "phase": phase,
            "split": split,
            "batch_size": 1,
            "seq_len": length,
            "cache_depth": depth,
            **{f"e2e_ms_{name}": value for name, value in e2e.items()},
            "peak_alloc_bytes": instrument.peak_alloc_bytes,
            "kernel_events": instrument.kernel_events,
        }

    steps = []
    for split, lengths, depths in (
        ("train", PREFILL_TRAIN, DECODE_TRAIN_DEPTHS),
        ("test", PREFILL_TEST, DECODE_TEST_DEPTHS),
    ):
        steps += [measure_step("prefill", length, 0, split) for length in lengths]
        steps += [measure_step("decode", 1, depth, split) for depth in depths]

    def run_request(session, prompt_len, new_tokens, sample, stream=None):
        """The tutorial's prefill/decode loop with a fixed number of generated tokens."""
        session.rewind(0)
        ids = prompt_ids[prompt_len]
        func_name = "prefill"
        for _ in range(new_tokens + 1):
            logits = session.forward(func_name, ids)
            if sample:
                token = ns["sample_token"](logits)
                ids = tvm_tirx.runtime.tensor(np.array([token], dtype=np.int32), device=dev)
            else:
                dev.sync(stream)
                ids = prompt_ids[1]
            func_name = "decode"

    lengths = {1} | {p for p, _ in REQUESTS + CONCURRENT_REQUESTS}
    prompt_ids = {length: tokens(length) for length in lengths}

    requests = []
    for prompt_len, new_tokens in REQUESTS:
        row = {"prompt_len": prompt_len, "new_tokens": new_tokens}
        for key, sample in (("sampled_ms", True), ("model_only_ms", False)):
            run_request(clean, prompt_len, new_tokens, sample)
            times = []
            for _ in range(request_repeats):
                dev.sync()
                start = perf_counter()
                run_request(clean, prompt_len, new_tokens, sample)
                dev.sync()
                times.append((perf_counter() - start) * 1000)
            row[key] = median(times)
        requests.append(row)

    def on_streams(count, instrumented):
        """Build one session per new CUDA stream."""
        workers = []
        for _ in range(count):
            stream = dev.create_raw_stream()
            dev.set_raw_stream(stream)
            session = Session()
            profiler = None
            if instrumented:
                profiler = VMProfilerInstrument(dev, sync_per_kernel=True)
                session.vm.set_instrument(profiler.__call__)
            workers.append((stream, session, profiler))
        dev.set_raw_stream(0)
        return workers

    def run_concurrently(workers, prompt_len, new_tokens, num_requests):
        barrier = threading.Barrier(len(workers) + 1)
        latencies, errors = [], []

        def work(stream, session, profiler):
            try:
                dev.set_raw_stream(stream)
                run_request(session, prompt_len, new_tokens, False, stream)
                if profiler:
                    profiler.reset()
                barrier.wait()
                for _ in range(num_requests):
                    start = perf_counter()
                    run_request(session, prompt_len, new_tokens, False, stream)
                    latencies.append((perf_counter() - start) * 1000)
            except BaseException as exc:
                errors.append(exc)
                barrier.abort()

        threads = [threading.Thread(target=work, args=worker) for worker in workers]
        for thread in threads:
            thread.start()
        with contextlib.suppress(threading.BrokenBarrierError):
            barrier.wait()
        start = perf_counter()
        for thread in threads:
            thread.join()
        wall_ms = (perf_counter() - start) * 1000
        if errors:
            raise errors[0]
        return wall_ms, median(latencies)

    concurrency = []
    for count in STREAM_COUNTS:
        workers = on_streams(count, instrumented=False)
        for prompt_len, new_tokens in CONCURRENT_REQUESTS:
            runs = [
                run_concurrently(workers, prompt_len, new_tokens, 4) for _ in range(request_repeats)
            ]
            concurrency.append(
                {
                    "streams": count,
                    "prompt_len": prompt_len,
                    "new_tokens": new_tokens,
                    "requests_per_stream": 4,
                    "wall_ms": median(run[0] for run in runs),
                    "request_latency_ms": median(run[1] for run in runs),
                }
            )

    # What the unchanged instrumentation records when the work is not on the default stream.
    stream_profiles = []
    for count in [0, *STREAM_COUNTS]:
        if count:
            workers = on_streams(count, instrumented=True)
        else:
            session = Session()
            profiler = VMProfilerInstrument(dev, sync_per_kernel=True)
            session.vm.set_instrument(profiler.__call__)
            workers = [(None, session, profiler)]
        for prompt_len, new_tokens in CONCURRENT_REQUESTS:
            if count:
                run_concurrently(workers, prompt_len, new_tokens, 1)
            else:
                run_request(workers[0][1], prompt_len, new_tokens, False)
                workers[0][2].reset()
                run_request(workers[0][1], prompt_len, new_tokens, False)
            events = [event for _, _, profiler in workers for event in profiler.kernel_events]
            kernel_us = sum(e["duration_us"] for e in events if not e["is_builtin"])
            builtin_us = sum(e["duration_us"] for e in events if e["is_builtin"])
            stream_profiles.append(
                {
                    "streams": count,
                    "prompt_len": prompt_len,
                    "new_tokens": new_tokens,
                    "kernel_sum_ms_per_request": kernel_us / 1000 / len(workers),
                    "builtin_sum_ms_per_request": builtin_us / 1000 / len(workers),
                }
            )

    return {
        "tvm_commit": TVM_COMMIT,
        "gpu": {"name": dev.device_name, "compute_capability": dev.compute_version},
        "nvidia_smi": subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"],
            capture_output=True,
            text=True,
        ).stdout,
        "tutorial_stdout": tutorial_stdout,
        "steps": steps,
        "requests": requests,
        "concurrency": concurrency,
        "stream_profiles": stream_profiles,
    }


@app.local_entrypoint()
def main(output: str = str(DEFAULT_OUTPUT), warmup: int = 3, repeats: int = 10):
    results = profile_tutorial_on_gpu.remote(warmup, repeats)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, separators=(",", ":")) + "\n")
    print(results["tutorial_stdout"][-600:])
    print(f"Saved tutorial profile to {path}")
