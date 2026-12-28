"""
uv run modal run -m cascade.tests.modal.modal_runner
"""

from __future__ import annotations

import modal

TVM_REPO = "https://github.com/atoniolo76/tvm"
TVM_COMMIT = "b6db7ba"
TVM_DIR = "/opt/tvm"

REQUESTS = [
    (16, 32),
    (16, 512),
    (128, 128),
    (512, 256),
    (1024, 64),
    (1536, 256),
    (96, 1024),
]

app = modal.App("cascade-vm-tutorial-llm")

if not modal.is_local():
    # Register every TVM IR type before Modal unpickles IRModule/Target/Simulator arguments and results.
    import tvm  # noqa: F401
    import tvm_tirx  # noqa: F401
    import tvm.relax  # noqa: F401
    import tvm.s_tir  # noqa: F401


def _build_tvm(use_cuda: bool):
    import subprocess

    subprocess.run(
        f"""set -e
        git clone {TVM_REPO} {TVM_DIR}
        cd {TVM_DIR}
        git checkout {TVM_COMMIT}
        git submodule update --init --recursive
        cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
            -DPython_EXECUTABLE=$(which python) \
            -DTVM_TIRX_USE_LLVM=llvm-config-18 \
            -DTVM_TIRX_USE_CUDA={"ON" if use_cuda else "OFF"} \
            -DTVM_TIRX_USE_Z3=OFF -DTVM_TIRX_USE_RUST=OFF
        cmake --build build --parallel 16
        """,
        shell=True,
        check=True,
        executable="/bin/bash",
    )


def _configure_image(image, use_cuda):
    return (
        image
        .apt_install("git", "build-essential", "wget", "gnupg", "zlib1g-dev", "libzstd-dev")
        .apt_install("libxml2-dev", "libedit-dev")
        .run_commands(
            "wget -qO- https://apt.llvm.org/llvm-snapshot.gpg.key "
            "> /etc/apt/trusted.gpg.d/llvm.asc",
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
            "scikit-learn"
        )
        .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
        .run_function(
            _build_tvm,
            kwargs={"use_cuda": use_cuda},
            cpu=16,
            memory=32768,
        )
        .env(
            {
                "CI": "false",
                "PYTHONPATH": f"{TVM_DIR}/python:{TVM_DIR}/3rdparty/tvm-tirx/python:/root",
                "TVM_TIRX_LIBRARY_PATH": f"{TVM_DIR}/build/lib",
            }
        )
        .add_local_python_source("cascade")
    )


cpu_image = _configure_image(
    modal.Image.from_registry("ubuntu:22.04", add_python="3.12"),
    use_cuda=False,
)
cuda_image = _configure_image(
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.12",
    ),
    use_cuda=True,
)

def prepare_inputs(vm, inputs):
    from tvm_ffi import Shape
    from cascade.tests.models.tiny_llama import (
        add_sequence_func, begin_forward_func, end_forward_func, nd_view_func,
    )

    func_name, ids, params, prefix = inputs
    if func_name == "embed":
        return ids, params
    cache = vm["create_tir_paged_kv_cache"](Shape([1]), Shape([2048]), Shape([2048]), Shape([16]))
    add_sequence_func(cache, 0)
    if prefix is not None:
        hidden = vm["embed"](prefix, params)
        hidden = nd_view_func(hidden, Shape([1, *hidden.shape]))
        begin_forward_func(cache, Shape([0]), Shape([prefix.shape[0]]))
        vm["prefill"](hidden, cache, params)
        end_forward_func(cache)
    hidden = vm["embed"](ids, params)
    hidden = nd_view_func(hidden, Shape([1, *hidden.shape]))
    begin_forward_func(cache, Shape([0]), Shape([ids.shape[0]]))
    return hidden, cache, params


@app.function(image=cuda_image, gpu="A100-80GB", cpu=8, memory=8192, timeout=3600)
def profile_model(train: dict, test: dict):
    import contextlib
    import io

    import numpy as np
    import tvm
    import tvm_tirx
    from cascade.simulator import Simulator

    with contextlib.redirect_stdout(io.StringIO()):
        from cascade.tests.models import tiny_llama

    hardware = tiny_llama.target
    pipeline = tvm.relax.get_pipeline("opt_llm", target=hardware)
    model = None

    # Keep the optimized IR for CPU replay while compiling through the tutorial's pipeline.
    def optimize(mod):
        nonlocal model
        model = pipeline(mod)
        return model

    gpu = tvm_tirx.cuda(0)
    params = [
        tvm_tirx.runtime.tensor(np.zeros(tuple(param.shape), dtype=str(param.dtype)), device=gpu)
        for _, param in tiny_llama.named_params
    ]
    executable = tvm.compile(tiny_llama.mod, hardware, relax_pipeline=optimize)
    print("Compiled full model on GPU", flush=True)
    tokens = {n: tvm_tirx.runtime.tensor(ids, device=gpu) for n, ids in (train | test).items()}
    results = {}
    for func_name in ("embed", "prefill", "decode"):
        sim = Simulator(model, hardware)
        timings = {}
        for n in tokens:
            inputs = ((func_name, tokens[1], params, tokens[n]) if func_name == "decode"
                      else (func_name, tokens[n], params, None))
            timings[n] = sim.profile(
                func_name, inputs, executable=executable, repeats=7,
                prepare=prepare_inputs, instrument=n in train,
            )
        print(f"{func_name}: profiled {len(train)} workloads", flush=True)
        results[func_name] = sim.profiler.timings, timings
    return model, hardware, results


@app.function(image=cpu_image, cpu=8, memory=8192, timeout=3600)
def run_on_cpu():
    import contextlib
    import io

    import numpy as np
    import tvm_tirx
    from cascade.simulator import Simulator

    with contextlib.redirect_stdout(io.StringIO()):
        from cascade.tests.models import tiny_llama

    dev = tvm_tirx.cpu(0)
    param_specs = [([int(d) for d in param.shape], str(param.dtype))
                   for _, param in tiny_llama.named_params]
    params = [tvm_tirx.runtime.empty(shape, dtype=dtype, device=dev)
              for shape, dtype in param_specs]
    vocab = tiny_llama.model_config.vocab_size
    train_lengths = (1, 50, 100, 256, 768, 2047)
    test_lengths = sorted({prompt_len for prompt_len, _ in REQUESTS})
    rng = np.random.default_rng(0)
    train = {n: rng.integers(0, vocab, size=n, dtype=np.int32) for n in train_lengths}
    test = {n: rng.integers(0, vocab, size=n, dtype=np.int32) for n in test_lengths}
    model, target, profiles = profile_model.remote(train, test)
    tokens = {n: tvm_tirx.runtime.tensor(ids, device=dev) for n, ids in (train | test).items()}
    results = {}
    for func_name, (samples, measured) in profiles.items():
        sim = Simulator(model, target)
        sim.func_name = func_name
        sim.profiler.timings = samples
        inputs = {
            n: (func_name, tokens[1], params, tokens[n]) if func_name == "decode"
            else (func_name, tokens[n], params, None) for n in tokens
        }
        sim.e2e_timings = [(inputs[n], measured[n]) for n in train]
        sim.learn(prepare=prepare_inputs)
        print(f"{func_name}: fitted {', '.join(sim.regressions)}", flush=True)
        no_tensor_calls = sum(not shapes for calls in samples.values() for shapes, _ in calls)
        print(f"{func_name}: {no_tensor_calls} profiled calls without tensor arguments", flush=True)
        results[func_name] = [
            (n, "train" if n in train else "test", measured[n],
             sim.predict(func_name, inputs[n], prepare=prepare_inputs)) for n in inputs
        ]
    return results


@app.local_entrypoint()
def main():
    from statistics import mean

    for name, rows in run_on_cpu.remote().items():
        print(f"{name:>8} {'tokens':>6} {'split':>5} {'GPU ms':>10} {'sim ms':>10} {'error %':>9}")
        for workload, split, measured, predicted in rows:
            error = 100 * abs(predicted / measured - 1)
            print(f"{'':>8} {workload:6d} {split:>5} {measured:10.6f} {predicted:10.6f} {error:9.2f}")
        for split in ("train", "test"):
            mape = mean(abs(predicted / measured - 1) for _, part, measured, predicted in rows
                        if part == split)
            print(f"{name} {split} MAPE: {100 * mape:.2f}%")
