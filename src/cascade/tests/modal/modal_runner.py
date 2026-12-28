"""
modal run -m cascade.tests.modal.modal_runner
"""

import modal
from tvm_tirx.target import Target
from tvm_tirx.ir import IRModule
from cascade.simulator import Simulator
import time

TVM_REPO = "https://github.com/atoniolo76/tvm"
TVM_COMMIT = "b6db7ba"
HF_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
TVM_DIR = "/opt/tvm"
WEIGHTS_DIR = "/opt/tinyllama"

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


def _download_weights():
    from huggingface_hub import snapshot_download

    snapshot_download(HF_MODEL, local_dir=WEIGHTS_DIR)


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
        .run_function(_download_weights)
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

# Run profiler on an A100 GPU
@app.function(image=cuda_image, gpu="A100-80GB", cpu=8, memory=8192, timeout=3600)
def profile_model(model: IRModule, hardware: Target, func_name: str, inputs: list) -> Simulator:
    from cascade import simulator

    # Create a Simulator object with simulate_delays toggled on
    sim = simulator.Simulator(model, hardware, True)

    for input in inputs:
        sim.profile(func_name, input)

    return sim


# Run simulator on a CPU machine with 8 cores and 8 GB of memory 
@app.function(image=cpu_image, cpu=8, memory=8192, timeout=3600)
def run_on_gpu():
    import contextlib
    import io

    import numpy as np
    import tvm
    import tvm_ffi
    import tvm_tirx
    from tvm_ffi import Shape
    from cascade import simulator

    model_stdout = io.StringIO()
    with contextlib.redirect_stdout(model_stdout):
        from cascade.tests.models import tiny_llama

    # Run the optimization pipeline on the tiny Llama model
    pipeline = tvm.relax.get_pipeline("opt_llm")
    optimized_mod = pipeline(tiny_llama.mod)

    # Fuzz inputs with varying token numbers for profiling of embedding layer
    inputs = list()
    inputs.append((tokens(1), tiny_llama.params))
    inputs.append((tokens(50), tiny_llama.params))
    inputs.append((tokens(100), tiny_llama.params))
    # Create a simulator VM by executing the profiler GPU function
    profile_start = time.time()
    # Run the profiler
    sim: simulator.Simulator = profile_model(optimized_mod, tiny_llama.target, "embed", inputs)
    profile_end = time.time()
    print("Executed model took: %d", profile_end - profile_start, " seconds")

    learn_start = time.time()
    # Learn the model of the LLM's execution
    sim.learn()
    learn_end = time.time()
    print("Process for learning regression of model execution duration took: %d", learn_start - learn_end, " seconds")

    # # Compile and optimize the tiny Llama model
    # ex = tvm.compile(
    #     tiny_llama.mod,
    #     tiny_llama.target,
    #     relax_pipeline=tvm.relax.get_pipeline("opt_llm", target=tiny_llama.target),
    # )
    dev, params = tiny_llama.dev, tiny_llama.params
    # nd_view = tiny_llama.nd_view_func
    # add_sequence = tiny_llama.add_sequence_func
    # begin_forward = tiny_llama.begin_forward_func
    # end_forward = tiny_llama.end_forward_func
    # popn = tvm_ffi.get_global_func("vm.builtin.kv_state_popn")

    rng = np.random.default_rng(0)
    vocab = tiny_llama.model_config.vocab_size

    # Helper to create a tensor from specified number of input tokens
    def tokens(length):
        return tvm_tirx.runtime.tensor(
            rng.integers(0, vocab, size=(length,), dtype=np.int32),
            device=dev,
        )

    class Session:
        def __init__(self):
            self.sim = sim
            # self.vm = tvm.relax.VirtualMachine(ex, dev)
            # self.cache = self.vm["create_tir_paged_kv_cache"](
            #     Shape([1]),
            #     Shape([2048]),
            #     Shape([2048]),
            #     Shape([16]),
            # )
            # add_sequence(self.cache, 0)
            # self.depth = 0

        def forward(self, func_name, ids) -> float:
            return self.sim.predict(func_name, ids, params)
            # hidden = self.vm["embed"](ids, params)
            # hidden = nd_view(hidden, Shape([1, hidden.shape[0], hidden.shape[1]]))
            # begin_forward(self.cache, Shape([0]), Shape([ids.shape[0]]))
            # logits, _ = self.vm[func_name](hidden, self.cache, params)
            # end_forward(self.cache)
            # self.depth += ids.shape[0]
            # return logits

        def rewind(self, depth):
            # popn(self.cache, 0, self.depth - depth)
            # self.depth = depth
            pass

    def run_request(session, prompt_len, new_tokens):
        session.rewind(0)
        ids = prompt_ids[prompt_len]
        duration = session.forward("embed", ids)
        # func_name = "prefill"
        # for _ in range(new_tokens + 1):
            # logits = session.forward(func_name, ids)
            # token = tiny_llama.sample_token(logits)
            # ids = tvm_tirx.runtime.tensor(
            #     np.array([token], dtype=np.int32),
            #     device=dev,
            # )
            #  func_name = "decode"
        # return session.depth

    prompt_lengths = {1} | {prompt_len for prompt_len, _ in REQUESTS}
    prompt_ids = {length: tokens(length) for length in prompt_lengths}
    session = Session()
    requests = []
    for prompt_len, new_tokens in REQUESTS:
        requests.append(
            {
                "prompt_len": prompt_len,
                "new_tokens": new_tokens,
                #"cache_depth": run_request(session, prompt_len, new_tokens),
                "embed_duration": run_request(session, prompt_len, new_tokens)
            }
        )

    return {
        "model_stdout": model_stdout.getvalue(),
        "requests": requests,
    }


@app.local_entrypoint()
def main():
    results = run_on_gpu.remote()
    print(results["model_stdout"][-600:])
    print(results["requests"])
