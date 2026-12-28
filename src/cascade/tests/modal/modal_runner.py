"""
uv run modal run -m cascade.tests.modal.modal_runner
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import modal

if TYPE_CHECKING:
    from tvm_tirx.target import Target
    from tvm_tirx.ir import IRModule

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

@app.function(image=cuda_image, gpu="A100-80GB", cpu=8, memory=8192, timeout=3600)
def profile_model(model: IRModule, hardware: Target, func_name: str, train: dict, test: dict, param_specs: list):
    import numpy as np
    import tvm
    import tvm_tirx
    from cascade.simulator import Simulator

    gpu = tvm_tirx.cuda(0)
    params = [tvm_tirx.runtime.tensor(np.zeros(shape, dtype=dtype), device=gpu)
              for shape, dtype in param_specs]
    executable = tvm.compile(model, hardware, relax_pipeline=None)
    training = Simulator(model, hardware)
    held_out = Simulator(model, hardware)
    timings = {}
    for samples, sim in ((train, training), (test, held_out)):
        for length, tokens in samples.items():
            inputs = tvm_tirx.runtime.tensor(tokens, device=gpu), params
            timings[length] = sim.profile(func_name, inputs, executable=executable, repeats=7)
    return training.profiler.timings, timings


@app.function(image=cpu_image, cpu=8, memory=8192, timeout=3600)
def run_on_cpu():
    import contextlib
    import io

    import numpy as np
    import tvm
    import tvm_tirx
    from cascade.simulator import Simulator

    with contextlib.redirect_stdout(io.StringIO()):
        from cascade.tests.models import tiny_llama

    dev = tvm_tirx.cpu(0)
    param_specs = [([int(d) for d in param.shape], str(param.dtype))
                   for _, param in tiny_llama.named_params]
    params = [tvm_tirx.runtime.empty(shape, dtype=dtype, device=dev)
              for shape, dtype in param_specs]
    target = tiny_llama.target
    vocab = tiny_llama.model_config.vocab_size
    model = tiny_llama.mod.clone()
    embed = model.get_global_var("embed")
    reachable = {embed, *tvm.relax.analysis.all_global_vars(model[embed])}
    for gv, _ in tiny_llama.mod.functions_items():
        if gv not in reachable:
            del model[gv]
    model = tvm.relax.get_pipeline("opt_llm", target=target)(model)
    print("Optimized model; profiling on GPU", flush=True)
    train_lengths = (1, 50, 100, 256, 768, 2047)
    test_lengths = sorted({prompt_len for prompt_len, _ in REQUESTS})
    rng = np.random.default_rng(0)
    train = {n: rng.integers(0, vocab, size=n, dtype=np.int32) for n in train_lengths}
    test = {n: rng.integers(0, vocab, size=n, dtype=np.int32) for n in test_lengths}
    samples, measured = profile_model.remote(model, target, "embed", train, test, param_specs)
    sim = Simulator(model, target)
    sim.func_name = "embed"
    sim.profiler.timings = samples
    inputs = {n: (tvm_tirx.runtime.tensor(tokens, device=dev), params)
              for n, tokens in (train | test).items()}
    sim.e2e_timings = [(inputs[n], measured[n]) for n in train]
    sim.learn()
    print(f"embed: fitted {', '.join(sim.regressions)}", flush=True)
    return {"embed": [(n, "train" if n in train else "test", measured[n],
                       sim.predict("embed", inputs[n])) for n in inputs]}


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
