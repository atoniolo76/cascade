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

app = modal.App("cascade-vm-tutorial-llm")
cascade_volume = modal.Volume.from_name("cascade", create_if_missing=True)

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
    )


cpu_image = _configure_image(
    modal.Image.from_registry("ubuntu:22.04", add_python="3.12"),
    use_cuda=False,
).pip_install("matplotlib", "pandas", "seaborn").add_local_python_source("cascade")
cuda_image = _configure_image(
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.12",
    ),
    use_cuda=True,
).add_local_python_source("cascade")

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

    # Create separate Simulator objects to generate profiling data for training and store e2e held-out timings
    training = Simulator(model, hardware)
    held_out = Simulator(model, hardware)

    # Loop over all training samples and profile the function
    for tokens in train.values():
        inputs = tvm_tirx.runtime.tensor(tokens, device=gpu), params
        training.profile(func_name, inputs, executable=executable)

    # Loop over all held-out samples and profile the function to generate e2e timings for accuracy comparison
    for tokens in test.values():
        inputs = tvm_tirx.runtime.tensor(tokens, device=gpu), params
        held_out.profile(func_name, inputs, executable=executable)

    return training, held_out


@app.function(
    image=cpu_image,
    cpu=8,
    memory=8192,
    timeout=3600,
    volumes={"/cascade": cascade_volume},
)
def run_on_cpu():
    import contextlib
    import io

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn
    import tvm
    import tvm_tirx

    with contextlib.redirect_stdout(io.StringIO()):
        from cascade.tests.models import tiny_llama

    dev = tvm_tirx.cpu(0)
    param_specs = [([int(d) for d in param.shape], str(param.dtype))
                   for _, param in tiny_llama.named_params]
    # The simulator host has no GPU and never runs real kernels, so parameters are zero-filled placeholders
    # (the VM only checks their shapes and dtypes); no weights are loaded.
    params = [tvm_tirx.runtime.empty(shape, dtype=dtype, device=dev)
              for shape, dtype in param_specs]

    target = tiny_llama.target
    vocab = tiny_llama.model_config.vocab_size
    model = tiny_llama.mod.clone()
    embed = model.get_global_var("embed")

    # Keep only functions in the graph of the "embed" function in the IR Module
    reachable = {embed, *tvm.relax.analysis.all_global_vars(model[embed])}
    for gv, _ in tiny_llama.mod.functions_items():
        if gv not in reachable:
            del model[gv]

    # Run the optimization pipeline on the tiny Llama model
    model = tvm.relax.get_pipeline("opt_llm", target=target)(model)

    print("Beginning GPU profiling", flush=True)

    # Fuzz inputs with varying token numbers for profiling of embedding layer
    train_lengths = (1, 50, 100, 256, 768, 2047)
    test_lengths = (16, 96, 128, 512, 1024, 1536)
    rng = np.random.default_rng(0)
    # For each prompt length, generate a list of random integer values within the model's vocabulary size
    train = {}
    for length in train_lengths:
        train[length] = rng.integers(0, vocab, size=length, dtype=np.int32)
    test = {}
    for length in test_lengths:
        test[length] = rng.integers(0, vocab, size=length, dtype=np.int32)

    # Run the profiler via a GPU Modal function on the training and test data
    training, held_out = profile_model.remote(model, target, "embed", train, test, param_specs)

    inputs = {}
    for length, tokens in train.items():
        inputs[length] = (tvm_tirx.runtime.tensor(tokens, device=dev), params)
    for length, tokens in test.items():
        inputs[length] = (tvm_tirx.runtime.tensor(tokens, device=dev), params)

    print("Beginning regression model training", flush=True)

    # Run the training recipe for fitting regression models on per-kernel timings and 
    # whole function exection
    training.learn()

    rows = []
    # Run predict() function on training inputs and compare to e2e timings from profiling
    for func_input_shape, measured_e2e_time in training.e2e_timings:
        length = int(func_input_shape[0].shape[0])
        predicted = training.predict("embed", inputs[length])
        rows.append(("train", measured_e2e_time, predicted))

    # Run predict() function on held-out inputs and compare to uninstrumented e2e timings
    for func_input_shape, measured_e2e_time in held_out.e2e_timings:
        length = int(func_input_shape[0].shape[0])
        predicted = training.predict("embed", inputs[length])
        rows.append(("test", measured_e2e_time, predicted))

    # Render results in a scatterplot
    results = {"embed": rows}
    for name, result_rows in results.items():
        frame = pd.DataFrame(result_rows, columns=("split", "measured", "predicted"))
        frame["error_pct"] = 100 * abs(frame["predicted"] / frame["measured"] - 1)
        axis = seaborn.scatterplot(data=frame, x="measured", y="predicted", hue="split", style="split")
        limit = max(frame["measured"].max(), frame["predicted"].max())
        axis.plot((0, limit), (0, limit), "k--", alpha=0.5)
        for index, split in enumerate(("train", "test")):
            mape = frame.loc[frame["split"] == split, "error_pct"].mean()
            axis.text(0.02, 0.98 - index * 0.06, f"{split} MAPE: {mape:.2f}%", transform=axis.transAxes)
        axis.set(title=f"{name}: measured vs. simulated time", xlabel="GPU time (ms)", ylabel="Simulated time (ms)")
        figure = axis.get_figure()
        figure.tight_layout()
        output_path = f"/cascade/{name}_timings.png"
        figure.savefig(output_path)
        plt.close(figure)
        print(f"Saved plot to {output_path}")

    cascade_volume.commit()
    return results


@app.local_entrypoint()
def main():
    run_on_cpu.remote()
    print("Plots are saved in the Modal volume 'cascade' at /cascade.")
