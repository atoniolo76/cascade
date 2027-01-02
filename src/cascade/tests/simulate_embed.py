"""
uv run modal run -m cascade.tests.simulate_embed
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from cascade.tests.modal.modal_runner import (
    app,
    cascade_volume,
    cpu_image,
    cuda_image,
)

if TYPE_CHECKING:
    from tvm_tirx.target import Target
    from tvm_tirx.ir import IRModule


@app.function(image=cuda_image, gpu="A100-80GB", cpu=8, memory=8192, timeout=3600)
def profile_model(
    model: IRModule,
    hardware: Target,
    func_name: str,
    train: dict,
    test: dict,
    param_specs: list,
):
    import numpy as np
    import tvm
    import tvm_tirx
    from cascade.simulator import Simulator

    gpu = tvm_tirx.cuda(0)
    params = [
        tvm_tirx.runtime.tensor(np.zeros(shape, dtype=dtype), device=gpu)
        for shape, dtype in param_specs
    ]
    executable = tvm.compile(model, hardware, relax_pipeline=None)

    # Create separate Simulator objects to generate profiling data for training and store e2e held-out timings
    training = Simulator(model, hardware)
    held_out = Simulator(model, hardware)

    # Loop over all training samples and profile the function
    for input_shape in train.values():
        training.profile(
            func_name, input_shape, executable=executable, params=params, repeats=10
        )

    # Loop over all held-out samples and profile the function to generate e2e timings for accuracy comparison
    for input_shape in test.values():
        held_out.profile(
            func_name, input_shape, executable=executable, params=params, repeats=10
        )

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

    import tvm
    import tvm_tirx
    from cascade.tests.seaborn.data_analysis import analyze_and_render_timings

    with contextlib.redirect_stdout(io.StringIO()):
        from cascade.tests.models import tiny_llama

    param_specs = [
        ([int(dim) for dim in param.shape], str(param.dtype))
        for _, param in tiny_llama.named_params
    ]
    cpu = tvm_tirx.cpu(0)
    params = [
        tvm_tirx.runtime.empty(shape, dtype=dtype, device=cpu)
        for shape, dtype in param_specs
    ]

    target = tiny_llama.target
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

    # Profile varying input lengths using shapes only; Simulator materializes inputs.
    train_lengths = (1, 50, 100, 256, 768, 2047)
    test_lengths = (16, 96, 128, 512, 1024, 1536)
    train = {length: [(length,)] for length in train_lengths}
    test = {length: [(length,)] for length in test_lengths}

    # Run the profiler via a GPU Modal function on the training and test data
    training, held_out = profile_model.remote(
        model, target, "embed", train, test, param_specs
    )

    print("Beginning regression model training", flush=True)

    # Run the training recipe for fitting regression models on per-kernel timings and 
    # whole function exection
    training.learn("embed", params=params)

    rows = []
    # Run predict() function on training inputs and compare to e2e timings from profiling
    for input_shape, measured_e2e_time in training.e2e_timings["embed"]:
        predicted = training.predict("embed", input_shape, params=params)
        rows.append(("train", measured_e2e_time, predicted))

    # Run predict() function on held-out inputs and compare to uninstrumented e2e timings
    for input_shape, measured_e2e_time in held_out.e2e_timings["embed"]:
        predicted = training.predict("embed", input_shape, params=params)
        rows.append(("test", measured_e2e_time, predicted))

    results = {"embed": rows}
    for name, result_rows in results.items():
        output_path = f"/cascade/{name}_timings.png"
        mape_by_split = analyze_and_render_timings(name, result_rows, output_path)
        for split in ("train", "test"):
            print(f"{name} {split} MAPE: {mape_by_split[split]:.2f}%", flush=True)
        print(f"Saved plot to {output_path}")

    cascade_volume.commit()
    return results


@app.local_entrypoint()
def main():
    run_on_cpu.remote()
    print("Plots are saved in the Modal volume 'cascade' at /cascade.")
