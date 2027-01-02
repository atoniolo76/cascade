"""
uv run modal run -m cascade.tests.simulate_forward
"""

from __future__ import annotations
from dataclasses import dataclass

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
    train_sequences: dict,
    test_sequences: dict,
    param_specs: list,
    kv_cache_specs: list | None = None,
):
    import numpy as np
    import tvm
    import tvm_tirx
    import tvm_ffi
    from tvm_ffi import Shape
    from tvm import relax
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

    # Set a top-level boolean for whether KV-cache is needed for this particular function
    # TODO: now that this function is prefill only, need to handle prefill when kv_cache is off
    kv_cache = None
    if kv_cache_specs is not None:
        kv_cache_on = True
    else:
        kv_cache_on = False

    # TODO: a lot of this LLM logic could be abstracted away into the simulator later
    # TODO: make tutorial doing ai-agent optimization of routing policies on sglang using art-chat-4m
    # as a dataset
    if kv_cache_on:
        vm = relax.VirtualMachine(executable, gpu)

        # Create references to the built-in functions for managing KV state
        add_sequence_func = tvm_ffi.get_global_func("vm.builtin.kv_state_add_sequence")
        begin_forward_func = tvm_ffi.get_global_func("vm.builtin.kv_state_begin_forward")
        end_forward_func = tvm_ffi.get_global_func("vm.builtin.kv_state_end_forward")

        # Get the hidden size from the model
        embed_ty = model["prefill"].params[0].ty 
        hidden_size = int(embed_ty.shape.values[-1])
    
    # Loop over all training sequences and profile the function
    for seq_id, sequence in train_sequences.items():
        if kv_cache_on:
            # Use a fresh cache for each sequence; this cache is configured for one sequence.
            kv_cache = vm["create_tir_paged_kv_cache"](*kv_cache_specs)
            add_sequence_func(kv_cache, seq_id)

        # Loop over each request input_shape in a sequence/session. Prompt lengths are assumed
        # to be the new prompt's length only and not contain the length of the cached sequence.
        for input_shape in sequence:
            if kv_cache_on:
                # Begin the forward pass preparation for the KV cache object
                # TODO: can update the simulator types from Any to Shape if this is used across TVM and VM runtime/ffi
                begin_forward_func(kv_cache, Shape([seq_id]), Shape([input_shape[0]])) # input_shape[0] corresponds to length

                # The shape input to "prefill" and "decode" is the Shape of the hidden_states rather than the prompt length from input_shape 
                training.profile(
                    func_name, [(1, input_shape[0], hidden_size)], executable=executable, params=params, kv_cache=kv_cache, repeats=10
                )

                # Need to run post-processing function of KV cache
                end_forward_func(kv_cache)
            else: 
                training.profile(
                    func_name, [input_shape], executable=executable, params=params, kv_cache=kv_cache, repeats=10
                )

    # Loop over all held-out sequences and profile the function
    for seq_id, sequence in test_sequences.items():
        if kv_cache_on:
            # Use a fresh cache for each sequence; this cache is configured for one sequence.
            kv_cache = vm["create_tir_paged_kv_cache"](*kv_cache_specs)
            add_sequence_func(kv_cache, seq_id)

        # Loop over each request input_shape in a sequence/session. Prompt lengths are assumed
        # to be the new prompt's length only and not contain the length of the cached sequence.
        for input_shape in sequence:
            if kv_cache_on:
                # Begin the forward pass preparation for the KV cache object
                # TODO: can update the simulator types from Any to Shape if this is used across TVM and VM runtime/ffi
                begin_forward_func(kv_cache, Shape([seq_id]), Shape([input_shape[0]])) # input_shape[0] corresponds to length

                # The shape input to "prefill" and "decode" is the Shape of the hidden_states rather than the prompt length from input_shape 
                held_out.profile(
                    func_name, [(1, input_shape[0], hidden_size)], executable=executable, params=params, kv_cache=kv_cache, repeats=10
                )

                # Need to run post-processing function of KV cache
                end_forward_func(kv_cache)
            else: 
                held_out.profile(
                    func_name, [input_shape], executable=executable, params=params, kv_cache=kv_cache, repeats=10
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
    from tvm_ffi import Shape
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

    # Fetch functions for embed, prefill, and decode
    embed = model.get_global_var("embed")
    prefill = model.get_global_var("prefill")
    decode = model.get_global_var("decode")

    # Run the optimization pipeline on the tiny Llama model
    model = tvm.relax.get_pipeline("opt_llm", target=target)(model)

    print("Beginning GPU profiling", flush=True)

    # Profile varying prompt lengths in sequences in order to profile model performance with KV caching
    train_lengths = (1, 5, 10, 25, 75, 200) # total sequence len = 1580
    train_sequences = dict()
    for seq_id in range(5):
        train_sequences[seq_id] = []
        for prompt_length in train_lengths:
            train_sequences[seq_id].append((prompt_length * (seq_id + 1),))

    # Create held-out test values for final trained simulator evaluation
    test_lengths = (2, 4, 15, 50, 100, 150) # total sequence len = 1605
    test_sequences = dict()
    for seq_id in range(5):
        test_sequences[seq_id] = []
        for prompt_length in test_lengths:
            test_sequences[seq_id].append((prompt_length * (seq_id + 1),))
    
    # Profile embed function. Run via a Modal GPU function on the training and test data
    embed_training, embed_held_out = profile_model.remote(
        model, target, "embed", train_sequences, test_sequences, param_specs
    )

    # TODO: allow for specifying existing simulators into profile
    # Run regression learning for the embed simulator
    embed_training.learn("embed", params=params)

    rows = []
    # Run predict() function on held-out inputs and compare to uninstrumented e2e timings
    for input_shape, measured_e2e_time in embed_held_out.e2e_timings["embed"]:
        predicted = embed_training.predict("embed", input_shape, params=params)
        rows.append(("test", measured_e2e_time, predicted))

    # Define the specs for the kv-cache object
    kv_cache_specs = [
        Shape([1]),  # max_batch_size=1
        Shape([2048]),  # max_total_seq_len=2048 (max total sequence len is 1605 from test_sequences data generation)
        Shape([2048]),  # prefill_chunk_size=2048 (max number of tokens that can be prefilled in one call)
        Shape([16]),  # page_size=16
    ]

    # Profile prefill function
    prefill_training, prefill_held_out = profile_model.remote(
        model, target, "prefill", train_sequences, test_sequences, param_specs, kv_cache_specs
    )

@app.local_entrypoint()
def main():
    run_on_cpu.remote()
    print("Plots are saved in the Modal volume 'cascade' at /cascade.")