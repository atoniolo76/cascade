"""Profile a random-weight Qwen-style model on Modal: modal run -m cascade_vm.modal_runner."""

import json
from pathlib import Path
from time import perf_counter

import modal

app = modal.App("cascade-vm-profiler")
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .pip_install(
        "mlc-ai-nightly-cu128==0.26.dev246",
        "apache-tvm-ffi==0.1.13",
        "cuda-bindings==12.8.0",
        "numpy",
        find_links="https://mlc.ai/wheels",
    )
    .add_local_python_source("cascade_vm")
)
DEFAULT_TRAIN_SHAPES = "1x16,1x64,1x256,2x32,2x128,4x64,4x256,8x32,8x128"
DEFAULT_TEST_SHAPES = "3x96,6x192,12x64,1x512"
DEFAULT_SHAPES = f"{DEFAULT_TRAIN_SHAPES},{DEFAULT_TEST_SHAPES}"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "results" / "cascade_vm_gpu_profile.json"


def _validate_shapes(shapes):
    shapes = list(shapes)
    if not shapes or any(
        len(shape) != 2 or any(type(dim) is not int or dim < 1 for dim in shape) for shape in shapes
    ):
        raise ValueError("Expected at least one pair of positive batch and sequence lengths")
    return shapes


def _parse_shapes(shapes):
    try:
        pairs = [tuple(map(int, shape.strip().lower().split("x"))) for shape in shapes.split(",")]
    except ValueError as exc:
        raise ValueError("Use comma-separated batch x sequence pairs, e.g. 1x32,4x64") from exc
    return _validate_shapes(pairs)


@app.function(image=image, gpu="A100-80GB", cpu=4, memory=8192, timeout=1800)
def profile_llm_on_gpu(config_dict, shapes_list, warmup=3, repeats=8):
    """Profile a dynamic CUDA VM executable across input shapes on one A100."""
    from dataclasses import asdict

    import numpy as np
    import tvm

    from cascade_vm.model import QwenStyleConfig, compile_for_cuda, export_ir_module
    from cascade_vm.profiler import VMProfilerInstrument, measure_e2e_gpu

    shapes = _validate_shapes(shapes_list)
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be nonnegative and repeats must be positive")
    config = QwenStyleConfig(**config_dict)
    dev = tvm.cuda()
    if not dev.exist:
        raise RuntimeError("TVM CUDA runtime could not find a GPU")

    start = perf_counter()
    ir_module, params_spec = export_ir_module(config)
    exe = compile_for_cuda(ir_module)
    e2e_vm = tvm.relax.VirtualMachine(exe, dev)
    profile_vm = tvm.relax.VirtualMachine(exe, dev)
    compilation_time_s = perf_counter() - start

    rng = np.random.default_rng(0)
    weights = []
    for name, spec in params_spec:
        values = rng.standard_normal(spec.shape, dtype=np.float32)
        values *= 0.02
        if name.endswith("norm.weight"):
            values += 1
        weights.append(tvm.runtime.tensor(values.astype(str(spec.dtype)), device=dev))

    per_shape = []
    for batch_size, seq_len in shapes:
        ids = rng.integers(0, config.vocab_size, size=(batch_size, seq_len), dtype=np.int32)
        args = (tvm.runtime.tensor(ids, device=dev), *weights)
        e2e = measure_e2e_gpu(e2e_vm, "forward", args, dev, warmup=warmup, repeats=repeats)

        profile_forward = profile_vm["forward"]
        instrument = VMProfilerInstrument(dev, sync_per_kernel=True)
        profile_vm.set_instrument(instrument.__call__)
        profile_forward(*args)
        dev.sync()
        instrument.reset()
        start = perf_counter()
        profile_forward(*args)
        dev.sync()
        profiled_total_ms = (perf_counter() - start) * 1000
        per_shape.append(
            {
                "batch_size": batch_size,
                "seq_len": seq_len,
                **{f"e2e_ms_{name}": value for name, value in e2e.items()},
                "profiled_total_ms": profiled_total_ms,
                "peak_alloc_bytes": instrument.peak_alloc_bytes,
                "kernel_events": instrument.kernel_events,
            }
        )

    return {
        "gpu": {
            "name": dev.device_name,
            "compute_capability": dev.compute_version,
            "total_global_memory_bytes": dev.total_global_memory,
            "multiprocessor_count": dev.multi_processor_count,
        },
        "config": asdict(config),
        "compilation_time_s": compilation_time_s,
        "peak_alloc_bytes_kind": "upper_bound_on_live_vm_storage_excluding_weights",
        "per_shape": per_shape,
    }


@app.local_entrypoint()
def main(
    shapes: str = DEFAULT_SHAPES,
    config_json: str = "{}",
    output: str = str(DEFAULT_OUTPUT),
    warmup: int = 3,
    repeats: int = 8,
):
    config = json.loads(config_json)
    if not isinstance(config, dict):
        raise ValueError("config_json must encode a JSON object")
    parsed_shapes = _parse_shapes(shapes)
    results = profile_llm_on_gpu.remote(config, parsed_shapes, warmup, repeats)
    if sorted(parsed_shapes) == sorted(_parse_shapes(DEFAULT_SHAPES)):
        results["test_shapes"] = _parse_shapes(DEFAULT_TEST_SHAPES)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved GPU profile to {path}")
