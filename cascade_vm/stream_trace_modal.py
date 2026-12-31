"""Run with python -m modal run -m cascade_vm.stream_trace_modal."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from cascade_vm.tutorial_modal import base_image

app = modal.App("cascade-tinyllama-stream-trace")
volume = modal.Volume.from_name("cascade")
trace_image = (
    base_image.pip_install("cupti-python==13.0.0", "nvtx==0.2.17")
    .apt_install("cuda-nsight-systems-12-8")
    .add_local_python_source("cascade_vm")
)


def collect(mode, repeats, executable):
    import contextlib
    import io
    from time import perf_counter_ns

    import numpy as np
    import tvm
    import tvm_ffi
    import tvm_tirx
    from cuda.bindings import runtime as cuda
    from tvm_ffi import Shape

    from cascade_vm.tutorial_modal import _run_tutorial

    with contextlib.redirect_stdout(io.StringIO()):
        ns = _run_tutorial(generate=False, executable=executable)
    if not executable.exists():
        ns["ex"].export_library(str(executable))
        executable.with_suffix(".json").write_text(json.dumps(list(ns["named_params"])))
    print(f"{mode}: executable ready", flush=True)
    dev, params = ns["dev"], ns["params"]
    vm = tvm.relax.VirtualMachine(ns["ex"], dev)
    cache = vm["create_tir_paged_kv_cache"](Shape([1]), Shape([2048]), Shape([2048]), Shape([16]))
    ns["add_sequence_func"](cache, 0)
    pop = tvm_ffi.get_global_func("vm.builtin.kv_state_popn")
    begin, end = ns["begin_forward_func"], ns["end_forward_func"]

    def hidden(length):
        ids = tvm_tirx.runtime.tensor(np.zeros(length, dtype=np.int32), device=dev)
        embedding = vm["embed"](ids, params)
        return ns["nd_view_func"](embedding, Shape([1, *embedding.shape]))

    def check(result):
        status, *values = result
        if status != cuda.cudaError_t.cudaSuccess:
            raise RuntimeError(status)
        return values[0] if values else None

    inputs = {n: hidden(n) for n in (1, 64, 128, 1024)}
    check(cuda.cudaDeviceSynchronize())
    records = []
    tracing = mode.startswith("cupti")
    kinds = []
    if tracing:
        from cupti import cupti

        kind = cupti.ActivityKind
        kinds = [kind.CONCURRENT_KERNEL]
        if mode == "cupti-full":
            kinds += [
                kind.MEMCPY,
                kind.MEMSET,
                kind.SYNCHRONIZATION,
                kind.CUDA_EVENT,
                kind.DRIVER,
            ]
            cupti.activity_enable_all_sync_records(1)

        def completed(activities):
            for activity in activities:
                entry = {"kind": kind(activity.kind).name}
                for key in (
                    "name",
                    "start",
                    "end",
                    "context_id",
                    "device_id",
                    "stream_id",
                    "correlation_id",
                    "event_id",
                    "cuda_event_id",
                    "cuda_event_sync_id",
                    "device_timestamp",
                    "bytes",
                    "copy_kind",
                    "cbid",
                    "thread_id",
                ):
                    if hasattr(activity, key):
                        entry[key] = getattr(activity, key)
                if activity.kind == kind.SYNCHRONIZATION:
                    entry["sync_type"] = cupti.ActivitySynchronizationType(activity.type).name
                records.append(entry)

        cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), completed)
        for activity_kind in kinds:
            cupti.activity_enable(activity_kind)

    instrument = None
    if mode == "callback":

        def instrument(*_):
            return None

    if mode in {"nvtx", "cupti-nvtx", "nsys-nvtx"}:
        import nvtx

        def instrument(_func, name, before, _result, *_args):
            if before:
                nvtx.push_range(name, domain="VM")
            else:
                nvtx.pop_range(domain="VM")

    measured_vm = vm
    if instrument is not None:
        measured_vm = tvm.relax.VirtualMachine(ns["ex"], dev)
        measured_vm.set_instrument(instrument)

    workloads = []
    for phase, length, depth in (
        ("prefill", 128, 0),
        ("prefill", 1024, 0),
        ("decode", 1, 64),
        ("decode", 1, 1024),
    ):
        if depth:
            begin(cache, Shape([0]), Shape([depth]))
            vm["prefill"](inputs[depth], cache, params)
            end(cache)
            check(cuda.cudaDeviceSynchronize())
        run = measured_vm[phase]
        marker = f"{phase}:{length}:{depth}"
        times = []
        windows = []
        for repeat in range(repeats + 8):
            if mode == "nsys-nvtx":
                nvtx.push_range(marker, domain="step")
            trace_start = cupti.get_timestamp() if tracing else None
            start = perf_counter_ns()
            begin(cache, Shape([0]), Shape([length]))
            run(inputs[length], cache, params)
            end(cache)
            check(cuda.cudaDeviceSynchronize())
            elapsed = perf_counter_ns() - start
            trace_end = cupti.get_timestamp() if tracing else None
            if mode == "nsys-nvtx":
                nvtx.pop_range(domain="step")
            if repeat >= 8:
                times.append(elapsed)
                windows.append([trace_start, trace_end])
            pop(cache, 0, length)
        if depth:
            pop(cache, 0, depth)
        workloads.append(
            dict(phase=phase, length=length, depth=depth, times=times, windows=windows)
        )
    if tracing:
        cupti.activity_flush_all(0)
        for activity_kind in kinds:
            cupti.activity_disable(activity_kind)
    return {"mode": mode, "workloads": workloads, "records": records}


@app.function(
    image=trace_image,
    gpu="A100-80GB",
    cpu=8,
    memory=32768,
    timeout=3600,
    volumes={"/cascade": volume},
)
def benchmark(repeats):
    modes = ["baseline", "callback", "cupti-kernel", "nvtx", "cupti-nvtx", "cupti-full"]
    results = {}
    with TemporaryDirectory() as directory:
        for mode in modes + ["nsys-nvtx"]:
            output = Path(directory) / f"{mode}.json"
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "cascade_vm.stream_trace_modal",
                mode,
                str(repeats),
                str(output),
                str(Path(directory) / "tinyllama.so"),
            ]
            if mode == "nsys-nvtx":
                nsys = shutil.which("nsys")
                if nsys is None:
                    nsys = next(Path("/opt/nvidia/nsight-systems").glob("*/bin/nsys"), None)
                if nsys is None:
                    print("Nsight Systems not installed; skipping")
                    continue
                cmd = [
                    str(nsys),
                    "profile",
                    "--trace=cuda,nvtx",
                    "--sample=none",
                    "--cpuctxsw=none",
                    "--force-overwrite=true",
                    "--output=/cascade/tinyllama-stream-trace",
                    *cmd,
                ]
            print(f"Running {mode}", flush=True)
            run = subprocess.run(cmd, check=mode != "nsys-nvtx")
            if run.returncode:
                print(f"Nsight Systems failed with exit status {run.returncode}")
                continue
            results[mode] = json.loads(output.read_text())
            Path(f"/cascade/tinyllama-stream-trace-{mode}.json").write_text(output.read_text())
            volume.commit()
    return results


@app.local_entrypoint()
def main(output: str, repeats: int = 25):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    Path(output).write_text(json.dumps(benchmark.remote(repeats)))


if __name__ == "__main__":
    mode, repeats, output, executable = sys.argv[1:]
    Path(output).write_text(json.dumps(collect(mode, int(repeats), Path(executable))))
