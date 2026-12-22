"""Compare the CPU simulator with real GPU measurements on held-out input shapes."""

import argparse
import json
from pathlib import Path

from cascade_vm.perf_model import KernelPerfModel, profile_shape

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
DEFAULT_PROFILE = RESULTS_DIR / "cascade_vm_gpu_profile.json"
DEFAULT_OUTPUT = RESULTS_DIR / "cascade_vm_benchmark.json"


def split_shapes(profile_data, test_shapes=None):
    """Return a reproducible split independent of measured GPU latencies."""
    pairs = [profile_shape(row) for row in profile_data["per_shape"]]
    available = set(pairs)
    if len(available) != len(pairs):
        raise ValueError("Benchmark requires one profile entry per shape")
    if len(available) < 2:
        raise ValueError("At least two profiled shapes are required for a held-out comparison")
    if test_shapes is None:
        test_shapes = profile_data.get("test_shapes")
    if test_shapes is None:
        ordered = sorted(available, key=lambda shape: (shape[0] * shape[1], *shape))
        candidates = ordered[1:-1] if len(ordered) > 2 else ordered[1:]
        count = max(1, len(ordered) // 3)
        test = {candidates[i * len(candidates) // (count + 1)] for i in range(1, count + 1)}
    else:
        test = {tuple(shape) for shape in test_shapes}
        if not test or not test < available:
            raise ValueError("Held-out shapes must be a nonempty proper subset of profiled shapes")
    return sorted(available - test), sorted(test)


def run_benchmark(profile_data, test_shapes=None):
    import numpy as np
    import tvm

    from cascade_vm.model import QwenStyleConfig, export_ir_module
    from cascade_vm.simulator import CascadeVMSimulator, SimulatorConfig

    train, test = split_shapes(profile_data, test_shapes)
    perf_model = KernelPerfModel().fit(profile_data, train_shapes=train)
    config = QwenStyleConfig(**profile_data["config"])
    ir_module, params = export_ir_module(config)
    simulator = CascadeVMSimulator(ir_module, perf_model)
    weights = [
        tvm.runtime.empty(spec.shape, dtype=str(spec.dtype), device=simulator.device)
        for _, spec in params
    ]

    def inputs(shape):
        return tvm.runtime.tensor(np.zeros(shape, dtype=np.int32), device=simulator.device)

    comparisons = []
    for row in profile_data["per_shape"]:
        shape = profile_shape(row)
        gpu_ms = float(row["e2e_ms_median"])
        if not np.isfinite(gpu_ms) or gpu_ms <= 0:
            raise ValueError(f"GPU e2e latency for {shape} must be finite and positive")
        simulated = simulator.run(inputs(shape), weights)
        abs_err_ms = abs(simulated.simulated_e2e_ms - gpu_ms)
        comparisons.append(
            {
                "batch_size": shape[0],
                "seq_len": shape[1],
                "split": "test" if shape in test else "train",
                "gpu_e2e_ms": gpu_ms,
                "simulated_e2e_ms": simulated.simulated_e2e_ms,
                "abs_err_ms": abs_err_ms,
                "rel_err_pct": 100 * abs_err_ms / gpu_ms,
                "cpu_sim_wall_ms": simulated.wall_clock_ms,
                "speedup": gpu_ms / simulated.wall_clock_ms,
            }
        )

    delay_row = max(comparisons, key=lambda row: row["simulated_e2e_ms"] - row["cpu_sim_wall_ms"])
    delay_shape = profile_shape(delay_row)
    paced_simulator = CascadeVMSimulator(
        ir_module, perf_model, SimulatorConfig(simulate_delays=True)
    )
    paced = paced_simulator.run(inputs(delay_shape), weights)
    return {
        "gpu": profile_data.get("gpu"),
        "config": profile_data["config"],
        "train_shapes": train,
        "test_shapes": test,
        "comparisons": comparisons,
        "delay_check": {
            "batch_size": delay_shape[0],
            "seq_len": delay_shape[1],
            "simulated_e2e_ms": paced.simulated_e2e_ms,
            "unpaced_wall_ms": delay_row["cpu_sim_wall_ms"],
            "paced_wall_ms": paced.wall_clock_ms,
            "met_simulated_duration": paced.wall_clock_ms >= paced.simulated_e2e_ms,
            "baseline_cpu_over_budget": delay_row["cpu_sim_wall_ms"] >= paced.simulated_e2e_ms,
        },
    }


def print_report(report):
    print(
        f"{'B':>4} {'S':>6}  {'Split':<5} {'GPU e2e (ms)':>13} {'Sim e2e (ms)':>13}"
        f" {'Abs Err (ms)':>13} {'Rel Err (%)':>12} {'CPU Sim Wall (ms)':>18} {'Speedup':>9}"
    )
    for row in report["comparisons"]:
        print(
            f"{row['batch_size']:4d} {row['seq_len']:6d}  {row['split']:<5}"
            f" {row['gpu_e2e_ms']:13.3f} {row['simulated_e2e_ms']:13.3f}"
            f" {row['abs_err_ms']:13.3f} {row['rel_err_pct']:12.2f}"
            f" {row['cpu_sim_wall_ms']:18.3f} {row['speedup']:8.2f}x"
        )
    delay = report["delay_check"]
    print(
        f"Delay check (B={delay['batch_size']}, S={delay['seq_len']}):"
        f" target {delay['simulated_e2e_ms']:.3f} ms,"
        f" unpaced {delay['unpaced_wall_ms']:.3f} ms, paced {delay['paced_wall_ms']:.3f} ms"
    )
    if delay["baseline_cpu_over_budget"]:
        print("Unpaced CPU replay already exceeded the simulated duration on this shape.")


def _parse_shape(value):
    try:
        batch_size, seq_len = (int(dim) for dim in value.lower().split("x"))
        if min(batch_size, seq_len) < 1:
            raise ValueError
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive BxS shape, e.g. 2x32") from exc
    return batch_size, seq_len


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE, help="GPU profiling JSON")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="benchmark report JSON")
    parser.add_argument(
        "--test-shape",
        action="append",
        type=_parse_shape,
        help="hold out this BxS shape; repeatable",
    )
    args = parser.parse_args(argv)
    if not args.profile.is_file():
        parser.error(f"GPU profile not found: {args.profile}")
    profile = json.loads(args.profile.read_text())
    report = run_benchmark(profile, test_shapes=args.test_shape)
    print_report(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved benchmark report to {args.output}")


if __name__ == "__main__":
    main()
