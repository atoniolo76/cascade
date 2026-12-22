"""Replay Relax VM calls on CPU using fitted GPU timings."""

from dataclasses import dataclass
from math import isfinite
from time import perf_counter, sleep

import tvm

from cascade_vm.model import compile_for_cpu_stub
from cascade_vm.perf_model import KernelPerfModel
from cascade_vm.profiler import tensor_metadata, vm_storage_request_bytes


@dataclass(frozen=True)
class SimulatorConfig:
    hardware_utilization: float = 1.0
    simulate_delays: bool = False
    output_shape_override: tuple[int, ...] | None = None
    gpu_count: int = 1
    topology: str = "single"

    def __post_init__(self):
        if not isfinite(self.hardware_utilization) or self.hardware_utilization <= 0:
            raise ValueError("hardware_utilization must be finite and positive")
        if self.output_shape_override is not None and any(
            type(dim) is not int or dim < 0 for dim in self.output_shape_override
        ):
            raise ValueError("output_shape_override dimensions must be nonnegative integers")
        if self.gpu_count != 1 or self.topology != "single":
            raise NotImplementedError("Only single-GPU simulation is supported")


@dataclass
class KernelSummary:
    calls: int = 0
    predicted_us: float = 0.0


@dataclass
class SimulationResult:
    simulated_e2e_ms: float
    raw_kernel_sum_ms: float
    wall_clock_ms: float
    num_kernel_calls: int
    peak_alloc_bytes: int
    per_kernel_summary: dict[str, KernelSummary]
    output_shape: tuple[int, ...]


class _SimulationInstrument:
    def __init__(self, perf_model):
        self.perf_model = perf_model
        self.reset()

    def reset(self):
        self.peak_alloc_bytes = 0
        self.summary: dict[str, KernelSummary] = {}

    def observe_call(self, func, func_name, before_run, ret_value, *args):
        if not before_run:
            if func_name == "vm.builtin.alloc_storage":
                self.peak_alloc_bytes += vm_storage_request_bytes(args)
            return
        if func_name.startswith("vm.builtin."):
            return

        shapes, dtypes = tensor_metadata(args)
        name = str(func_name)
        duration_us = self.perf_model.predict_kernel_us(name, shapes, dtypes)
        if name not in self.summary:
            self.summary[name] = KernelSummary()
        self.summary[name].calls += 1
        self.summary[name].predicted_us += duration_us


class CascadeVMSimulator:
    """Execute a no-op-kernel VM and estimate single-GPU request latency."""

    def __init__(
        self, ir_module, perf_model: KernelPerfModel, config: SimulatorConfig | None = None
    ):
        self.config = config if config is not None else SimulatorConfig()
        self.perf_model = perf_model
        self.device = tvm.cpu(0)
        self.vm = tvm.relax.VirtualMachine(compile_for_cpu_stub(ir_module), self.device)
        self._instrument = _SimulationInstrument(perf_model)
        self.vm.set_instrument(self._instrument.observe_call)
        self._forward = self.vm["forward"]

    def run(self, input_ids, weights):
        """Replay a batched forward pass using CPU tensors in exported parameter order."""
        shape = tuple(input_ids.shape)
        if len(shape) != 2 or min(shape) < 1:
            raise ValueError("input_ids must have positive batch and sequence dimensions")
        batch_size, seq_len = shape
        self._instrument.reset()
        start = perf_counter()
        output = self._forward(input_ids, *weights)
        summary = self._instrument.summary
        num_calls = sum(kernel.calls for kernel in summary.values())
        raw_us = sum(kernel.predicted_us for kernel in summary.values())
        e2e_ms = self.perf_model.predict_e2e_ms(raw_us, num_calls, batch_size, seq_len)
        e2e_ms /= self.config.hardware_utilization

        output_shape = self.config.output_shape_override
        if output_shape is None:
            output_shape = tuple(output.shape)
        if self.config.simulate_delays:
            remaining_s = e2e_ms / 1_000 - (perf_counter() - start)
            if remaining_s > 0:
                sleep(remaining_s)

        return SimulationResult(
            simulated_e2e_ms=e2e_ms,
            raw_kernel_sum_ms=raw_us / 1_000,
            wall_clock_ms=(perf_counter() - start) * 1_000,
            num_kernel_calls=num_calls,
            peak_alloc_bytes=self._instrument.peak_alloc_bytes,
            per_kernel_summary=summary,
            output_shape=output_shape,
        )
