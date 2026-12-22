"""VM call instrumentation and uninstrumented latency measurement."""

from math import prod
from statistics import mean, median
from time import perf_counter_ns

import numpy as np
from tvm import runtime

_TENSOR_TYPES = tuple(
    cls for name in ("Tensor", "NDArray") if (cls := getattr(runtime, name, None)) is not None
)


def tensor_metadata(args):
    tensors = [arg for arg in args if isinstance(arg, _TENSOR_TYPES)]
    return [tuple(arg.shape) for arg in tensors], [str(arg.dtype) for arg in tensors]


def vm_storage_request_bytes(args):
    # Relax lowering sends a one-dimensional shape whose length is in bytes.
    return int(args[1][0])


class VMProfilerInstrument:
    """Collect one record per VM call, without retaining input or output tensors."""

    def __init__(self, dev, sync_per_kernel=True):
        self.dev = dev
        self.sync_per_kernel = sync_per_kernel
        self.reset()

    def reset(self):
        self._events = []
        self._pending = []
        self._next_call_idx = 0
        self.storage_alloc_bytes = 0

    @property
    def kernel_events(self):
        return sorted(self._events, key=lambda event: event["call_idx"])

    @property
    def peak_alloc_bytes(self):
        """Upper bound on live VM-owned storage, excluding weights and allocator padding.

        VM allocation requests are observable, but storage releases are not reliably
        exposed by the callback. Tensor views of storage do not add to this estimate.
        """
        return self.storage_alloc_bytes

    def __call__(self, func, func_name, before_run, ret_value, *args):
        if before_run:
            shapes, dtypes = tensor_metadata(args)
            event = {
                "call_idx": self._next_call_idx,
                "func_name": str(func_name),
                "input_shapes": shapes,
                "input_dtypes": dtypes,
                "is_builtin": func_name.startswith("vm.builtin."),
            }
            self._next_call_idx += 1
            if self.sync_per_kernel:
                self.dev.sync()
            self._pending.append((event, perf_counter_ns()))
            return

        if self.sync_per_kernel:
            self.dev.sync()
        end = perf_counter_ns()
        event, start = self._pending.pop()
        event["duration_us"] = (end - start) / 1_000
        if func_name == "vm.builtin.alloc_storage":
            event["storage_alloc_bytes"] = vm_storage_request_bytes(args)
            self.storage_alloc_bytes += event["storage_alloc_bytes"]
        elif func_name == "vm.builtin.alloc_tensor":
            dtype = np.dtype(str(ret_value.dtype))
            event["tensor_view_bytes"] = prod(ret_value.shape) * dtype.itemsize
        self._events.append(event)


def measure_e2e_gpu(vm, func_name, args, dev, warmup=3, repeats=10):
    """Measure synchronized wall-clock latency on a fresh, uninstrumented VM.

    TVM 0.26's VM does not support removing a callback with set_instrument(None).
    Pass a VM instance that has not had an instrument attached.
    """
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be nonnegative and repeats must be positive")

    forward = vm[func_name]
    for _ in range(warmup):
        forward(*args)
    dev.sync()

    times_ms = []
    for _ in range(repeats):
        start = perf_counter_ns()
        forward(*args)
        dev.sync()
        times_ms.append((perf_counter_ns() - start) / 1_000_000)

    return {
        "median": median(times_ms),
        "mean": mean(times_ms),
        "min": min(times_ms),
        "p95": float(np.percentile(times_ms, 95)),
    }
