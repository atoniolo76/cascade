from dataclasses import dataclass
from typing import Any
from tvm.relax import VMInstrumentReturnKind
import tvm
from time import perf_counter_ns

@dataclass
class Profiler:
    # maps function names to lists of tuples containing an input shape (any) and the runtime duration in ms (float)
    timings: dict[str, list[tuple[Any, float]]]
    # marks current start time in between instrument calls
    start: int

    def __init__(self, func_symbols: list[str]):
        self.timings = {func_symbol: [] for func_symbol in func_symbols}

    # Callable method by VM for runtime instrumentation before and after each "call" operation
    def __call__(self, func, func_symbol, before_run, ret_value, *args):
        # If the timings dict does not already have func_symbol as a key,
        # then the function being called does not appear in the IRModule,
        # so it does not need to be profiled.
        # TODO: need to handle is_host_func functions in stitching together of kernel timings
        if func_symbol not in self.timings:
            return VMInstrumentReturnKind.NO_OP

        tensors = []
        for arg in args:
            if isinstance(arg, tvm.runtime.Tensor):
                tensors.append(arg) 

        # Distinguish using a list of input shapes across all Tensor inputs
        shapes = [tuple(t.shape) for t in tensors]

        if before_run:
            # Timestamp the current time before the function is executed
            self.start = perf_counter_ns()
        else:
            # Get the delta in time from the start of the function call and convert to ms
            time_diff = (perf_counter_ns() - self.start) / 1000000

            # If there are no tensors in the input, then key the timing by "None"
            if len(shapes) == 0:
                self.timings[func_symbol].append((None, time_diff))
            # Distinguish the timing by the input shape so that the simulator can 
            # effectively model a kernel's execution time based on varying input shapes
            else:
                self.timings[func_symbol].append((shapes, time_diff))