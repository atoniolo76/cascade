from dataclasses import dataclass
from typing import Any
from tvm.relax import VMInstrumentReturnKind
from cuda.bindings import runtime
import tvm_ffi
import tvm_tirx
from time import perf_counter_ns
from collections import deque

@dataclass
class Profiler:
    # maps function names to lists of tuples containing an input shape (any) and the runtime duration in ms (float)
    timings: dict[str, list[tuple[Any, float]]]
    # store the list of func_symbols
    func_symbols: list[str]
    # holds a handle to the CUDA device being profiled (used for getting the RelaxVM's CUDA stream context)
    device: tvm_tirx.cuda
    # marks current start time in between instrument calls
    start: int
    # keep mapping of functions to timing events in order to get the elapsed timings once all stream operations have finished executing
    # removes synchronization overhead from getting the elapsed timing per kernel, which could impact end-to-end timing accuracy
    events: dict[str, deque[tuple[Any, runtime.cudaEvent_t, runtime.cudaEvent_t | None]]]

    def __init__(self, func_symbols: list[str]):
        self.func_symbols = func_symbols
        self.device = None
        self.start = 0
        self.events = {func_symbol: [] for func_symbol in func_symbols}
        self.timings = {func_symbol: [] for func_symbol in func_symbols}

    # Callable method by VM for runtime instrumentation before and after each "call" operation
    def __call__(self, func, func_symbol, before_run, ret_value, *args):
        # If the timings dict does not already have func_symbol as a key,
        # then the function being called does not appear in the IRModule,
        # so it does not need to be profiled.
        # TODO: need to handle is_host_func functions in stitching together of kernel timings
        if func_symbol not in self.timings:
            return VMInstrumentReturnKind.NO_OP

        # Get the current CUDA stream
        stream = runtime.cudaStream_t(tvm_ffi.get_raw_stream(self.device))

        if before_run:
            shapes = [tuple(arg.shape) for arg in args if isinstance(arg, tvm_tirx.runtime.Tensor)]
            # Create a "start" event before this function executes
            start = start_time_event(stream)
            self.events[func_symbol].append([shapes, start, None])
        else:
            # Create a "stop" event now that the function has finished executing
            stop = stop_time_event(stream)

            # Get the most recently added tuple from the top of the events stack for this particular function and set the "stop" event
            self.events[func_symbol][-1][2] = stop

    # Gather all of the event timings once the stream has completed all work for the calling function ("forward", "prefill", "decode")
    def gather_timings(self):
        for func_symbol, events_stack in self.events.items():
            # Pop off event tuples and calculate the per-kernel timing while the events stack is non-empty
            while events_stack:
                input_shape, start, stop = events_stack.pop()
                (err,) = runtime.cudaEventSynchronize(stop)
                if err != runtime.cudaError_t.cudaSuccess:
                    raise RuntimeError(f"cudaEventSynchronize failed: {err}")
                err, elapsed_time = runtime.cudaEventElapsedTime(start, stop)
                if err != runtime.cudaError_t.cudaSuccess:
                    raise RuntimeError(f"cudaEventElapsedTime failed: {err}")
                self.timings[func_symbol].append((input_shape, elapsed_time))

                # Destroy the CUDA events
                (err,) = runtime.cudaEventDestroy(start)
                if err != runtime.cudaError_t.cudaSuccess:
                    raise RuntimeError(f"cudaEventDestroy failed: {err}")
                (err,) = runtime.cudaEventDestroy(stop)
                if err != runtime.cudaError_t.cudaSuccess:
                    raise RuntimeError(f"cudaEventDestroy failed: {err}")
                
# Helper functions for pushing an event onto the CUDA stream for timing purposes

def start_time_event(stream: runtime.cudaStream_t):
    # Create the "start" event that preceeds a function's execution
    err, start = runtime.cudaEventCreate()
    if err != runtime.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaEventCreate failed: {err}")

    # Push the "start" event onto the current stream
    (err,) = runtime.cudaEventRecord(start, stream)
    if err != runtime.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaEventRecord failed: {err}")

    # Return reference to the created "start" event in order to call cudaEventElapsedTime later
    return start

def stop_time_event(stream: runtime.cudaStream_t):
    # Create the "stop" event that proceeds a function's execution
    err, stop = runtime.cudaEventCreate()
    if err != runtime.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaEventCreate failed: {err}")

    # Push the "stop" event onto the current stream
    (err,) = runtime.cudaEventRecord(stop, stream)
    if err != runtime.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaEventRecord failed: {err}")

    # Return reference to the created "stop" event in order to call cudaEventElapsedTime later
    return stop
