from dataclasses import dataclass
from typing import Any
from tvm.relax import VMInstrumentReturnKind
from cuda.bindings import runtime
import tvm
import tvm_ffi
import tvm_tirx
from time import perf_counter_ns

@dataclass
class Profiler:
    # maps function names to lists of tuples containing an input shape (any) and the runtime duration in ms (float)
    timings: dict[str, list[tuple[Any, float]]]
    # holds a handle to the CUDA device being profiled (used for getting the RelaxVM's CUDA stream context)
    device: tvm_tirx.cuda
    # marks current start time in between instrument calls
    start: int
    # keep mapping of functions to timing events in order to get the elapsed timings once all stream operations have finished executing
    # removes synchronization overhead from getting the elapsed timing per kernel, which could impact end-to-end timing accuracy
    events: dict[str, list[tuple[Any, runtime.cudaEvent_t, runtime.cudaEvent_t | None]]]

    def __init__(self, func_symbols: list[str]):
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

        tensors = []
        for arg in args:
            if isinstance(arg, tvm.runtime.Tensor):
                tensors.append(arg) 

        # Distinguish using a list of input shapes across all Tensor inputs
        shapes = [tuple(t.shape) for t in tensors]

        # Get the current CUDA stream
        stream = tvm_ffi.get_raw_stream(self.device)      

        if before_run:
            # Create a "start" event before this function executes
            start = start_time_event(stream)
            # If there are no tensors in the input, then simply key the timing by "None"
            # TODO: actually key it
            self.events[func_symbol].append((None, start, None))
        else:
            # Create a "stop" event now that the function has finished executing
            stop = stop_time_event(stream)
            # Find the tuple in the list corresponding to the current shape
            for tup in self.events[func_symbol]:
                # TODO: figure out how to have multiple shapes
                if tup[0] == shapes:
                    # Set the stop event
                    tup[2] = stop

    # Gather all of the event timings once the stream has completed all work for the calling function ("forward", "prefill", "decode")
    def gather_timings(self):
        # Loop through all of the functions in events
        for key, recorded_events in self.events.items:
            # Loop through all of the recorded shapes and their timings
            for tup in recorded_events:
                elapsed_time = runtime.cudaEventElapsedTime(tup[1], tup[2])
                self.timings[key].append((tup[0], elapsed_time))
        

# Helper functions for pushing an event onto the CUDA stream for timing purposes

def start_time_event(stream: runtime.cudaStream_t):
    # Create the "start" event that preceeds a function's execution
    start: runtime.cudaEvent_t
    runtime.cudaEventCreate(start)

    # Push the "start" event onto the current stream
    runtime.cudaEventRecord(start, stream)

    # Return reference to the created "start" event in order to call cudaEventElapsedTime later
    return start

def stop_time_event(stream: runtime.cudaStream_t):
    # Create the "stop" event that proceeds a function's execution
    stop: runtime.cudaEvent_t
    runtime.cudaEventRecord(stop)

    # Push the "stop" event onto the current stream
    runtime.cudaEventRecord(stop, stream)

    # Return reference to the created "stop" event in order to call cudaEventElapsedTime later
    return stop