from dataclasses import dataclass
from typing import Any
from tvm.relax import VMInstrumentReturnKind
from cuda.bindings import runtime
import tvm_ffi
import tvm_tirx
from tvm_tirx.ir import BaseFunc
from time import perf_counter_ns
from collections import deque

# Table mapping built-in function signatures to bools determining whether they only rely on the CPU host to execute
BUILTIN_HOST = {
    "vm.builtin.alloc_storage": False,
    "vm.builtin.to_device": False,
    "vm.builtin.ensure_zero_offset": False,
    "vm.builtin.read_if_cond": False,
    "vm.builtin.tensor_to_shape": False,
    "vm.builtin.invoke_closure": False,
    "vm.builtin.call_tir_dyn": False,
    "vm.builtin.initialize_default": False,
    "vm.builtin.alloc_tensor": False,
    "vm.builtin.alloc_shape_heap": True,
    "vm.builtin.match_prim_value": True,
    "vm.builtin.match_shape": True,
    "vm.builtin.make_prim_value": True,
    "vm.builtin.make_shape": True,
    "vm.builtin.check_tensor_info": True,
    "vm.builtin.check_shape_info": True,
    "vm.builtin.check_prim_value_info": True,
    "vm.builtin.check_string_info": True,
    "vm.builtin.check_tuple_info": True,
    "vm.builtin.check_func_info": True,
    "vm.builtin.make_closure": True,
    "vm.builtin.call_py_func": True,
    "vm.builtin.register_py_func": True,
    "vm.builtin.unregister_py_func": True,
    "vm.builtin.get_py_func": True,
    "vm.builtin.clear_py_func_registry": True,
    "vm.builtin.shape_of": True,
    "vm.builtin.copy": True,
    "vm.builtin.reshape": True,
    "vm.builtin.null_value": True,
    "vm.builtin.invoke_debug_func": True,
    "vm.builtin.tuple_getitem": True,
    "vm.builtin.tuple_reset_item": True,
    "vm.builtin.make_tuple": True,
}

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
    # maps function names to functions. used for host function lookup
    functions: dict[str, BaseFunc]

    def __init__(self, func_symbols: list[str], functions: dict[str, BaseFunc]):
        self.func_symbols = func_symbols
        self.device = None
        self.start = 0
        self.events = {func_symbol: [] for func_symbol in func_symbols}
        self.timings = {func_symbol: [] for func_symbol in func_symbols}
        self.functions = functions

    # Callable method by VM for runtime instrumentation before and after each "call" operation
    def __call__(self, func, func_symbol, before_run, ret_value, *args):
        # Check whether the function is a TVM function and retreive the function object if so
        built_in = tvm_ffi.get_global_func(func_symbol, allow_missing=True)
        # Variable to determine whether function is host-bound (i.e. doesn't require an accelerator device to execute)
        is_host_func = False
        # Check whether a function requires only the CPU host to execute when the function is a TVM built-in versus an IR module function
        if (built_in is not None and BUILTIN_HOST.get(func_symbol, False)) or (built_in is None and self.functions[func_symbol].attrs.get("tirx.is_host_func", False)):
            is_host_func = True

        # Check if it is a host function, which don't need to be profiled
        # as they will run normally during the execution of the simulator's VM
        if is_host_func:
            return VMInstrumentReturnKind.NO_OP
        # If a function is a built-in, which won't be registered in the IR module, 
        # register the function in the events and timing dict
        elif func_symbol not in self.timings and built_in is not None:
            self.events[func_symbol] = deque()
            self.timings[func_symbol] = []
        # If the timings dict does not already have func_symbol as a key,
        # then the function being called does not appear in the IRModule,
        # so it does not need to be profiled.
        elif func_symbol not in self.timings:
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
