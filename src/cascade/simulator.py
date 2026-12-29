from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from cascade.profiler import Profiler
from tvm_tirx.ir import IRModule, BaseFunc
from tvm_tirx.ir.stmt import Evaluate
from tvm_tirx.target import Target
from sklearn.base import BaseEstimator
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from tvm import relax, runtime
from tvm_tirx import tirx
Executable = Any  # tvm.runtime.Executable is not exported by all TVM builds
from time import perf_counter_ns
from tvm.relax import VMInstrumentReturnKind
import time
import tvm
import tvm_tirx


@dataclass
class Simulator:
    # model is represented as an IRModule in order to use the RelaxVM for simulation.
    # Any pre-processing and compiler transformations should be applied before instantiating the simulator
    model: IRModule
    # stubbed_model holds a copy of the original model with stubbed functions for simulation on a CPU target
    stubbed_model: IRModule | None
    # stubbed_executable holds a copy of the Relax Executable that can be ran on the CPU simulation device
    stubbed_ex: Executable
    # simulate_delay is a toggle that, when, true will delay the VM's execution to simulate the expected end-to-end time
    simulate_delay: bool
    # The hardware accelerator type to be profiled live and then modeled (must be CUDA)
    hardware: Target
    # maps function names to functions of Relax, TensorIR, and External function types
    functions: dict[str, BaseFunc]
    # profiler holds map of function names to kernel timings
    profiler: Profiler
    # maps function names to a scikit-learn estimator of a per-kernel runtime duration (ms)
    regressions: dict[str, BaseEstimator]
    # contains a scikit-learn estimator of the function's end-to-end execution
    e2e_reg: BaseEstimator 
    # stores end-to-end timing of model. simulator supports only one run of the profiler at a time (ms)
    e2e_timings: list[tuple[Any, float]]
    # stores live simulation execution timings for predict()'s final timing artifact
    call_timings: list[float]
    # TODO: simulator only supports modeling one type of function per-model, like a forward pass or prefill call
    # Create multiple simulators if you want to simulate various types of functions (prefill vs decode for example)
    func_name: str

    def __init__(self, model: IRModule, hardware: Target, simulate_delay: bool = False):
        self.model = model
        self.hardware = hardware
        self.simulate_delay = simulate_delay
        self.stubbed_model = None
        self.call_timings = list()
        self.functions = dict()
        self.regressions = dict()
        self.e2e_timings = list()
        for gv, func in self.model.functions_items():  
            # External functions do not have a name_hint, so they are identified by global symbol
            # A function has exclusively a global_symbol or name_hint, so names are unique during profiling
            func_symbol = func.attrs.get("global_symbol") or gv.name_hint
            self.functions[func_symbol] = func
        self.profiler = Profiler(list(self.functions.keys()))

    def profile(self, func_name: str, inputs, *, executable=None):
        # Store the func_name being executed to verify that simulation occurs for the same, profiled function
        self.func_name = func_name

        device = tvm_tirx.cuda()
        if executable is None:
            # The model is assumed to be pre-optimized and fully lowered, so skip the default Relax pipeline
            executable = tvm.compile(self.model, self.hardware, relax_pipeline=None)
        vm = relax.VirtualMachine(executable, device)
        self.profiler.device = device

        # Execute a warm-up run
        vm[func_name](*inputs)
        device.sync()
        
        # Start a perf_counter_ns to record the end-to-end timing of function execution
        start = perf_counter_ns()
        vm[func_name](*inputs)
        device.sync()

        # Store the end-to-end duration of the function's execution in ms
        duration = (perf_counter_ns() - start) / 1e6
        self.e2e_timings.append((inputs, duration))

        # Attach the profiler callable to get per-function timing in CUDA events during VM execution
        vm.set_instrument(self.profiler.__call__)

        # Execute the requested function ("forward", "prefill", "decode", etc.) with profiling on
        call_output = vm[func_name](*inputs)
        device.sync()

        # Gather the requested timing delta from timestamped "start" and "stop" CUDA events
        self.profiler.gather_timings()

        return duration

    # stub_module replaces the function bodies in the IR module with stub functions that simulate the duration's execution
    # TODO: add toggle for replaying without waiting for delay
    def stub_module(self)->Executable:
        # Make a clone of the model's IR module for swapping of functions to stubbed functions
        self.stubbed_model = self.model.clone()

        # Loop through all of the functions in the IR module
        for func_symbol, func in self.model.functions_items():  
            # Check that func is a tirx.Function (the low-level class of primitive/native functions) and not a host function
            # tirx.Function is separate from relax.Function, which encodes the high-level comptuational graph of prefill, decode, etc.
            if isinstance(func, tirx.Function) and not func.attrs.get("tirx.is_host_func", False):
                # Stub the body of the function
                stub = func.with_body(Evaluate(0))
                # Remove the target attribute
                self.stubbed_model[func_symbol] = stub.without_attr("target")

        # Return a rebuilt stubbed_model, now with stubbed_functions and updated targets, for LLVM. Since the input model is 
        # assumed to be pre-optimized and fully-lowered, we set relax_pipeline=None
        return relax.build(self.stubbed_model, target="llvm", relax_pipeline=None)

    # Define a callable dunder method for generating predictions from regression models in VM exection.
    def __call__(self, func, func_symbol, before_run, ret_value, *args):
        # TODO: need to handle is_host_func functions in stitching together of kernel timings
        # Don't run the regression if 
        if func_symbol not in self.regressions:
            return VMInstrumentReturnKind.NO_OP

        if before_run:
            # TODO: if simulating delay, how to handle time to run regression prediction?
            tensors = []
            for arg in args:
                if isinstance(arg, tvm_tirx.runtime.Tensor):
                    tensors.append(arg) 

            # Get a list of input shapes across all Tensor inputs
            shapes = [tuple(t.shape) for t in tensors]

            flattened_shapes: list[float] = list()
            # If there are no input shapes (i.e. the function does not receive Tensor arguments), append the default value
            if len(shapes) == 0:
                flattened_shapes.append(0.0)
            else:
                # Flatten the input shapes for regression
                flattened_shapes = list()
                for shape in shapes:
                    for dim in shape:
                        flattened_shapes.append(float(dim))

            # Get end-to-end prediction of function duration
            timing = float(self.regressions[func_symbol].predict(flattened_shapes)[0])

            # Optionally simulate delay if toggled on
            if self.simulate_delay:
                time.sleep(max(0.0, timing) / 1000)

            # Add the time of the call to call_timings
            self.call_timings.append(timing)
    
    # learn uses regression to fit a model of the per-kernel timings
    # the function is currently implemented using a ridge regression because dimensions of an input shape
    # may have a correlation in end-to-end performance.
    def learn(self):
        # Require that profile() has already been executed and added e2e timings
        if not self.e2e_timings:
            raise ValueError("missing e2e timings to train regression model")

        # Take the kernel timings and model them using scikit-learn
        for fcn_name, list_of_timings in self.profiler.timings.items():
            # Functions that were never executed during profiling have nothing to model
            if not list_of_timings:
                continue
            reg = make_pipeline(StandardScaler(), Ridge(alpha=1)) # default is 1

            # TODO: handle modeling non-tensor input functions like alloc_tensor. right now the input is an empty list
            shapes, timings = map(list, zip(*list_of_timings))

            # Create a list of flattened shape lists across all calls to the function
            calls_flattened_shapes = list()
            # Flatten the input shapes for regression
            for call_shapes in shapes:
                # If there were no input shapes for this particular function call, append the default value
                if len(call_shapes) == 0:
                    calls_flattened_shapes.append([0.0])
                else:
                    # Create flattened shapes list for this particular call's input shapes
                    flattened_shapes = list()
                    for shape in call_shapes:
                        for dim in shape:
                            flattened_shapes.append(float(dim))
                    calls_flattened_shapes.append(flattened_shapes)


            # Fit the regression model across all calls' input shapes and corresponding timings
            reg.fit(calls_flattened_shapes, timings)

            # Store the regression
            self.regressions[fcn_name] = reg

        e2e_reg = Ridge(alpha=1)

        # Stub the module for simulation
        self.stubbed_ex = self.stub_module()

        # Create a VM from the stubbed executable
        device = tvm_tirx.cpu()
        vm = relax.VirtualMachine(self.stubbed_ex, device)

        # Execute a warm-up run using the first inputs present
        if len(self.e2e_timings) == 0:
            ValueError("missing e2e timings from profiling in order to train e2e regression model")
        vm[self.func_name](*self.e2e_timings[0][0])
        device.sync()

        # Zip the profiled function inputs and outputs into lists.
        all_inputs, timings = map(list, zip(*self.e2e_timings))

        # Create an output array to contain lists of the per-kernel timings
        vm_kernel_timings = list()

        # Instrument the VM with this class's callable method for running per-kernel predictions
        vm.set_instrument(self.__call__)

        # For each list of inputs from all recorded inputs, run the VM
        for inputs in all_inputs:
            self.call_timings = []
            vm[self.func_name](*inputs)
            device.sync()
            vm_kernel_timings.append(self.call_timings)

        # Train the regression model on the previously profiled e2e timings
        # We ignore the input shapes when running regression because we want our model
        # to rely solely on the per-kernel timings such that we can isolate any constant time VM execution overhead
        # TODO: experiment with using function inputs as well?
        e2e_reg.fit(vm_kernel_timings, timings)

        self.e2e_reg = e2e_reg

# TODO: test tiny lama

    # predict returns an end-to-end predicted timing of how long the requested function takes to execute
    def predict(self, func_name: str, inputs) -> float:
        if func_name != self.func_name:
            raise ValueError("Predicting performance of different function than profiled")

        # Create a VM from the stubbed executable
        device = tvm_tirx.cpu()
        vm = relax.VirtualMachine(self.stubbed_ex, device)

        # Execute a warm-up run using the specified inputs
        vm[self.func_name](*inputs)
        device.sync()

        # Instrument the VM with this class's callable method for running per-kernel predictions
        vm.set_instrument(self.__call__)

        # Clear any previous recorded call_timings
        self.call_timings = list()

        # Run the VM to get per-kernel timings
        vm[self.func_name](*inputs)
        device.sync()

        # Generate an end-to-end prediction using the trained regression model
        return float(self.e2e_reg.predict([self.call_timings])[0])
