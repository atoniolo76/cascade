from dataclasses import dataclass
from cascade.profiler import Profiler
from tvm_tirx.ir import IRModule, BaseFunc
from tvm_tirx.target import Target
from sklearn.base import BaseEstimator
from sklearn.linear_model import Ridge
from tvm import relax, runtime
from time import perf_counter_ns
import tvm
import tvm_tirx


@dataclass
class Simulator:
    # model is represented as an IRModule in order to use the RelaxVM for simulation.
    # Any pre-processing and compiler transformations should be applied before instantiating the simulator
    model: IRModule
    # The hardware accelerator type to be profiled live and then modeled (must be CUDA)
    hardware: Target
    # maps function names to functions of Relax, TensorIR, and External function types
    functions: dict[str, BaseFunc]
    # profiler holds map of function names to kernel timings
    profiler: Profiler
    # maps function names to a scikit-learn estimator of the function's runtime duration (ms)
    regressions: dict[str, BaseEstimator]
    # stores end-to-end timing of model. simulator supports only one run of the profiler at a time (ms)
    e2e_duration: int
    # TODO: simulator only supports modeling one type of function per-model, like a forward pass or prefill call
    # Create multiple simulators if you want to simulate various types of functions (prefill vs decode for example)
    func_name: str

    def __init__(self, model: IRModule, hardware: Target):
        self.model = model
        self.hardware = hardware
        self.functions = dict()
        self.regressions = dict()
        for gv, func in self.model.functions_items():  
            # External functions do not have a name_hint, so they are identified by global symbol
            # A function has exclusively a global_symbol or name_hint, so names are unique during profiling
            func_symbol = func.attrs.get("global_symbol") or gv.name_hint
            self.functions[func_symbol] = func
            self.timings[func_symbol] = list()
        self.profiler = Profiler(list(self.functions.keys()))

    def profile(self, func_name: str, inputs):
        # Store the func_name being executed to verify that simulation occurs for the same, profiled function
        self.func_name = func_name

        ex = tvm.compile(self.model, self.target)
        device = tvm_tirx.cuda()
        vm = relax.VirtualMachine(ex, device)

        # Execute a warm-up run
        vm[func_name](inputs)
        device.sync()

        # Attach the profiler callable to get per-function timing during VM execution
        vm.set_instrument(self.profiler.__call__)

        # Execute the requested function ("forward", "prefill", "decode", etc.) with profiling on
        profile = vm[func_name](inputs)
        device.sync()

        # To accurately measure the end-to-end timing of the function, we must create a new, uninstrumented VM
        vm = relax.VirtualMachine(ex, device)
        
        # Start a perf_counter_ns to record the end-to-end timing of function execution
        start = perf_counter_ns()
        vm[func_name](inputs)

        # Store the end-to-end duration of the function's execution in ms
        self.e2e_duration = (perf_counter_ns() - start) / 1000000

    # learn uses regression to fit a model of the per-kernel timings
    # the function is currently implemented using a ridge regression because dimensions of an input shape
    # may have a correlation in end-to-end performance.
    def learn(self):
        # Assumes profile() has already been called

        # Take the kernel timings and model them using scikit-learn
        for fcn_name, list_of_timings in self.profiler.timings:
            reg = Ridge(alpha=1) # default is 1

            # TODO: handle modeling non-tensor input functions like alloc_tensor
            shapes, timings = map(list, zip(self.profiler.timings))

            if None in shapes:
                ValueError("Cannot model functions without tensor inputs")
            reg.fit(shapes, timings)

    # predict returns an end-to-end predicted timing of how long the requested function takes to execute
    def predict(self, func_name: str, inputs):
        if func_name != self.func_name:
            UserWarning("Predicting performance of different function than profiled")

        # TODO: figure out how to integrate per-kernel timings with end-to-end timings
        # while accounting for kernel-launch overhead and overlap (need CUPTI profiling?)
        

