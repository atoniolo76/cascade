import json
from copy import deepcopy
from dataclasses import asdict

import pytest


@pytest.fixture(scope="module")
def compiled_model():
    tvm = pytest.importorskip("tvm")
    if not tvm.runtime.enabled("llvm"):
        pytest.skip("TVM LLVM backend required")

    from cascade_vm.model import QwenStyleConfig, compile_for_cpu_stub, export_ir_module

    config = QwenStyleConfig.tiny()
    mod, specs = export_ir_module(config)
    return config, mod, specs, compile_for_cpu_stub(mod)


def test_profile_dynamic_stub(compiled_model):
    import numpy as np
    import tvm

    from cascade_vm.profiler import VMProfilerInstrument, measure_e2e_gpu

    config, mod, specs, exe = compiled_model
    dims = mod["forward"].params[0].ty.shape.values
    assert [(dim.name, str(dim.ty)) for dim in dims] == [
        ("batch_size", "int64"),
        ("seq_len", "int64"),
    ]

    dev = tvm.cpu()
    profiler = VMProfilerInstrument(dev)
    vm = tvm.relax.VirtualMachine(exe, dev)
    vm.set_instrument(profiler.__call__)
    weights = [tvm.runtime.tensor(np.zeros(spec.shape, dtype=str(spec.dtype))) for _, spec in specs]
    for batch, seq in [(1, 1), (2, 5), (3, 8)]:
        profiler.reset()
        ids = tvm.runtime.tensor(np.zeros((batch, seq), dtype="int32"))
        result = vm["forward"](ids, *weights)
        assert tuple(result.shape) == (batch, seq, config.vocab_size)
        events = profiler.kernel_events
        assert [event["call_idx"] for event in events] == list(range(len(events)))
        tensor_inputs = [
            set(zip(event["input_shapes"], event["input_dtypes"], strict=True)) for event in events
        ]
        assert any(
            event["is_builtin"] and ((batch, seq), "int32") in inputs
            for event, inputs in zip(events, tensor_inputs, strict=True)
        )
        assert any(
            not event["is_builtin"] and ((batch * seq,), "int32") in inputs
            for event, inputs in zip(events, tensor_inputs, strict=True)
        )
        assert any(event.get("tensor_view_bytes", 0) > 0 for event in events)
        assert profiler.peak_alloc_bytes >= batch * seq * config.vocab_size * 4
        assert profiler.peak_alloc_bytes == sum(
            event.get("storage_alloc_bytes", 0) for event in events
        )
        assert all(event["duration_us"] >= 0 for event in events)
        json.dumps(events)

    clean_vm = tvm.relax.VirtualMachine(exe, dev)
    timing = measure_e2e_gpu(clean_vm, "forward", (ids, *weights), dev, warmup=0, repeats=2)
    assert 0 < timing["min"] <= timing["median"] <= timing["p95"]
    with pytest.raises(ValueError, match="repeats must be positive"):
        measure_e2e_gpu(clean_vm, "forward", (ids, *weights), dev, repeats=0)
    profiler.reset()
    assert profiler.kernel_events == []
    assert profiler.peak_alloc_bytes == 0


def test_invalid_gqa_dimensions():
    pytest.importorskip("tvm")
    from cascade_vm.model import QwenStyleConfig

    with pytest.raises(ValueError, match="divisible by num_key_value_heads"):
        QwenStyleConfig(num_key_value_heads=3)


def test_parse_profile_shapes():
    pytest.importorskip("modal")
    from cascade_vm.modal_runner import DEFAULT_SHAPES, DEFAULT_TEST_SHAPES, _parse_shapes

    assert _parse_shapes("1x1, 2X5,4x32") == [(1, 1), (2, 5), (4, 32)]
    assert len(set(_parse_shapes(DEFAULT_SHAPES))) == 13
    assert _parse_shapes(DEFAULT_TEST_SHAPES) == [(3, 96), (6, 192), (12, 64), (1, 512)]
    for malformed in ("", "1", "2x0", "1x2x3"):
        with pytest.raises(ValueError):
            _parse_shapes(malformed)


def test_kernel_features():
    pytest.importorskip("numpy")
    from cascade_vm.perf_model import extract_kernel_features

    features = extract_kernel_features([(2, 3, 4), (4, 5), (2, 3, 5)], ["float16"] * 3)
    assert features == {
        "const": 1.0,
        "total_in_bytes": 148,
        "total_out_bytes": 60,
        "max_tensor_bytes": 60,
        "flops_proxy": 120,
        "batch_seq_proxy": 6,
        "batch_seq_squared_proxy": 18,
    }
    attention = extract_kernel_features([(2, 4, 5, 8), (2, 4, 8, 5), (2, 4, 5, 5)], ["float16"] * 3)
    assert attention["flops_proxy"] == 1600
    assert attention["batch_seq_squared_proxy"] == 50
    assert extract_kernel_features([(2, 3), (2, 3)], ["int32", "int32"])["flops_proxy"] == 12
    assert extract_kernel_features([], [])["flops_proxy"] == 0
    with pytest.raises(ValueError, match="zip"):
        extract_kernel_features([(2, 3)], [])


def test_perf_model_holdout_and_json_round_trip(tmp_path):
    pytest.importorskip("numpy")
    from cascade_vm.perf_model import KernelPerfModel

    rows = []
    for batch, seq in [(1, 2), (1, 4), (2, 4), (3, 5)]:
        duration = 4 + 0.8 * batch * seq
        rows.append(
            {
                "batch_size": batch,
                "seq_len": seq,
                "e2e_ms_median": 0.25 + duration * 0.0003,
                "kernel_events": [
                    {
                        "func_name": "matmul",
                        "input_shapes": [(batch, seq, 8), (8, 16), (batch, seq, 16)],
                        "input_dtypes": ["float16"] * 3,
                        "duration_us": duration,
                    },
                    {"func_name": "vm.builtin.alloc_tensor", "is_builtin": True},
                ],
            }
        )
    profile = {"per_shape": rows}
    train = [(1, 2), (1, 4), (2, 4)]
    model = KernelPerfModel().fit(profile, train_shapes=train)
    held_out = rows[-1]["kernel_events"][0]
    args = "matmul", held_out["input_shapes"], held_out["input_dtypes"]
    predicted = model.predict_kernel_us(*args)
    assert predicted == pytest.approx(held_out["duration_us"], rel=0.07)
    predicted_e2e = model.predict_e2e_ms(predicted, 1, 3, 5)
    assert predicted_e2e == pytest.approx(rows[-1]["e2e_ms_median"], rel=0.02)

    poisoned = deepcopy(profile)
    poisoned["per_shape"][-1]["e2e_ms_median"] = 10_000
    poisoned["per_shape"][-1]["kernel_events"][0]["duration_us"] = 10_000
    path = tmp_path / "model.json"
    KernelPerfModel().fit(poisoned, train_shapes=train).save(path)
    restored = KernelPerfModel.load(path)
    assert restored.predict_kernel_us(*args) == predicted
    assert restored.predict_e2e_ms(predicted, 1, 3, 5) == predicted_e2e
    with pytest.raises(KeyError, match="No training timings"):
        restored.predict_kernel_us("vm.builtin.alloc_tensor", [], [])


def test_perf_model_empty_and_invalid_inputs(tmp_path):
    pytest.importorskip("numpy")
    from cascade_vm.perf_model import KernelPerfModel

    unfitted = KernelPerfModel()
    with pytest.raises(ValueError, match="before predicting"):
        unfitted.predict_e2e_ms(0, 0, 1, 1)
    with pytest.raises(ValueError, match="before saving"):
        unfitted.save(tmp_path / "model.json")
    with pytest.raises(ValueError, match="At least one training shape"):
        unfitted.fit({"per_shape": []})
    row = {"batch_size": 1, "seq_len": 1, "kernel_events": [], "e2e_ms_median": 0.1}
    with pytest.raises(ValueError, match="not present"):
        unfitted.fit({"per_shape": [row]}, train_shapes=[(2, 2)])
    model = unfitted.fit({"per_shape": [row]})
    assert model.predict_e2e_ms(0, 0, 1, 1) == pytest.approx(0.1)


@pytest.fixture(scope="module")
def synthetic_vm_profile(compiled_model):
    import numpy as np
    import tvm

    from cascade_vm.profiler import VMProfilerInstrument

    config, _, specs, exe = compiled_model
    device = tvm.cpu()
    vm = tvm.relax.VirtualMachine(exe, device)
    instrument = VMProfilerInstrument(device, sync_per_kernel=False)
    vm.set_instrument(instrument.__call__)
    weights = [
        tvm.runtime.empty(spec.shape, dtype=str(spec.dtype), device=device) for _, spec in specs
    ]
    rows = []
    for batch, seq in [(1, 4), (2, 8), (3, 6), (4, 12)]:
        instrument.reset()
        ids = tvm.runtime.tensor(np.zeros((batch, seq), dtype=np.int32), device=device)
        vm["forward"](ids, *weights)
        events = instrument.kernel_events
        for event in events:
            event["duration_us"] = 3.0 + 0.2 * batch * seq
        rows.append(
            {
                "batch_size": batch,
                "seq_len": seq,
                "kernel_events": events,
                "peak_alloc_bytes": instrument.peak_alloc_bytes,
                "e2e_ms_median": 20 + 0.2 * batch * seq,
            }
        )
    return {"config": asdict(config), "per_shape": rows}, weights


def test_cascade_vm_simulator(compiled_model, synthetic_vm_profile):
    import numpy as np
    import tvm

    from cascade_vm.perf_model import KernelPerfModel
    from cascade_vm.simulator import CascadeVMSimulator, SimulatorConfig

    config, mod, _, _ = compiled_model
    profile, weights = synthetic_vm_profile
    model = KernelPerfModel().fit(profile, train_shapes=[(1, 4), (2, 8), (4, 12)])
    sim = CascadeVMSimulator(mod, model)
    target_row = profile["per_shape"][2]
    ids = tvm.runtime.tensor(np.zeros((3, 6), dtype=np.int32))
    result = sim.run(ids, weights)
    assert result.output_shape == (3, 6, config.vocab_size)
    assert result.peak_alloc_bytes == target_row["peak_alloc_bytes"] > 0
    assert result.num_kernel_calls == sum(not e["is_builtin"] for e in target_row["kernel_events"])
    assert result.num_kernel_calls == sum(k.calls for k in result.per_kernel_summary.values())
    assert result.raw_kernel_sum_ms == pytest.approx(
        sum(k.predicted_us for k in result.per_kernel_summary.values()) / 1_000
    )
    assert result.simulated_e2e_ms == pytest.approx(target_row["e2e_ms_median"], rel=0.05)
    assert sim.run(ids, weights).num_kernel_calls == result.num_kernel_calls
    assert result.wall_clock_ms > 0
    with pytest.raises(ValueError, match="positive batch and sequence"):
        sim.run(tvm.runtime.empty((1, 0), dtype="int32"), weights)
    with pytest.raises(ValueError, match="hardware_utilization"):
        SimulatorConfig(hardware_utilization=0)
    with pytest.raises(NotImplementedError, match="single-GPU"):
        SimulatorConfig(gpu_count=2)

    paced = CascadeVMSimulator(
        mod,
        model,
        SimulatorConfig(
            hardware_utilization=0.5, simulate_delays=True, output_shape_override=(3, 6, 42)
        ),
    ).run(ids, weights)
    assert paced.raw_kernel_sum_ms == result.raw_kernel_sum_ms
    assert paced.simulated_e2e_ms == pytest.approx(2 * result.simulated_e2e_ms)
    assert paced.wall_clock_ms >= paced.simulated_e2e_ms
    assert paced.output_shape == (3, 6, 42)


def test_benchmark_cli(synthetic_vm_profile, tmp_path, capsys):
    from cascade_vm.benchmark import main, split_shapes

    profile, _ = synthetic_vm_profile
    train, test = split_shapes(profile)
    assert set(train).isdisjoint(test)
    assert len(train) + len(test) == 4
    profile = {**profile, "test_shapes": [[4, 12]]}
    assert split_shapes(profile)[1] == [(4, 12)]
    assert split_shapes(profile, [(3, 6)])[1] == [(3, 6)]
    with pytest.raises(ValueError, match="proper subset"):
        split_shapes(profile, [(99, 99)])
    with pytest.raises(ValueError, match="At least two"):
        split_shapes({"per_shape": []})
    profile_path = tmp_path / "gpu.json"
    report_path = tmp_path / "benchmark.json"
    profile_path.write_text(json.dumps(profile))
    main(["--profile", str(profile_path), "--output", str(report_path), "--test-shape", "3x6"])
    output = capsys.readouterr().out
    assert "GPU e2e (ms)" in output
    assert "Delay check" in output
    report = json.loads(report_path.read_text())
    assert report["test_shapes"] == [[3, 6]]
    assert [row["split"] for row in report["comparisons"]] == ["train", "train", "test", "train"]
    assert report["delay_check"]["met_simulated_duration"]
