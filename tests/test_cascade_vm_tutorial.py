import pytest

pytest.importorskip("numpy")

from cascade_vm.tutorial_eval import error_metrics, evaluate, markdown_tables  # noqa: E402


def _event(name, shape, duration_us):
    return {
        "func_name": name,
        "input_shapes": [shape, shape],
        "input_dtypes": ["float16", "float16"],
        "is_builtin": name.startswith("vm.builtin."),
        "duration_us": duration_us,
    }


def _step(phase, split, length, depth, latency_ms):
    return {
        "phase": phase,
        "split": split,
        "batch_size": 1,
        "seq_len": length,
        "cache_depth": depth,
        "e2e_ms_median": latency_ms,
        "peak_alloc_bytes": 1000,
        "kernel_events": [
            _event("matmul", [length, 8], 100 + length),
            _event("vm.builtin.attention_kv_cache_attention_with_fused_qkv", [length, 8], 50),
        ],
    }


def _profile():
    steps = [_step("prefill", "train", n, 0, 1 + n / 100) for n in (16, 64, 256)]
    steps += [_step("prefill", "test", 128, 0, 2.28)]
    steps += [_step("decode", "train", 1, d, 1.0) for d in (16, 256)]
    steps += [_step("decode", "test", 1, 1024, 4.0)]
    return {
        "steps": steps,
        "requests": [{"prompt_len": 64, "new_tokens": 3, "sampled_ms": 8, "model_only_ms": 7}],
        "concurrency": [
            {
                "streams": 2,
                "prompt_len": 64,
                "new_tokens": 3,
                "requests_per_stream": 4,
                "wall_ms": 40,
                "request_latency_ms": 9,
            }
        ],
        "stream_profiles": [],
    }


def test_evaluate_tutorial_profile():
    report = evaluate(_profile())

    shallow, deep = (
        next(r for r in report["steps"] if r["phase"] == "decode" and r["cache_depth"] == depth)
        for depth in (16, 1024)
    )
    assert shallow["pred_ms"] == deep["pred_ms"]
    assert deep["err_pct"] < -50
    assert deep["attention_ms"] == pytest.approx(0.05)
    assert deep["kernel_ms"] == pytest.approx(0.101)

    prefill = next(r for r in report["steps"] if r["phase"] == "prefill" and r["seq_len"] == 64)
    request = report["requests"][0]
    assert request["pred_ms"] == pytest.approx(prefill["pred_ms"] + 3 * shallow["pred_ms"])
    assert report["concurrency"][0]["pred_ms"] == pytest.approx(8 * request["pred_ms"])
    assert report["step_metrics"]["decode/test"]["n"] == 1
    assert "Concurrent CUDA streams" in markdown_tables(report)


def test_held_out_latency_does_not_affect_predictions():
    profile = _profile()
    before = [row["pred_ms"] for row in evaluate(profile)["steps"]]
    for row in profile["steps"]:
        if row["split"] == "test":
            row["e2e_ms_median"] *= 10
    assert [row["pred_ms"] for row in evaluate(profile)["steps"]] == before


def test_error_metrics_keep_sign():
    rows = [
        {"err_pct": -10.0, "pred_ms": 9, "true_ms": 10},
        {"err_pct": 30.0, "pred_ms": 13, "true_ms": 10},
    ]
    metrics = error_metrics(rows)
    assert metrics == {
        "n": 2,
        "mape_pct": 20.0,
        "max_ape_pct": 30.0,
        "mean_signed_pct": 10.0,
        "mae_ms": 2,
    }
