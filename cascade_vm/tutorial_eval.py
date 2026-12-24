"""Fit KernelPerfModel on the tutorial profile and compare with measured latency.

    python -m cascade_vm.tutorial_eval

Predictions follow cascade_vm.simulator: non-builtin calls are predicted from their shapes,
summed, and calibrated. Shapes come from the GPU profile because the CPU simulator only
replays a single `forward` function.
"""

import argparse
import json
from pathlib import Path
from statistics import mean

from cascade_vm.perf_model import KernelPerfModel, is_kernel_event

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "tutorial_llm"


def _error(predicted, true):
    return {"true_ms": true, "pred_ms": predicted, "err_pct": 100 * (predicted - true) / true}


def error_metrics(rows):
    errors = [row["err_pct"] for row in rows]
    return {
        "n": len(rows),
        "mape_pct": mean(map(abs, errors)),
        "max_ape_pct": max(map(abs, errors)),
        "mean_signed_pct": mean(errors),
        "mae_ms": mean(abs(row["pred_ms"] - row["true_ms"]) for row in rows),
    }


def predict_step(model, row):
    events = [event for event in row["kernel_events"] if is_kernel_event(event)]
    kernel_us = sum(
        model.predict_kernel_us(e["func_name"], e["input_shapes"], e["input_dtypes"])
        for e in events
    )
    return model.predict_e2e_ms(kernel_us, len(events), row["batch_size"], row["seq_len"])


def _breakdown(row):
    totals = {"kernel_ms": 0.0, "attention_ms": 0.0, "other_builtin_ms": 0.0}
    for event in row["kernel_events"]:
        if is_kernel_event(event):
            key = "kernel_ms"
        elif "attention_kv_cache" in event["func_name"]:
            key = "attention_ms"
        else:
            key = "other_builtin_ms"
        totals[key] += event["duration_us"] / 1000
    return totals


def evaluate(profile):
    train = [row for row in profile["steps"] if row["split"] == "train"]
    model = KernelPerfModel().fit({"per_shape": train})

    steps = [
        {
            **{key: row[key] for key in ("phase", "split", "seq_len", "cache_depth")},
            **_error(predict_step(model, row), row["e2e_ms_median"]),
            **_breakdown(row),
            "peak_alloc_mb": row["peak_alloc_bytes"] / 1e6,
        }
        for row in profile["steps"]
    ]
    metrics = {
        f"{phase}/{split}": error_metrics(
            [row for row in steps if row["phase"] == phase and row["split"] == split]
        )
        for phase in ("prefill", "decode")
        for split in ("train", "test")
    }

    prefill = {row["seq_len"]: row["pred_ms"] for row in steps if row["phase"] == "prefill"}
    decode = [row["pred_ms"] for row in steps if row["phase"] == "decode"]
    if max(decode) - min(decode) > 1e-6:
        raise ValueError("Decode predictions are expected to be independent of cache depth")

    def predict_request(prompt_len, new_tokens):
        return prefill[prompt_len] + new_tokens * decode[0]

    requests = []
    for row in profile["requests"]:
        predicted = predict_request(row["prompt_len"], row["new_tokens"])
        requests.append(
            {
                **row,
                **_error(predicted, row["sampled_ms"]),
                "model_only_err_pct": _error(predicted, row["model_only_ms"])["err_pct"],
            }
        )

    concurrency = []
    for row in profile["concurrency"]:
        request = predict_request(row["prompt_len"], row["new_tokens"])
        total = request * row["streams"] * row["requests_per_stream"]
        concurrency.append(
            {
                **row,
                **_error(total, row["wall_ms"]),
                "pred_request_ms": request,
                "request_err_pct": _error(request, row["request_latency_ms"])["err_pct"],
            }
        )

    return {
        "step_metrics": metrics,
        "request_metrics": error_metrics(requests),
        "steps": steps,
        "requests": requests,
        "concurrency": concurrency,
        "stream_profiles": profile["stream_profiles"],
    }


def _table(rows, columns):
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        cells = (f"{row[c]:.2f}" if isinstance(row[c], float) else str(row[c]) for c in columns)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def markdown_tables(report):
    metrics = [{"set": name, **value} for name, value in report["step_metrics"].items()]
    metrics.append({"set": "request workloads (composed)", **report["request_metrics"]})
    sections = {
        "Error metrics": (
            metrics,
            ["set", "n", "mape_pct", "max_ape_pct", "mean_signed_pct", "mae_ms"],
        ),
        "Per step shape": (
            sorted(report["steps"], key=lambda r: (r["phase"], r["seq_len"], r["cache_depth"])),
            [
                "phase",
                "split",
                "seq_len",
                "cache_depth",
                "true_ms",
                "pred_ms",
                "err_pct",
                "kernel_ms",
                "attention_ms",
                "other_builtin_ms",
                "peak_alloc_mb",
            ],
        ),
        "Request workloads (true = tutorial loop with host sampling)": (
            report["requests"],
            [
                "prompt_len",
                "new_tokens",
                "true_ms",
                "pred_ms",
                "err_pct",
                "model_only_ms",
                "model_only_err_pct",
            ],
        ),
        "Concurrent CUDA streams (true_ms = wall time for all requests)": (
            report["concurrency"],
            [
                "streams",
                "prompt_len",
                "new_tokens",
                "true_ms",
                "pred_ms",
                "err_pct",
                "request_latency_ms",
                "pred_request_ms",
                "request_err_pct",
            ],
        ),
        "Instrumented sums by stream (streams=0 is the default stream)": (
            report["stream_profiles"],
            [
                "streams",
                "prompt_len",
                "new_tokens",
                "kernel_sum_ms_per_request",
                "builtin_sum_ms_per_request",
            ],
        ),
    }
    return "\n\n".join(
        f"### {title}\n\n{_table(rows, columns)}" for title, (rows, columns) in sections.items()
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=RESULTS_DIR / "profile.json")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    report = evaluate(json.loads(args.profile.read_text()))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    tables = markdown_tables(report)
    (args.output_dir / "tables.md").write_text(tables + "\n")
    print(tables)


if __name__ == "__main__":
    main()
