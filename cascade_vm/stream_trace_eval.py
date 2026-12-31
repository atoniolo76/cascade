"""Summarize the CUDA work and overhead recorded by stream_trace_modal."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def overlap_ns(operations):
    """Count wall time with work active on at least two streams on one GPU."""
    points = []
    for op in operations:
        stream = (op["context_id"], op["stream_id"])
        points.extend(((op["start"], stream, 1), (op["end"], stream, -1)))
    active = Counter()
    previous = busy = overlap = 0
    for timestamp, stream, delta in sorted(points):
        if active:
            busy += timestamp - previous
        if len(active) > 1:
            overlap += timestamp - previous
        active[stream] += delta
        if not active[stream]:
            del active[stream]
        previous = timestamp
    return busy, overlap


def virtual_finish(work):
    """Replay submission order; waits are zero-duration jobs with cross-stream dependencies."""
    streams = defaultdict(int)
    finished = {}
    for job in work:
        stream = job["stream"]
        start = max(job["submitted"], streams[stream], *(finished[i] for i in job["waits"]))
        streams[stream] = finished[job["id"]] = start + job["duration"]
    return max(streams.values(), default=0)


def split_records(run, workload):
    relevant = {"CONCURRENT_KERNEL", "MEMCPY", "MEMSET", "SYNCHRONIZATION", "DRIVER"}
    records = sorted(
        (r for r in run["records"] if r["kind"] in relevant and 0 < r["start"] <= r["end"]),
        key=lambda r: r["start"],
    )
    return [
        [r for r in records if start <= r["start"] <= end] for start, end in workload["windows"]
    ]


def _kernel_streams(ops):
    streams = defaultdict(list)
    for op in ops:
        if op["kind"] == "CONCURRENT_KERNEL":
            streams[op["context_id"], op["stream_id"]].append(op)
    return sorted(streams.values(), key=lambda stream: [op["name"] for op in stream])


def kernel_deltas(reference, variant):
    durations, gaps, totals = [], [], []
    for left, right in zip(reference, variant, strict=True):
        left, right = _kernel_streams(left), _kernel_streams(right)
        if not left or [[op["name"] for op in s] for s in left] != [
            [op["name"] for op in s] for s in right
        ]:
            continue
        offset = len(durations)
        for src, dst in zip(left, right, strict=True):
            durations.extend(
                (b["end"] - b["start"]) - (a["end"] - a["start"])
                for a, b in zip(src, dst, strict=True)
            )
            gaps.extend(
                (bb["start"] - b["end"]) - (aa["start"] - a["end"])
                for a, aa, b, bb in zip(src, src[1:], dst, dst[1:], strict=False)
            )
        totals.append(sum(durations[offset:]))
    return {
        "matched_steps": len(totals),
        "matched_kernels": len(durations),
        "duration_median_delta_us": median(durations) / 1000 if durations else None,
        "duration_median_abs_delta_us": median(map(abs, durations)) / 1000 if durations else None,
        "gap_median_delta_us": median(gaps) / 1000 if gaps else None,
        "gap_median_abs_delta_us": median(map(abs, gaps)) / 1000 if gaps else None,
        "step_kernel_time_median_delta_us": median(totals) / 1000 if totals else None,
    }


def summarize(runs):
    report = []
    full = runs["cupti-full"]
    events = {
        (r["context_id"], r["event_id"], r["cuda_event_sync_id"]): r["stream_id"]
        for r in full["records"]
        if r["kind"] == "CUDA_EVENT"
    }
    by_workload = {
        mode: {(s["phase"], s["length"], s["depth"]): s for s in run["workloads"]}
        for mode, run in runs.items()
    }
    for step in full["workloads"]:
        key = step["phase"], step["length"], step["depth"]
        captures = split_records(full, step)
        streams = defaultdict(Counter)
        waits = Counter()
        overlap, busy = [], []
        for capture in captures:
            ops = []
            for r in capture:
                if r["kind"] in {"CONCURRENT_KERNEL", "MEMCPY", "MEMSET"}:
                    stream = f"{r['context_id']}:{r['stream_id']}"
                    streams[stream][r.get("name", r["kind"])] += 1
                    if r["end"] > r["start"]:
                        ops.append(r)
                if r.get("sync_type") == "STREAM_WAIT_EVENT":
                    src = events.get((r["context_id"], r["cuda_event_id"], r["cuda_event_sync_id"]))
                    waits[f"{src}->{r['stream_id']}"] += 1
            active, concurrent = overlap_ns(ops)
            busy.append(active)
            overlap.append(concurrent)
        reference = runs["cupti-kernel"]
        reference_steps = split_records(reference, by_workload["cupti-kernel"][key])
        report.append(
            {
                **{key: step[key] for key in ("phase", "length", "depth")},
                "wall_us": {
                    mode: median(steps[key]["times"]) / 1000 for mode, steps in by_workload.items()
                },
                "busy_us": median(busy) / 1000,
                "overlap_us": median(overlap) / 1000,
                "max_overlap_us": max(overlap) / 1000,
                "streams": dict(streams),
                "waits": dict(waits),
                "deltas": {
                    mode: kernel_deltas(
                        reference_steps, split_records(runs[mode], by_workload[mode][key])
                    )
                    for mode in ("cupti-full", "cupti-nvtx")
                },
            }
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.trace.read_text())), indent=2))
