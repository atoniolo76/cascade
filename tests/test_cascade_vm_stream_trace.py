from cascade_vm.stream_trace_eval import kernel_deltas, overlap_ns, virtual_finish


def test_overlap_counts_wall_time_once():
    ops = [
        {"context_id": 1, "stream_id": stream, "start": start, "end": end}
        for stream, start, end in ((1, 10, 30), (1, 20, 40), (2, 15, 25), (3, 22, 50))
    ]

    assert overlap_ns(ops) == (40, 25)


def test_virtual_stream_wait_delays_compute():
    jobs = [
        dict(id=0, stream="copy", submitted=1, duration=10, waits=[]),
        dict(id=1, stream="compute", submitted=2, duration=2, waits=[]),
        dict(id=2, stream="compute", submitted=3, duration=5, waits=[0]),
    ]

    assert virtual_finish(jobs) == 16


def test_kernel_deltas_match_by_stream_not_global_start_order():
    def kernel(name, stream, start, end):
        return dict(
            name=name,
            kind="CONCURRENT_KERNEL",
            context_id=1,
            stream_id=stream,
            start=start,
            end=end,
        )

    reference = [
        [kernel("a", 1, 1000, 2000), kernel("b", 2, 1500, 3000), kernel("a", 1, 3000, 4000)]
    ]
    variant = [[kernel("b", 3, 1000, 2500), kernel("a", 4, 2000, 3000), kernel("a", 4, 5000, 6000)]]

    assert kernel_deltas(reference, variant) == {
        "matched_steps": 1,
        "matched_kernels": 3,
        "duration_median_delta_us": 0,
        "duration_median_abs_delta_us": 0,
        "gap_median_delta_us": 1,
        "gap_median_abs_delta_us": 1,
        "step_kernel_time_median_delta_us": 0,
    }
