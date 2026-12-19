from phone_usage.spans import SpanRecorder, to_rows


def record(frames, **options):
    recorder = SpanRecorder(**options)
    for frame, ids in enumerate(frames):
        recorder.update(frame, set(ids))
    return [(s.track_id, s.start_frame, s.end_frame) for s in recorder.finish()]


def test_use_until_the_last_frame_is_kept():
    assert record([[], [1], [1], [1]], max_gap=0, min_length=1) == [(1, 1, 3)]


def test_short_gap_is_bridged_and_long_gap_splits():
    frames = [[1], [], [1], [], [], [], [1]]
    assert record(frames, max_gap=1, min_length=1) == [(1, 0, 2), (1, 6, 6)]


def test_phone_that_disappears_stops_counting():
    assert record([[1], [1]] + [[]] * 20, max_gap=3, min_length=1) == [(1, 0, 1)]


def test_two_phones_are_separate():
    assert record([[1, 2], [1, 2], [2]], max_gap=0, min_length=1) == [(1, 0, 1), (2, 0, 2)]


def test_very_short_spans_are_dropped():
    assert record([[1], [], [], [], []], max_gap=0, min_length=3) == []


def test_rows_in_seconds():
    recorder = SpanRecorder(min_length=1)
    for frame in range(10):
        recorder.update(frame, {7})
    row = to_rows(recorder.finish(), fps=10)[0]
    assert (row["start_sec"], row["end_sec"], row["duration_sec"]) == (0.0, 1.0, 1.0)
