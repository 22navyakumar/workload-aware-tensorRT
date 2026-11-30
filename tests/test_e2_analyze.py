import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/e2_workload_sensitivity"))
import analyze  # noqa: E402


def rows(config, batch, seq, medians, status="ok"):
    return [dict(family="t", config=config, batch=batch, seq_len=seq, repeat=r, status=status,
                 median_ms=m, p95_ms=m * 1.1, throughput_seq_per_s=0, peak_mem_mb=1, max_abs_diff=0,
                 build_s=0, accel_regions=1, eager_regions=0, error="") for r, m in enumerate(medians)]


def frame(*groups):
    return pd.DataFrame([r for g in groups for r in g])


def test_clear_winner_is_not_a_tie():
    df = frame(rows("eager", 1, 128, [10.0, 10.1, 9.9]), rows("a", 1, 128, [5.0, 5.05, 4.95]))
    w = analyze.winners(analyze.aggregate(df)).iloc[0]
    assert w["best"] == "a" and not w["tie"]
    assert w["speedup_vs_baseline"] == pytest.approx(2.0)
    assert w["gap_pct"] == pytest.approx(100.0)


def test_gap_inside_repeat_spread_is_a_tie():
    # b is 3% slower in median but a's repeats span 10% — not distinguishable.
    df = frame(rows("a", 1, 128, [10.0, 9.5, 10.5]), rows("b", 1, 128, [10.3, 10.3, 10.3]))
    w = analyze.winners(analyze.aggregate(df)).iloc[0]
    assert w["tie"] and set(w["tied_with"]) == {"a", "b"}


def test_one_percent_floor_applies_with_zero_spread():
    df = frame(rows("a", 1, 128, [100.0] * 3), rows("b", 1, 128, [100.9] * 3), rows("c", 1, 128, [101.5] * 3))
    w = analyze.winners(analyze.aggregate(df)).iloc[0]
    assert w["tied_with"] == ["a", "b"]  # 0.9% tied, 1.5% not


def test_failed_rows_are_excluded_and_config_marked_incomplete():
    df = frame(rows("eager", 1, 128, [10] * 3), rows("eager", 16, 512, [80] * 3),
               rows("a", 1, 128, [5] * 3), rows("a", 16, 512, [0], status="oom"))
    agg = analyze.aggregate(df)
    win = analyze.winners(agg)
    reg = analyze.regret(agg, win).set_index("config")
    assert not reg.loc["a", "complete"] and reg.loc["eager", "complete"]
    # 'a' is faster where it ran, but cannot be the fixed choice because it fails a shape.
    assert analyze.verdict(win, analyze.regret(agg, win))["best_fixed_config"] == "eager"


def test_verdict_detects_workload_dependent_winner():
    df = frame(rows("eager", 1, 128, [10] * 3), rows("small", 1, 128, [5] * 3), rows("big", 1, 128, [8] * 3),
               rows("eager", 16, 512, [100] * 3), rows("small", 16, 512, [90] * 3), rows("big", 16, 512, [60] * 3))
    agg = analyze.aggregate(df)
    win = analyze.winners(agg)
    v = analyze.verdict(win, analyze.regret(agg, win))
    assert v["best_setting_varies"]
    assert v["distinct_decisive_winners"] == ["big", "small"]
    assert v["cells_where_selection_beats_best_fixed"] == 1


def test_verdict_no_variation_when_one_config_wins_everywhere():
    df = frame(rows("eager", 1, 128, [10] * 3), rows("a", 1, 128, [5] * 3),
               rows("eager", 4, 128, [20] * 3), rows("a", 4, 128, [11] * 3))
    agg = analyze.aggregate(df)
    win = analyze.winners(agg)
    v = analyze.verdict(win, analyze.regret(agg, win))
    assert not v["best_setting_varies"] and v["best_fixed_config"] == "a"
    assert v["best_fixed_geomean_slowdown"] == pytest.approx(1.0)


def test_regions_layout_for_graph_configs():
    import backends
    assert backends._regions_for("graph_r1", 7) == [(list(range(7)), True)]
    assert [len(r) for r, _ in backends._regions_for("graph_r4", 7)] == [2, 2, 2, 1]
    half = backends._regions_for("graph_half_eager", 7)
    assert [c for _, c in half] == [True, False, True, False, True, False]
    assert sorted(i for r, _ in half for i in r) == list(range(7))


def test_single_outlier_repeat_does_not_force_a_tie():
    # One disturbed repeat (shared GPU) must not make a 20% gap look like noise.
    df = frame(rows("a", 1, 128, [5.0, 5.05, 4.95, 5.0, 9.0]), rows("b", 1, 128, [6.0] * 5))
    w = analyze.winners(analyze.aggregate(df)).iloc[0]
    assert w["best"] == "a" and not w["tie"]
