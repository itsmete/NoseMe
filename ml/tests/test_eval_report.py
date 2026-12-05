"""The report on tables made by hand: every expected number is worked out on paper."""

import numpy as np
import pytest

from noseme_ml.eval.report import (
    CONDITIONS,
    FRAME_MEASURES,
    MEASURES,
    SIZE_MEASURES,
    SPLITS,
    Split,
    breakdown,
    failures,
    groups,
    read_errors,
    report,
    stats,
    views_pair,
    worst,
)


def table(n: int, **columns) -> dict:
    """``n`` heads, all fitted, every error 1 mm, 3 views, size 1, until ``columns`` say otherwise."""
    base = {
        "id": np.arange(n, dtype=float),
        "failed": np.zeros(n),
        "error": np.array([""] * n, dtype=object),
        "seconds": np.full(n, 0.04),
    }
    base |= {c: np.ones(n) for c in (*MEASURES, *FRAME_MEASURES, *SIZE_MEASURES)}
    base |= {f"v3_{m}": np.full(n, np.nan) for m in MEASURES}
    base |= {c: np.ones(n) for c in CONDITIONS} | {"n_views": np.full(n, 3.0), "pass_focal": np.ones(n)}
    return base | {k: np.asarray(v, dtype=base[k].dtype) for k, v in columns.items()}


def test_the_percentiles_of_0_to_100_are_the_numbers_themselves():
    s = stats(np.arange(101.0))  # numpy's linear rule puts the p-th percentile at index p of 101 numbers
    assert (s["p50"], s["p90"], s["p99"], s["max"], s["mean"]) == (50.0, 90.0, 99.0, 100.0, 50.0)


def test_the_percentiles_interpolate_between_two_numbers():
    s = stats(np.array([0.0, 10.0]))  # p50 sits halfway; p90 at 0.9 of the way; p99 at 0.99
    assert (s["p50"], s["p90"], s["p99"]) == pytest.approx((5.0, 9.0, 9.9))


def test_nan_values_are_left_out_of_the_percentiles_and_an_empty_group_is_nan():
    assert stats(np.array([1.0, np.nan, 3.0]))["p50"] == 2.0
    assert np.isnan(stats(np.array([np.nan]))["max"])


def test_a_condition_splits_into_its_own_values_with_the_heads_of_each():
    t = table(6, noise_px=[0.5, 1.5, 3, 0.5, 1.5, 0.5])
    got = {label: int(mask.sum()) for label, mask in groups(t, Split("Noise", "noise_px"))}
    assert got == {"0.5": 3, "1.5": 2, "3": 1}


def test_a_head_on_a_bin_edge_goes_to_the_upper_bin_and_the_top_edge_to_the_last():
    t = table(4, size=[0.9, 0.95, 1.05, 1.1])
    split = Split("Size", "size", edges=(0.9, 0.95, 1.0, 1.05, 1.1))
    got = {label: mask.tolist() for label, mask in groups(t, split)}
    assert got["0.9 to 0.95"] == [True, False, False, False]
    assert got["0.95 to 1"] == [False, True, False, False]
    assert got["1 to 1.05"] == [False, False, False, False]
    assert got["1.05 to 1.1"] == [False, False, True, True]


def test_the_nose_distance_is_cut_at_the_quartiles_of_0_to_100():
    t = table(101, nose_distance_mm=np.arange(101.0))
    sizes = [int(mask.sum()) for _, mask in groups(t, SPLITS[-1])]
    assert sizes == [25, 25, 25, 26]  # [0,25) [25,50) [50,75) [75,100]


def test_every_head_is_in_a_quartile_group_even_when_the_ends_round_off_and_skewed_values_split_evenly():
    t = table(5, nose_distance_mm=[0.536, 1.0, 2.0, 3.0, 7.4549])  # rounded: 0.54 and 7.45
    found = groups(t, SPLITS[-1])
    assert [int(m.sum()) for _, m in found] == [1, 1, 1, 2]  # [0.536,1) [1,2) [2,3) [3,7.4549]
    assert [label for label, _ in found] == ["0.54 to 1", "1 to 2", "2 to 3", "3 to 7.45"]
    t = table(5000, nose_distance_mm=np.random.default_rng(0).lognormal(size=5000))
    assert [int(m.sum()) for _, m in groups(t, SPLITS[-1])] == [1250] * 4


def test_a_failed_fit_is_counted_in_its_group_and_left_out_of_the_percentiles():
    t = table(4, face=[1.0, 2.0, 3.0, np.nan], failed=[0, 0, 0, 1], error=["", "", "", "no head fits"])
    rows = breakdown(t, Split("Views", "n_views")).splitlines()
    assert rows[2].startswith(
        "| 3 | 4 | 1 | 2.00 / 2.80 / 2.98 / 3.00 |"
    )  # of 1, 2, 3: p90 at index 1.8, p99 at 1.98
    assert failures(t) == "- head 3: no head fits"


def test_no_failed_fit_says_none():
    assert failures(table(3)) == "none"


def test_the_worst_heads_are_the_largest_nose_errors_in_order_and_a_failed_head_is_not_among_them():
    nose = [0.5, 4.0, 2.0, 9.0, 3.0, 1.0]
    t = table(6, nose=nose, failed=[0, 0, 0, 1, 0, 0])
    rows = worst(t, k=3).splitlines()[2:]
    assert [row.split("|")[1].strip() for row in rows] == [
        "1",
        "4",
        "2",
    ]  # 4.0, 3.0, 2.0; head 3 (9.0) failed


def test_three_views_against_five_compares_only_heads_with_five_views_and_counts_the_better_ones():
    t = table(
        4,
        n_views=[3, 5, 5, 5],
        face=[1.0, 0.5, 2.0, 1.0],
        v3_face=[np.nan, 1.0, 1.0, 1.0],  # 5 views are better for head 1, worse for head 2, equal for head 3
        tip_projection=[1.0, 0.2, 0.2, 0.2],
        v3_tip_projection=[np.nan, 1.0, 1.0, 1.0],
    )
    lines = views_pair(t).splitlines()
    assert lines[0].startswith("| 3 heads with 5 views, 0 3-view refits failed")
    assert (
        "| share of heads where 5 views have the smaller error | | 33% |" in lines[-1]
    )  # 1 of 3 for the face
    assert lines[-1].split("|")[5].strip() == "100%"  # tip projection: all three better
    assert views_pair(table(2)) is None


def test_a_failed_3_view_refit_is_counted_in_the_table_and_left_out_of_the_comparison():
    t = table(3, n_views=[5, 5, 5], v3_face=[2.0, np.nan, 2.0], face=[1.0, 1.0, 3.0])
    lines = views_pair(t).splitlines()
    assert lines[0].startswith("| 2 heads with 5 views, 1 3-view refits failed")
    assert lines[-1].split("|")[3].strip() == "50%"  # of the 2 compared heads, 5 views are better for 1


def test_no_group_label_reads_a_to_a_even_for_the_fixed_shape_spread_edges():
    t = table(8, shape_sigma=[1, 1, 1.2, 1.4, 1.6, 1.8, 2, 2], nose_distance_mm=[1, 2, 3, 4, 5, 6, 7, 8])
    labels = {s.title: [label for label, _ in groups(t, s)] for s in SPLITS}
    assert labels["Shape spread (sigma)"] == ["1 to 1.001", "1.001 to 1.5", "1.5 to 2"]
    assert all(a != b for ls in labels.values() for a, b in (x.split(" to ") for x in ls if " to " in x))


def test_the_csv_reads_back_as_columns_with_empty_cells_as_nan(tmp_path):
    path = tmp_path / "errors.csv"
    path.write_text("id,failed,error,face,v3_face\n0,0,,0.5,\n1,1,no head fits,,\n")
    t = read_errors(path)
    assert t["id"].tolist() == [0.0, 1.0] and t["error"].tolist() == ["", "no head fits"]
    assert t["face"][0] == 0.5 and np.isnan(t["face"][1]) and np.isnan(t["v3_face"][0])


def test_the_report_has_every_section_and_its_headline_percentiles_are_the_tables():
    text = report(table(30, nose=np.linspace(0.0, 2.9, 30)))
    for title in ("## All heads", "## Landmark noise (px)", "## EXIF focal", "## Views", "## Head size",
                  "## Shape spread (sigma)", "## Distance of the true nose", "## Failed fits",
                  "## The 20 worst heads by nose"):  # fmt: skip
        assert title in text
    assert "30 heads, 0 failed fits" in text
    assert "| nose | 1.450 | 1.450 | 2.610 | 2.871 | 2.900 |" in text  # 0, 0.1, ..., 2.9: mean and p50 1.45


def test_the_report_has_the_three_against_five_views_section_when_there_are_five_view_heads():
    t = table(3, n_views=[5, 5, 3], v3_face=[2.0, 2.0, np.nan])
    assert "## 3 views against 5 views, same heads" in report(t)
    assert "## 3 views against 5 views" not in report(table(3))
