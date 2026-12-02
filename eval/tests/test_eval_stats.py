"""Percentiles and intervals: the helpers every reported number goes through."""

from __future__ import annotations

import random

import pytest
from cgeval.stats import bootstrap, percentile, proportion, spread, wilson


def test_a_series_of_timings_is_reported_as_median_95th_percentile_and_maximum():
    assert spread([30.0, 10.0, 20.0, 50.0, 40.123]) == {"n": 5, "p50": 30.0, "p95": 50.0, "max": 50.0}
    assert spread([12.3456]) == {"n": 1, "p50": 12.35, "p95": 12.35, "max": 12.35}
    assert spread([]) == {"n": 0, "p50": 0.0, "p95": 0.0, "max": 0.0}


def test_percentile_takes_the_nearest_rank():
    values = [50.0, 10.0, 40.0, 20.0, 30.0]
    assert percentile(values, 0.0) == 10.0
    assert percentile(values, 0.5) == 30.0
    assert percentile(values, 0.95) == 50.0
    assert percentile(values, 1.0) == 50.0


def test_percentile_of_nothing_is_zero_and_of_one_value_that_value():
    assert percentile([], 0.95) == 0.0
    assert percentile([7.5], 0.95) == 7.5


def test_percentile_leaves_its_input_alone():
    values = [3.0, 1.0, 2.0]
    percentile(values, 0.5)
    assert values == [3.0, 1.0, 2.0]


@pytest.mark.parametrize(
    ("count", "of", "low", "high"),
    [
        # Values of the acceptance run as review 5 computed them independently.
        (31, 34, 0.770, 0.970),
        (259, 284, 0.873, 0.940),
        (45, 46, 0.887, 0.996),
        (60, 60, 0.940, 1.000),
        (4, 36, 0.044, 0.253),
        (6, 36, 0.079, 0.319),
        # Textbook values.
        (0, 10, 0.000, 0.278),
        (5, 10, 0.237, 0.763),
    ],
)
def test_wilson_interval(count, of, low, high):
    got_low, got_high = wilson(count, of)
    assert got_low == pytest.approx(low, abs=0.0006)
    assert got_high == pytest.approx(high, abs=0.0006)


def test_wilson_has_a_width_at_the_edges_and_stays_inside_the_unit_interval():
    assert wilson(0, 20)[0] == 0.0 and 0.0 < wilson(0, 20)[1] < 0.2
    assert 0.8 < wilson(20, 20)[0] < 1.0 and wilson(20, 20)[1] == 1.0


def test_wilson_narrows_with_more_cases():
    assert wilson(9, 10)[1] - wilson(9, 10)[0] > wilson(900, 1000)[1] - wilson(900, 1000)[0]


def test_nothing_counted_says_nothing():
    assert wilson(0, 0) == (0.0, 1.0)
    assert proportion(0, 0) == {"count": 0, "of": 0, "share": None, "ci95": [0.0, 1.0]}


def test_a_proportion_carries_count_denominator_and_interval():
    measured = proportion(45, 46)
    assert measured["count"] == 45 and measured["of"] == 46
    assert measured["share"] == pytest.approx(45 / 46)
    assert measured["ci95"] == list(wilson(45, 46))


def test_bootstrap_resamples_whole_units():
    # Every unit is all or nothing: the interval must reach far below the share of cases.
    units = [(10, 10)] * 9 + [(0, 10)]
    low, high = bootstrap(units, random.Random(1))
    assert low < 0.75 and high == 1.0
    assert bootstrap([(10, 10)] * 5, random.Random(1)) == (1.0, 1.0)


def test_bootstrap_is_repeatable_and_follows_the_generator():
    units = [(3, 4), (4, 4), (1, 4), (4, 4), (2, 4)]
    assert bootstrap(units, random.Random(3)) == bootstrap(units, random.Random(3))
    # One generator serves several summaries in turn, so each call has to draw from it.
    generator = random.Random(3)
    bootstrap(units, generator, resamples=10)
    assert generator.getstate() != random.Random(3).getstate()


def test_bootstrap_of_nothing_says_nothing():
    assert bootstrap([], random.Random(1)) == (0.0, 1.0)
