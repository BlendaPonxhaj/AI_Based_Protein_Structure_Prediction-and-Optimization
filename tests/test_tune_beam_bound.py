
"""Small tests; no long benchmark needed."""
import pytest

from src.tune_beam_bound import (
    BASELINE, benchmark, evaluate, generate_cases, summarize,
)


def test_development_and_holdout_are_distinct_and_reproducible():
    a = generate_cases(2027, 2, (10, 20))
    b = generate_cases(2027, 2, (10, 20))
    c = generate_cases(2031, 2, (10, 20))
    assert a == b
    assert {seq for _, seq in a}.isdisjoint({seq for _, seq in c})


def test_metrics_are_correct_and_valid():
    cases = [('short', 'HHPPHPPHH')]
    rows = evaluate(BASELINE, cases, repeats=1, seconds=.1, split='test')
    assert len(rows) == 1
    r = rows[0]
    assert r['contacts'] <= r['upper_bound_contacts']
    assert r['gap_to_bound'] == r['upper_bound_contacts'] - r['contacts']
    assert 0 <= r['percent_of_upper_bound'] <= 100
    assert r['generated_partial_states'] >= r['bound_pruned']
    s = summarize(rows)
    assert s['cases'] == 1 and s['runs'] == 1


def test_bad_inputs(tmp_path):
    with pytest.raises(ValueError):
        benchmark(repeats=0, output=tmp_path)
    with pytest.raises(ValueError):
        benchmark(seconds=0, output=tmp_path)
    with pytest.raises(ValueError):
        benchmark(lengths=(2,), output=tmp_path)
