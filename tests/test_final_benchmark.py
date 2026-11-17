
"""Fast checks for the final comparison infrastructure."""
import pytest
from src.final_benchmark import make_cases, evaluate, summarize, METHODS


def test_cases_reproducible_and_independent():
    a = make_cases(2, 2051, (10, 20))
    b = make_cases(2, 2051, (10, 20))
    c = make_cases(2, 2052, (10, 20))
    assert a == b
    assert {x[1] for x in a}.isdisjoint({x[1] for x in c})
    assert all(set(seq) <= set('HP') for _,seq,_ in a)


def test_all_algorithms_valid_and_energy_consistent():
    seq = 'HPPHHPPHPPHH'
    for method in METHODS:
        r = evaluate(method, seq, seed=5, seconds=.08, width=30)
        assert 0 <= r['contacts'] <= r['upper_bound']
        assert r['gap'] == r['upper_bound'] - r['contacts']
        assert r['energy'] == -r['contacts']
        assert 0 <= r['achieved_pct'] <= 100


def test_summary_and_invalid():
    r = [dict(length=10, algorithm='Beam', energy=-2, gap=1,
              achieved_pct=50., bound_hit=0, seconds=.01, overrun=0),
         dict(length=10, algorithm='Beam', energy=-3, gap=0,
              achieved_pct=75., bound_hit=1, seconds=.02, overrun=0)]
    s = summarize(r, ('length','algorithm'))[0]
    assert s['mean_energy'] == -2.5 and s['bound_hits'] == 1
    with pytest.raises(ValueError):
        make_cases(0)
    with pytest.raises(ValueError):
        evaluate('invalid', 'HHPPH', 0, .1)
