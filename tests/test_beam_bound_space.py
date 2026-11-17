
"""Tests for Beam+B&B with free-space guidance."""

import pytest

from data.sequences import SEQUENCES
from src.algorithms.beam_bound_space import (
    run,
    _potential_next_h
)
from src.algorithms.beam_branch_bound import (
    run as baseline,
    _initial
)
from src.energy import energy
from src.validation import is_valid


def test_h_score_zero_without_future_h():
    s = _initial('HPPPP')

    assert _potential_next_h(
        s, 'HPPPP', len(s.coords)
    ) == 0


def test_validity_and_energy():
    for seq in SEQUENCES:
        r = run(
            seq,
            seed=0,
            beam_width=40,
            restarts=2,
            time_budget_s=None
        )

        assert is_valid(r.protein)
        assert energy(r.protein) == r.energy
        assert -r.energy <= r.upper_bound_contacts
        assert r.generated == r.valid + r.invalid_overlaps


def test_zero_guidance_matches_baseline_with_same_seed():
    for seq in SEQUENCES:
        params = dict(
            sequence=seq,
            seed=12,
            beam_width=45,
            restarts=2,
            warm_start=False,
            time_budget_s=None
        )

        b = baseline(**params)

        g = run(
            **params,
            future_weight=0,
            space_weight=0
        )

        assert b.energy == g.energy
        assert b.protein.coords == g.protein.coords


def test_reproducible():
    kw = dict(
        seed=5,
        beam_width=60,
        restarts=2,
        time_budget_s=None
    )

    a = run(SEQUENCES[2], **kw)
    b = run(SEQUENCES[2], **kw)

    assert a.protein.coords == b.protein.coords


def test_bad_params():
    with pytest.raises(ValueError):
        run('ACDE')

    with pytest.raises(ValueError):
        run('HHH', future_weight=-0.1)

    with pytest.raises(ValueError):
        run('HHH', horizon=0)
