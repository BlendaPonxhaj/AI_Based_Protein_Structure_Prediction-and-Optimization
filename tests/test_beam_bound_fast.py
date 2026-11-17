
"""Regression tests for optimized Beam + B&B."""

import random
import pytest

from data.sequences import SEQUENCES
from src.algorithms.beam_search import _grow_once
from src.algorithms.beam_branch_bound import run as baseline
from src.algorithms.beam_bound_fast import (
    run as optimized,
    _beam_grow_fast
)
from src.validation import is_valid
from src.energy import energy


@pytest.mark.parametrize("sequence", SEQUENCES)
@pytest.mark.parametrize("seed", [0, 3, 9])
def test_same_walk_energy_and_counters(sequence, seed):
    params = dict(
        seed=seed,
        beam_width=50,
        restarts=3,
        warm_start=True,
        time_budget_s=None,
        compactness_weight=0.2,
        jitter=0.3,
        bound_weight=0.07
    )

    a = baseline(sequence, **params)
    b = optimized(sequence, **params)

    assert a.protein.coords == b.protein.coords
    assert a.energy == b.energy
    assert is_valid(b.protein)
    assert energy(b.protein) == b.energy

    for field in (
        "expanded",
        "generated",
        "valid",
        "invalid_overlaps",
        "symmetry_pruned",
        "trapped_pruned",
        "bound_pruned",
        "beam_pruned",
        "complete_structures",
        "completed_restarts"
    ):
        assert getattr(a, field) == getattr(b, field), field


@pytest.mark.parametrize("seed", [0, 5, 11])
def test_classic_warmstart_identical(seed):
    sequence = "HPPHHPHPPHHPPHPHHPHPPHHPHPPHHPPHHPHPHPPH"

    r1 = random.Random(seed)
    r2 = random.Random(seed)

    first, counts1 = _grow_once(
        sequence, r1, 50, 0.2, 0.3
    )

    second, counts2 = _beam_grow_fast(
        sequence, r2, 50, 0.2, 0.3
    )

    assert first.coords == second.coords
    assert tuple(counts2) == counts1


def test_invalid_arguments():
    with pytest.raises(ValueError):
        optimized("INVALID")

    with pytest.raises(ValueError):
        optimized("HPPHH", beam_width=0)
