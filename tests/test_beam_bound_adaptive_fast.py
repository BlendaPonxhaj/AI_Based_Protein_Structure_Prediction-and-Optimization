
import pytest

from data.sequences import SEQUENCES
from src.algorithms.beam_bound_fast import run as fast
from src.algorithms.beam_bound_adaptive_fast import (
    run as adaptive,
    choose_width
)
from src.validation import is_valid
from src.energy import energy


def test_width_policy():
    assert choose_width(0) == 300
    assert choose_width(1) == 450
    assert choose_width(2) == 150
    assert choose_width(3) == 600

    assert choose_width(0, 25, (), 1) == 25
    assert choose_width(100, 25, (), 1) == 25


@pytest.mark.parametrize("sequence", SEQUENCES)
@pytest.mark.parametrize("seed", [0, 5])
def test_matches_fast_when_width_is_fixed(
    sequence, seed
):
    params = dict(
        seed=seed,
        beam_width=50,
        restarts=3,
        warm_start=True,
        time_budget_s=None
    )

    a = fast(sequence, **params)

    b = adaptive(
        sequence,
        **params,
        alternative_widths=()
    )

    assert a.protein.coords == b.protein.coords
    assert a.energy == b.energy

    for key in (
        "completed_restarts",
        "generated",
        "valid",
        "invalid_overlaps",
        "symmetry_pruned",
        "trapped_pruned",
        "bound_pruned",
        "beam_pruned",
        "complete_structures"
    ):
        assert getattr(a, key) == getattr(b, key), key


def test_adaptive_valid_and_reproducible_without_timeout():
    seq = "HHPPHHPHPPHHPPHPHHPHPPHHPHPPHH"

    params = dict(
        seed=11,
        beam_width=30,
        alternative_widths=(15, 60),
        patience=1,
        restarts=8,
        warm_start=False,
        time_budget_s=None
    )

    a = adaptive(seq, **params)
    b = adaptive(seq, **params)

    assert is_valid(a.protein)
    assert energy(a.protein) == a.energy
    assert a.protein.coords == b.protein.coords
    assert a.widths_attempted == b.widths_attempted

    assert (
        a.generated == a.valid + a.invalid_overlaps
    )

    assert a.upper_bound_contacts >= -a.energy


@pytest.mark.parametrize("changes", [
    {"beam_width": 0},
    {"time_budget_s": 0},
    {"patience": 0},
    {"alternative_widths": (0,)},
    {"jitter": -1},
])
def test_invalid_params(changes):
    with pytest.raises(ValueError):
        adaptive("HPPHH", **changes)
