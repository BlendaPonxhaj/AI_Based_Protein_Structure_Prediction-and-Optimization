
"""Tests for Multi-Strategy Beam + B&B."""

import pytest

from data.sequences import SEQUENCES
from src.algorithms.beam_branch_bound import (
    run as baseline
)
from src.algorithms.beam_multistrategy import (
    run,
    POLICIES
)
from src.energy import energy
from src.validation import is_valid


def test_valid_on_project_cases():

    for seq in SEQUENCES:

        result = run(
            seq,
            seed=8,
            beam_width=40,
            restarts=4,
            time_budget_s=None
        )

        assert is_valid(result.protein)
        assert energy(result.protein) == result.energy

        assert (
            0 <= -result.energy
            <= result.upper_bound_contacts
        )

        assert (
            result.generated
            == result.valid + result.invalid_overlaps
        )

        assert (
            set(dict(result.strategy_attempts))
            == set(POLICIES)
        )


def test_baseline_only_same_exact_result_without_deadline():

    for seq in SEQUENCES:

        options = dict(
            sequence=seq,
            seed=11,
            beam_width=45,
            restarts=4,
            time_budget_s=None,
            warm_start=True
        )

        a = baseline(**options)

        b = run(
            **options,
            strategies=('baseline',)
        )

        assert a.energy == b.energy
        assert a.protein.coords == b.protein.coords
        assert a.generated == b.generated
        assert a.bound_pruned == b.bound_pruned


def test_repeatable_without_deadline():

    options = dict(
        seed=16,
        beam_width=45,
        restarts=6,
        time_budget_s=None,
        stagnation_trigger=1
    )

    a = run(SEQUENCES[2], **options)
    b = run(SEQUENCES[2], **options)

    assert a.protein.coords == b.protein.coords
    assert a.strategy_attempts == b.strategy_attempts


def test_argument_validation():

    with pytest.raises(ValueError):
        run('ACDE')

    with pytest.raises(ValueError):
        run('HHH', strategies=('contacts',))

    with pytest.raises(ValueError):
        run('HHH', stagnation_trigger=0)

    with pytest.raises(ValueError):
        run(
            'HHH',
            strategies=('baseline', 'unknown')
        )

    with pytest.raises(ValueError):
        run('HHH', time_budget_s=0)
