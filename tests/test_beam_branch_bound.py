
"""Tests for the Beam + Branch-and-Bound extension."""

import pytest

from data.sequences import SEQUENCES
from src.algorithms.beam_search import run as beam_run, contact_upper_bound
from src.algorithms.beam_branch_bound import (
    run, partial_upper_bound, State, _future_capacities
)
from src.energy import energy
from src.protein import Protein
from src.validation import is_valid

DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _state_for_prefix(sequence, coords):
    occupied = frozenset(coords)
    h = frozenset(
        pt for i, pt in enumerate(coords) if sequence[i] == 'H'
    )
    exposed = [0, 0]

    for x, y in h:
        exposed[(x+y) & 1] += sum(
            (x+dx, y+dy) not in occupied for dx, dy in DIRS
        )

    contacts = 0
    for i in range(len(coords)):
        if sequence[i] != 'H':
            continue

        for j in range(i+2, len(coords)):
            if sequence[j] == 'H' and (
                abs(coords[i][0]-coords[j][0])
                + abs(coords[i][1]-coords[j][1]) == 1
            ):
                contacts += 1

    return State(
        coords, occupied, h, contacts,
        exposed[0], exposed[1], len(h),
        sum(x for x, y in h),
        sum(y for x, y in h),
        sum(x*x+y*y for x, y in h),
        any(y != 0 for x, y in coords)
    )


def test_partial_upper_bound_admissible_vs_all_small_completions():
    for seq in (
        'HHHHHHH',
        'HPPHHPPH',
        'HPHHPHPHH',
        'PHHPPHPPH'
    ):
        start = ((0, 0), (1, 0))
        futures = _future_capacities(seq)
        global_bound = contact_upper_bound(seq)
        optimal_future_by_prefix = {}

        def dfs(coords, occupied):
            if len(coords) == len(seq):
                actual = -energy(Protein(seq, coords))

                for length in range(2, len(coords) + 1):
                    p = coords[:length]
                    optimal_future_by_prefix[p] = max(
                        actual,
                        optimal_future_by_prefix.get(p, -1)
                    )
                return

            x, y = coords[-1]

            for dx, dy in DIRS:
                pt = (x+dx, y+dy)

                if pt not in occupied:
                    dfs(coords + (pt,), occupied | {pt})

        dfs(start, frozenset(start))

        assert optimal_future_by_prefix

        for coords, true_max in optimal_future_by_prefix.items():
            bound = partial_upper_bound(
                _state_for_prefix(seq, coords),
                futures[len(coords)],
                global_bound
            )
            assert bound >= true_max


def test_all_project_cases_valid_and_accounted():
    for seq in SEQUENCES:
        result = run(
            seq,
            seed=0,
            beam_width=70,
            restarts=3,
            time_budget_s=None
        )

        assert is_valid(result.protein)
        assert result.energy == energy(result.protein)
        assert -result.energy <= result.upper_bound_contacts
        assert result.generated == result.valid + result.invalid_overlaps
        assert result.bound_pruned <= result.valid


def test_never_worse_than_same_seed_warmstart():
    for seq in SEQUENCES:
        original = beam_run(
            seq,
            seed=7 * 100003,
            beam_width=80,
            restarts=1
        )

        hybrid = run(
            seq,
            seed=7,
            beam_width=80,
            restarts=2,
            time_budget_s=None,
            warm_start=True
        )

        assert hybrid.energy <= original.energy


def test_short_sequences_and_tiny_budget():
    for seq in ('H', 'P', 'HP', 'HH', 'HPH', 'PPPPP'):
        r = run(
            seq,
            time_budget_s=None,
            beam_width=4,
            restarts=1
        )
        assert is_valid(r.protein)
        assert energy(r.protein) == r.energy

    r = run(SEQUENCES[3], time_budget_s=1e-12, seed=0)

    assert is_valid(r.protein)
    assert energy(r.protein) == r.energy


def test_deterministic_without_time_budget():
    seq = SEQUENCES[2]

    args = dict(
        seed=9,
        beam_width=50,
        restarts=2,
        time_budget_s=None,
        warm_start=False
    )

    a = run(seq, **args)
    b = run(seq, **args)

    assert a.energy == b.energy
    assert a.protein.coords == b.protein.coords


def test_bad_parameters():
    with pytest.raises(ValueError):
        run('ACDE')

    with pytest.raises(ValueError):
        run('HPH', beam_width=0)

    with pytest.raises(ValueError):
        run('HPH', time_budget_s=0)

    with pytest.raises(ValueError):
        run('HPH', bound_weight=-1)
