
import random

import pytest

from data.sequences import SEQUENCES
from src.algorithms.beam_search import run as beam_run
from src.algorithms.beam_sa_hybrid import anneal_from, run
from src.energy import energy
from src.validation import is_valid


def test_hybrid_valid_and_energy_correct():
    for sequence in SEQUENCES:
        r = run(sequence, seed=0, beam_width=70, max_beam_runs=2,
                sa_steps=30, time_budget_s=None)
        assert is_valid(r.protein)
        assert r.energy == energy(r.protein)
        assert -r.energy <= r.upper_bound_contacts
        assert r.beam_runs >= 1
        assert r.sa_energy_evaluations <= r.sa_proposals


def test_annealing_preserves_or_improves_best_start():
    start = beam_run(SEQUENCES[2], seed=4, beam_width=70).protein
    r = anneal_from(start, random.Random(5), steps=300)
    assert is_valid(r.protein)
    assert r.energy == energy(r.protein)
    assert r.energy <= energy(start)
    assert r.proposals == r.evaluations + r.unchanged_proposals


def test_zero_sa_never_worse_than_initial_beam():
    sequence = SEQUENCES[3]
    original = beam_run(sequence, seed=7 * 100003, beam_width=70)
    r = run(sequence, seed=7, beam_width=70, max_beam_runs=1,
            sa_steps=0, time_budget_s=None)
    assert r.energy == original.energy


def test_fixed_attempts_are_reproducible():
    args = dict(seed=9, beam_width=65, max_beam_runs=2,
                sa_steps=50, time_budget_s=None)
    a = run(SEQUENCES[2], **args)
    b = run(SEQUENCES[2], **args)
    assert a.energy == b.energy
    assert a.protein.coords == b.protein.coords


def test_invalid_inputs():
    with pytest.raises(ValueError):
        run('ACDE')
    with pytest.raises(ValueError):
        run('HPH', sa_steps=-1)
    with pytest.raises(ValueError):
        run('HPH', time_budget_s=0)
    with pytest.raises(ValueError):
        anneal_from(beam_run('HPH').protein, random.Random(0), initial_temp=0)
