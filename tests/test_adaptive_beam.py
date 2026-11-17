
import pytest

from data.sequences import SEQUENCES
from src.algorithms.adaptive_beam import run
from src.energy import energy
from src.validation import is_valid


def test_valid_energy_accounting_and_bounds():
    for seq in SEQUENCES:
        r = run(seq, seed=0, beam_width=50, max_width=90, restarts=2, local_steps=20)
        assert is_valid(r.protein)
        assert energy(r.protein) == r.energy
        assert -r.energy <= r.upper_bound_contacts
        assert r.generated_partial_states == r.valid_partial_states + r.invalid_overlap_candidates
        assert r.beam_pruned_states <= r.valid_partial_states


def test_determinism():
    a = run(SEQUENCES[2], seed=19, beam_width=60, max_width=120, restarts=3)
    b = run(SEQUENCES[2], seed=19, beam_width=60, max_width=120, restarts=3)
    assert a.energy == b.energy
    assert a.protein.coords == b.protein.coords


def test_local_search_cannot_make_one_restart_worse():
    x = run(SEQUENCES[2], seed=4, beam_width=70, max_width=130, restarts=1, local_steps=0)
    y = run(SEQUENCES[2], seed=4, beam_width=70, max_width=130, restarts=1, local_steps=80)
    assert y.energy <= x.energy


def test_tiny_budget_still_returns_valid_fold():
    r = run(SEQUENCES[3], seed=4, time_budget_s=1e-9)
    assert is_valid(r.protein)
    assert r.energy == energy(r.protein)


def test_short_inputs_and_invalid_parameters():
    for seq in ('H', 'HP', 'PHH', 'PPPPP'):
        r = run(seq, beam_width=5, max_width=8)
        assert is_valid(r.protein)
    with pytest.raises(ValueError):
        run('ACDE')
    with pytest.raises(ValueError):
        run('HPH', beam_width=50, max_width=20)
    with pytest.raises(ValueError):
        run('HPH', time_budget_s=0)
