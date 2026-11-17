
from data.sequences import SEQUENCES
from src.algorithms.beam_search import contact_upper_bound, run
from src.energy import energy
from src.validation import is_valid


def test_beam_produces_valid_folds_for_all_project_sequences():
    for sequence in SEQUENCES:
        result = run(sequence, seed=0, beam_width=50)

        assert is_valid(result.protein)
        assert result.energy == energy(result.protein)
        assert -result.energy <= result.upper_bound_contacts

        assert (
            result.generated_partial_states ==
            result.valid_partial_states + result.invalid_overlap_candidates
        )

        assert result.removed_by_beam <= result.valid_partial_states
        assert result.complete_valid_structures > 0


def test_beam_solves_length_40_to_provable_upper_bound():
    result = run(SEQUENCES[3], seed=0, beam_width=500)

    assert contact_upper_bound(SEQUENCES[3]) == 17
    assert result.energy == -17
    assert result.reached_upper_bound


def test_beam_deterministic_for_seed_and_hyperparameters():
    a = run(SEQUENCES[2], seed=7, beam_width=45, restarts=2)
    b = run(SEQUENCES[2], seed=7, beam_width=45, restarts=2)

    assert a.protein.coords == b.protein.coords
    assert a.energy == b.energy


def test_bound_and_input_validation():
    assert contact_upper_bound('HP') == 0
    assert run('H').energy == 0
    assert run('HP').energy == 0

    try:
        run('HELLO')
        assert False, 'should fail'
    except ValueError:
        pass
