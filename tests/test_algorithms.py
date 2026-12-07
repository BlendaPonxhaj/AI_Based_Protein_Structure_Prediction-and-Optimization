
import pytest

from src.algorithms.ahpfo import run, to_hp
from src.energy import energy
from src.validation import is_valid


ALGORITHMS = (
    "BEAM",
    "EXACT",
    "REMC",
    "AHPFO_MW_CORE"
)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize(
    "sequence, expected_contacts",
    [
        ("HHHH", 1),
        ("PPPP", 0)
    ]
)
def test_known_structures(
    algorithm,
    sequence,
    expected_contacts
):
    result = run(
        sequence,
        algorithm=algorithm,
        seed=42,
        seconds=0.5,
        beam_width=100
    )

    assert is_valid(result.protein)
    assert result.protein.sequence == sequence
    assert result.contacts == expected_contacts
    assert result.energy == energy(result.protein)

    assert (
        0 <= result.contacts
        <= result.certified_upper
        <= result.upper_bound
    )

    if result.optimal:
        assert result.contacts == result.certified_upper


def test_amino_acid_conversion():
    assert to_hp("ACDE", "amino") == "HHPP"


def test_interaction_strength():
    result = run(
        "HHHH",
        algorithm="AHPFO_MW_CORE",
        interaction_strength=2.5
    )

    assert result.contacts == 1
    assert result.energy == -2.5


@pytest.mark.parametrize(
    "sequence",
    ["", "HP", "HELLO"]
)
def test_invalid_sequence(sequence):
    with pytest.raises(ValueError):
        run(sequence)
