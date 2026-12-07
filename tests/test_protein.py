
from src.protein import Protein
from src.validation import is_valid


def test_valid_structure():
    protein = Protein(
        "HPH",
        ((0, 0), (1, 0), (1, 1))
    )

    assert is_valid(protein)


def test_overlapping_structure():
    protein = Protein(
        "HPH",
        ((0, 0), (1, 0), (0, 0))
    )

    assert not is_valid(protein)


def test_disconnected_structure():
    protein = Protein(
        "HPH",
        ((0, 0), (2, 0), (3, 0))
    )

    assert not is_valid(protein)
