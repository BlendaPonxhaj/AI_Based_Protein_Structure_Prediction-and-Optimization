import pytest

from src.protein import Protein
from src.energy import energy


def test_contact():
    p = Protein(
        "HPPH",
        ((0, 0), (1, 0), (1, 1), (0, 1))
    )

    assert energy(p) == -1


def test_overlap_raises():
    p = Protein(
        "HHH",
        ((0, 0), (1, 0), (0, 0))
    )

    with pytest.raises(ValueError):
        energy(p)