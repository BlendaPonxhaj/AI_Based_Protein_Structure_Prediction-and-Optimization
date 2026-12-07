
import pytest

from src.minwalk_bound import (
    contact_upper_bound,
    minwalk_upper_bound
)


@pytest.mark.parametrize(
    "sequence, expected",
    [
        ("H", 0),
        ("HP", 0),
        ("PPPP", 0),
        ("HHHH", 1)
    ]
)
def test_minwalk_bound(sequence, expected):

    assert minwalk_upper_bound(sequence) == expected

    assert (
        minwalk_upper_bound(sequence)
        <= contact_upper_bound(sequence)
    )


@pytest.mark.parametrize(
    "sequence",
    ["", "HELLO"]
)
def test_invalid_bound_input(sequence):

    with pytest.raises(ValueError):
        contact_upper_bound(sequence)

    with pytest.raises(ValueError):
        minwalk_upper_bound(sequence)
