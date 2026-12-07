
"""MINWALK-inspired upper bound for 2D HP protein folding.

Based on Giaquinta & Pozzi (2013), Theorem 2.
This implements the proven upper bound, not full MINWALK.
"""

from math import isqrt


def ceil_sqrt(value: int) -> int:
    root = isqrt(value)
    return root + (root * root != value)


def contact_upper_bound(sequence: str) -> int:
    """Calculate the parity-based H-H contact upper bound."""

    if not sequence or any(c not in "HP" for c in sequence):
        raise ValueError(
            "Sequence must be nonempty and contain only H/P"
        )

    if len(sequence) < 3:
        return 0

    capacities = [0, 0]
    last = len(sequence) - 1

    for i, aa in enumerate(sequence):
        if aa == "H":
            capacities[i % 2] += (
                3 if i in (0, last) else 2
            )

    return min(capacities)



def minwalk_upper_bound(sequence: str) -> int:
    if not sequence or any(c not in "HP" for c in sequence):
        raise ValueError("Sequence must contain only H/P")

    if len(sequence) < 3:
        return 0

    m = sequence.count("H")

    hh_bonds = sum(
        sequence[i:i + 2] == "HH"
        for i in range(len(sequence) - 1)
    )

    p_singlets = sum(
        sequence[i - 1:i + 2] == "HPH"
        for i in range(1, len(sequence) - 1)
    )

    # Exact integer equivalent of ceil(2 * sqrt(A)).
    area_bound = max(
        0,
        2 * m
        - hh_bonds
        - ceil_sqrt(4 * (m + p_singlets))
    )

    parity_bound = contact_upper_bound(sequence)

    return min(parity_bound, area_bound)


def bound_details(sequence: str) -> dict:
    parity = contact_upper_bound(sequence)
    combined = minwalk_upper_bound(sequence)

    m = sequence.count("H")

    hh_bonds = sum(
        sequence[i:i + 2] == "HH"
        for i in range(len(sequence) - 1)
    )

    p_singlets = sum(
        sequence[i - 1:i + 2] == "HPH"
        for i in range(1, len(sequence) - 1)
    )

    area_bound = max(
        0,
        2 * m
        - hh_bonds
        - ceil_sqrt(4 * (m + p_singlets))
    )

    return {
        "length": len(sequence),
        "h_count": m,
        "hh_bonds": hh_bonds,
        "p_singlets": p_singlets,
        "parity_bound": parity,
        "area_bound": area_bound,
        "combined_bound": combined,
        "tightening": parity - combined,
    }


if __name__ == "__main__":
    import argparse
    import random

    parser = argparse.ArgumentParser()

    parser.add_argument("--sequence")
    parser.add_argument(
        "--cohort-seed",
        type=int,
        default=2051
    )
    parser.add_argument(
        "--per-length",
        type=int,
        default=6
    )

    args = parser.parse_args()

    if args.sequence:
        print(bound_details(args.sequence.upper()))
    else:
        rng = random.Random(args.cohort_seed)

        for n in (20, 30, 40, 50, 60, 80):
            results = []

            for j in range(args.per_length):
                density = (0.3, 0.5, 0.7)[j % 3]

                seq = "".join(
                    "H" if rng.random() < density else "P"
                    for _ in range(n)
                )

                results.append(bound_details(seq))

            tightened = sum(
                r["tightening"] > 0 for r in results
            )

            mean_reduction = sum(
                r["tightening"] for r in results
            ) / len(results)

            print(
                f"N={n}: tightened={tightened}/{len(results)}, "
                f"mean_bound_reduction={mean_reduction:.2f}"
            )
