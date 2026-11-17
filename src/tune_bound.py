
"""Tune the Branch-and-Bound ranking weight on fixed development sequences."""

import random
from statistics import mean

from src.algorithms.beam_branch_bound import run

WEIGHTS = [0.0, 0.03, 0.07, 0.12, 0.20]
LENGTHS = [40, 50, 60, 80]
REPEATS = 10
SECONDS = 1.0


def make_sequences():
    rng = random.Random(2027)
    sequences = []

    for length in LENGTHS:
        for _ in range(2):
            seq = "".join(
                rng.choices("HP", k=length)
            )
            sequences.append(seq)

    return sequences


def main():
    sequences = make_sequences()
    results = []

    print("BEAM + B&B HEURISTIC TUNING")
    print("=" * 55)

    for weight in WEIGHTS:
        contacts = []
        times = []
        best_per_case = []

        for seq in sequences:
            case_contacts = []

            for seed in range(REPEATS):
                result = run(
                    seq,
                    seed=seed,
                    beam_width=300,
                    restarts=1000,
                    time_budget_s=SECONDS,
                    bound_weight=weight
                )

                case_contacts.append(-result.energy)
                contacts.append(-result.energy)
                times.append(result.seconds)

            best_per_case.append(max(case_contacts))

        avg = mean(contacts)
        avg_time = mean(times)

        results.append((weight, avg, avg_time))

        print(
            f"weight={weight:.2f} | "
            f"mean_contacts={avg:.3f} | "
            f"mean_time={avg_time:.3f}s | "
            f"best_per_case={best_per_case}",
            flush=True
        )

    winner = max(results, key=lambda row: row[1])

    print("\nBEST DEVELOPMENT CONFIGURATION")
    print(f"Weight: {winner[0]}")
    print(f"Mean contacts: {winner[1]:.3f}")
    print(f"Mean time: {winner[2]:.3f}s")
    print(
        "\nNote: This weight must still be evaluated "
        "on separate unseen test sequences."
    )


if __name__ == "__main__":
    main()
