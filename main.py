
import argparse

from src.algorithms.ahpfo import run


ALGORITHMS = (
    "AHPFO_MW_CORE",
    "BEAM",
    "EXACT",
    "REMC"
)


def main():
    parser = argparse.ArgumentParser(
        description="2D HP protein optimization"
    )

    parser.add_argument(
        "--sequence",
        default="HPHHPHPHHP"
    )

    parser.add_argument(
        "--algorithm",
        choices=ALGORITHMS,
        default="AHPFO_MW_CORE"
    )

    parser.add_argument(
        "--mode",
        choices=("hp", "amino"),
        default="hp"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--seconds",
        type=float,
        default=2.0
    )

    parser.add_argument(
        "--width",
        type=int,
        default=300
    )

    parser.add_argument(
        "--strength",
        type=float,
        default=1.0
    )

    args = parser.parse_args()

    result = run(
        sequence=args.sequence,
        algorithm=args.algorithm,
        input_mode=args.mode,
        seed=args.seed,
        seconds=args.seconds,
        beam_width=args.width,
        interaction_strength=args.strength
    )

    print(f"Algorithm: {result.algorithm}")
    print(f"HP sequence: {result.protein.sequence}")
    print(f"Energy: {result.energy:g}")
    print(f"Contacts: {result.contacts}")
    print(f"Certified upper bound: {result.certified_upper}")
    print(f"Status: {result.status}")
    print(f"Runtime: {result.wall_seconds:.4f} s")

    if result.peak_ram_mib is not None:
        print(
            f"Peak native RAM: "
            f"{result.peak_ram_mib:.2f} MiB"
        )

    print(
        f"Beam candidates: "
        f"{result.beam_stats['generated'] + result.anchor_stats['generated']}"
    )

    print(f"Exact DFS nodes: {result.exact_nodes}")

    print(
        f"REMC attempts: "
        f"{result.remc_stats['attempts']}"
    )

    print(f"Coordinates: {result.protein.coords}")


if __name__ == "__main__":
    main()
