
import json
import random
from pathlib import Path

import joblib
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.moves import random_protein, pivot
from src.energy import energy
from src.ml.features import extract
from data.sequences import SEQUENCES


MODEL_PATH = Path("results/energy_surrogate.joblib")
METADATA_PATH = Path("results/ml_dataset_split.json")


def generate_dataset(
    sequence_count=100,
    samples_per_sequence=40,
    seed=42
):
    rng = random.Random(seed)

    X = []
    y = []
    groups = []

    seen_sequences = set()
    generated_sequences = []

    benchmark_sequences = set(SEQUENCES)

    while len(seen_sequences) < sequence_count:
        length = rng.randint(10, 40)

        sequence = "".join(
            rng.choices(
                ["H", "P"],
                weights=[0.5, 0.5],
                k=length
            )
        )

        # Exclude duplicates and benchmark sequences
        if (
            sequence in seen_sequences
            or sequence in benchmark_sequences
        ):
            continue

        seen_sequences.add(sequence)
        generated_sequences.append(sequence)

        group_id = len(generated_sequences) - 1

        current = random_protein(sequence, rng)

        for i in range(samples_per_sequence):
            if i % 10 == 0:
                current = random_protein(sequence, rng)
            else:
                current = pivot(current, rng)

            X.append(extract(current))
            y.append(energy(current))
            groups.append(group_id)

    return (
        np.asarray(X, dtype=float),
        np.asarray(y, dtype=float),
        np.asarray(groups, dtype=int),
        generated_sequences
    )


def train(seed=42):
    # 1. Generate dataset
    X, y, groups, sequences = generate_dataset(
        seed=seed
    )

    # 2. Split by protein sequence
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=seed
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train = X[train_idx]
    X_test = X[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    # 3. Verify that groups do not overlap
    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])

    assert train_groups.isdisjoint(test_groups)

    train_sequences = [
        sequences[i]
        for i in sorted(train_groups)
    ]

    test_sequences = [
        sequences[i]
        for i in sorted(test_groups)
    ]

    assert set(train_sequences).isdisjoint(
        test_sequences
    )

    assert set(SEQUENCES).isdisjoint(
        set(train_sequences) | set(test_sequences)
    )

    # 4. Train Random Forest
    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=14,
        min_samples_leaf=2,
        random_state=seed,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # 5. Evaluate on unseen sequences
    predictions = model.predict(X_test)

    metrics = {
        "MAE": float(
            mean_absolute_error(y_test, predictions)
        ),
        "RMSE": float(
            np.sqrt(
                mean_squared_error(y_test, predictions)
            )
        ),
        "R2": float(
            r2_score(y_test, predictions)
        )
    }

    # 6. Save trained model
    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(model, MODEL_PATH)

    # 7. Save dataset split information
    metadata = {
        "random_seed": seed,
        "total_sequences": len(sequences),
        "training_sequences_count": len(train_sequences),
        "testing_sequences_count": len(test_sequences),
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
        "train_sequences": train_sequences,
        "test_sequences": test_sequences,
        "benchmark_sequences": list(SEQUENCES),
        "features_count": int(X.shape[1]),
        "metrics": metrics
    }

    with METADATA_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4
        )

    # 8. Print results
    print("\n=== MACHINE LEARNING RESULTS ===")

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples:  {len(X_test)}")

    print(
        f"Training sequences: {len(train_sequences)}"
    )

    print(
        f"Testing sequences:  {len(test_sequences)}"
    )

    print("\n=== EVALUATION METRICS ===")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Metadata saved to: {METADATA_PATH}")

    print(
        "\nBenchmark sequences excluded from training: YES"
    )

    return model, metrics


if __name__ == "__main__":
    train()
