
import numpy as np

from src.protein import Protein
from src.validation import is_valid


def extract(protein: Protein) -> np.ndarray:
    if not is_valid(protein):
        raise ValueError("Invalid protein structure")

    coords = np.asarray(protein.coords, dtype=float)
    sequence = protein.sequence
    n = protein.length

    # 1. Protein composition
    h_count = sequence.count("H")
    p_count = sequence.count("P")
    h_ratio = h_count / n

    # 2. Geometrical properties
    center = coords.mean(axis=0)
    radius_gyration = np.mean(
        np.sum((coords - center) ** 2, axis=1)
    )

    spans = np.ptp(coords, axis=0)
    width = spans[0] + 1
    height = spans[1] + 1

    bounding_area = width * height
    density = n / bounding_area

    # 3. Hydrophobic compactness
    h_indices = [
        i for i, aa in enumerate(sequence)
        if aa == "H"
    ]

    if h_indices:
        h_coords = coords[h_indices]
        h_center = h_coords.mean(axis=0)

        h_radius = np.mean(
            np.sum((h_coords - h_center) ** 2, axis=1)
        )
    else:
        h_radius = 0.0

    # 4. Number of bends
    bends = 0

    for i in range(1, n - 1):
        previous = coords[i] - coords[i - 1]
        following = coords[i + 1] - coords[i]

        if not np.array_equal(previous, following):
            bends += 1

    # 5. Non-consecutive contacts
    occupied = {
        point: i
        for i, point in enumerate(protein.coords)
    }

    total_contacts = 0
    hp_contacts = 0
    pp_contacts = 0

    for i, (x, y) in enumerate(protein.coords):
        for dx, dy in [(1, 0), (0, 1)]:
            j = occupied.get((x + dx, y + dy))

            if j is None or abs(i - j) <= 1:
                continue

            total_contacts += 1

            pair = sequence[i] + sequence[j]

            if pair in ("HP", "PH"):
                hp_contacts += 1

            elif pair == "PP":
                pp_contacts += 1

    # 6. Final feature vector
    features = [
        n,
        h_count,
        p_count,
        h_ratio,
        radius_gyration,
        h_radius,
        width,
        height,
        bounding_area,
        density,
        bends,
        bends / max(n - 2, 1),
        hp_contacts,
        pp_contacts
    ]

    return np.asarray(features, dtype=float)
