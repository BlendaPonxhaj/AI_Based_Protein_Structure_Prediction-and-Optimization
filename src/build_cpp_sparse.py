
"""Build experimental sparse C++ Beam+B&B.

Run:
    python -m src.build_cpp_sparse
"""

from pathlib import Path
import re
import subprocess
import sys

NATIVE = Path(__file__).resolve().parent / "native"
SOURCE = NATIVE / "beam_hp.cpp"
TARGET = NATIVE / "beam_hp_sparse.cpp"
BINARY = NATIVE / (
    "beam_hp_sparse.exe"
    if sys.platform == "win32" else "beam_hp_sparse"
)


def replace_once(text, old, new, description):
    if text.count(old) != 1:
        raise RuntimeError(
            f"Cannot find {description}; source may differ"
        )
    return text.replace(old, new, 1)


def create_source():
    s = SOURCE.read_text(encoding="utf-8")

    sparse = r"""
// Store only the occupied 64-cell blocks.
struct SparseBits {
    vector<pair<int, uint64_t>> parts;

    bool has(int p) const {
        int word = p >> 6;

        auto it = lower_bound(
            parts.begin(), parts.end(), word,
            [](const pair<int, uint64_t>& a, int b) {
                return a.first < b;
            }
        );

        return it != parts.end()
            && it->first == word
            && ((it->second >> (p & 63)) & 1ULL);
    }

    void set(int p) {
        int word = p >> 6;
        uint64_t bit = 1ULL << (p & 63);

        auto it = lower_bound(
            parts.begin(), parts.end(), word,
            [](const pair<int, uint64_t>& a, int b) {
                return a.first < b;
            }
        );

        if (it != parts.end() && it->first == word)
            it->second |= bit;
        else
            parts.insert(it, {word, bit});
    }
};
"""

    s = replace_once(
        s,
        "struct State {",
        sparse + "\nstruct State {",
        "State definition"
    )

    s = replace_once(
        s,
        "vector<uint64_t> occupied, hydrophobic;",
        "SparseBits occupied, hydrophobic;",
        "bitset type"
    )

    s, count = re.subn(
        r"s\.occupied\.assign\(words\s*,\s*0\);"
        r"\s*s\.hydrophobic\.assign\(words\s*,\s*0\);",
        "",
        s,
        count=1
    )

    if count != 1:
        raise RuntimeError(
            "Cannot find dense bitset initialization"
        )

    start = s.index("static bool has(")
    middle = s.index("static void set(", start)
    end = s.index("int neigh(", middle)

    s = (
        s[:start]
        + "static bool has(const SparseBits& b, int p) { "
          "return b.has(p); }\n"
        + "    static void set(SparseBits& b, int p) { "
          "b.set(p); }\n    "
        + s[end:]
    )

    cs = s.index("struct Candidate {")
    ce = s.index("struct Search {", cs)

    candidate = s[cs:ce]

    candidate = replace_once(
        candidate,
        "bool turned;",
        "bool turned;\n    size_t order;",
        "Candidate ordering field"
    )

    s = s[:cs] + candidate + s[ce:]

    s, count = re.subn(
        r"s\.turned\s*\|\|\s*py\s*!=\s*0\s*}\s*\);",
        "s.turned||py!=0, candidates.size()});",
        s,
        count=1
    )

    if count != 1:
        raise RuntimeError(
            "Cannot find Candidate insertion"
        )

    pattern = (
        r"stable_sort\s*\("
        r"\s*candidates\.begin\(\)\s*,"
        r"\s*candidates\.end\(\)\s*,"
        r"\s*\[\]\s*\("
        r"\s*const Candidate& a\s*,"
        r"\s*const Candidate& b\s*\)"
        r"\s*\{\s*return\s+a\.score\s*>\s*b\.score\s*;"
        r"\s*\}\s*\);"
    )

    replacement = """
            auto better = [](
                const Candidate& a,
                const Candidate& b
            ) {
                if (a.score != b.score)
                    return a.score > b.score;

                return a.order < b.order;
            };

            if (keep < candidates.size()) {
                nth_element(
                    candidates.begin(),
                    candidates.begin() + keep,
                    candidates.end(),
                    better
                );
            }

            sort(
                candidates.begin(),
                candidates.begin() + keep,
                better
            );"""

    s, count = re.subn(
        pattern,
        replacement,
        s,
        count=1
    )

    if count != 1:
        raise RuntimeError(
            "Cannot find original stable_sort"
        )

    TARGET.write_text(s, encoding="utf-8")

    return TARGET


def build():
    cpp = create_source()

    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-o",
            str(BINARY),
            str(cpp)
        ],
        check=True
    )

    print("Compiled:", BINARY)

    original = NATIVE / (
        "beam_hp.exe"
        if sys.platform == "win32" else "beam_hp"
    )

    if original.is_file():
        sequences = (
            "HPPHHPHPPHHPPHPHHPHPPHHPHPPHHPPHHPHPHPPH",
            "HPHHPPHPPHHPHHPPHHPPHPPHHPPHPPHHPPHPPHHPPHPHPHPHHPPHPPHHPPHHP",
            "H" * 80
        )

        checked = 0

        for seq in sequences:
            for seed in (0, 5):
                params = [
                    seq,
                    str(seed),
                    "300",
                    "10",
                    "3"
                ]

                outputs = []

                for binary in (original, BINARY):
                    proc = subprocess.run(
                        [str(binary), *params],
                        capture_output=True,
                        text=True,
                        check=True
                    )

                    outputs.append(
                        proc.stdout.strip().splitlines()
                    )

                a, b = outputs
                ax, bx = a[0].split(), b[0].split()

                # Ignore measured execution time.
                if (
                    ax[1:3] != bx[1:3]
                    or ax[4:] != bx[4:]
                    or a[1] != b[1]
                ):
                    raise AssertionError(
                        "Optimized engine differs from original"
                    )

                checked += 1

        print(
            f"PASS: {checked} fixed-work regression checks"
        )

    return BINARY


if __name__ == "__main__":
    build()
