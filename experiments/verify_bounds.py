
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "src/native"

HARNESS = r'''
#define main original_main
#include "hp_profiled.cpp"
#undef main

#include <set>

using Point = pair<int, int>;

int distance_between(Point a, Point b) {
    return abs(a.first - b.first)
         + abs(a.second - b.second);
}

// Independent energy evaluation.
int contacts_of(
    const string& seq,
    const vector<Point>& path
) {
    int score = 0;

    for (int i = 0; i < int(path.size()); ++i) {
        for (int j = i + 2; j < int(path.size()); ++j) {
            if (
                seq[i] == 'H' &&
                seq[j] == 'H' &&
                distance_between(path[i], path[j]) == 1
            ) {
                ++score;
            }
        }
    }

    return score;
}

// Exhaustive search without energetic pruning.
void enumerate(
    const string& seq,
    vector<Point>& path,
    set<Point>& occupied,
    int& best
) {
    if (path.size() == seq.size()) {
        best = max(best, contacts_of(seq, path));
        return;
    }

    const auto [x, y] = path.back();

    for (Point p : {
        Point{x + 1, y},
        Point{x - 1, y},
        Point{x, y + 1},
        Point{x, y - 1}
    }) {
        if (!occupied.insert(p).second)
            continue;

        path.push_back(p);

        enumerate(seq, path, occupied, best);

        path.pop_back();
        occupied.erase(p);
    }
}

int reference_optimum(const string& seq) {
    vector<Point> path{{0, 0}, {1, 0}};

    set<Point> occupied(
        path.begin(),
        path.end()
    );

    int best = 0;

    enumerate(seq, path, occupied, best);

    return best;
}

// Verify each optimization stage independently.
bool verify(
    const string& seq,
    int expected,
    int mode
) {
    profile = Profile{};
    profile.start = Clock::now();

    Exact ex(seq, 60.0);

    if (mode >= 1) {
        ex.upper = min(
            ex.upper,
            minwalk_area_bound(seq)
        );
    }

    ex.use_exposed = mode >= 2;
    ex.use_core = mode >= 3;

    if (ex.upper < expected)
        return false;

    ex.start = Clock::now();

    ex.path[0] = ex.pos(0, 0);
    ex.path[1] = ex.pos(1, 0);

    ex.grid[ex.path[0]] =
        seq[0] == 'H' ? 2 : 1;

    ex.grid[ex.path[1]] =
        seq[1] == 'H' ? 2 : 1;

    ex.dfs(
        2,
        0,
        seq[0] == 'H' ? 3 : 0,
        seq[1] == 'H' ? 3 : 0,
        false
    );

    if (
        ex.timed_out ||
        ex.best != expected
    ) {
        return false;
    }

    // Independently validate returned structure.
    vector<Point> path;
    set<Point> occupied;

    for (int p : ex.best_path) {
        Point q{
            p % ex.side - ex.off,
            p / ex.side - ex.off
        };

        if (!occupied.insert(q).second)
            return false;

        if (
            !path.empty() &&
            distance_between(path.back(), q) != 1
        ) {
            return false;
        }

        path.push_back(q);
    }

    return contacts_of(seq, path) == expected;
}

int main() {
    int checked = 0;

    for (int n = 3; n <= 10; ++n) {

        // Generate every possible HP sequence.
        for (int mask = 0; mask < (1 << n); ++mask) {

            string seq(n, 'P');

            for (int i = 0; i < n; ++i) {
                if (mask & (1 << i))
                    seq[i] = 'H';
            }

            int expected = reference_optimum(seq);

            for (int mode = 0; mode < 4; ++mode) {
                if (!verify(seq, expected, mode)) {
                    cerr
                        << "FAILED: " << seq
                        << " mode=" << mode
                        << " optimum=" << expected
                        << '\n';

                    return 1;
                }
            }

            ++checked;
        }

        cout << "Length " << n << ": passed" << endl;
    }

    cout << "Sequences: " << checked << '\n';
    cout << "Exact checks: " << 4 * checked << '\n';
    cout << "All comparisons passed." << endl;
}
'''


def main():
    with tempfile.TemporaryDirectory() as directory:

        directory = Path(directory)

        source = directory / "verify.cpp"
        binary = directory / "verify.exe"

        source.write_text(
            HARNESS,
            encoding="utf-8"
        )

        subprocess.run(
            [
                "g++",
                "-O2",
                "-std=c++17",
                "-I",
                str(NATIVE),
                str(source),
                "-o",
                str(binary)
            ],
            check=True
        )

        subprocess.run(
            [str(binary)],
            check=True
        )


if __name__ == "__main__":
    main()
