
"""Compare incremental REMC with the original full evaluator."""

from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / 'src/native'


HARNESS = r'''
#define main hp_original_main
#include "hp_profiled.cpp"
#undef main

int main() {

    mt19937_64 random(20261206);

    uint64_t checked = 0;
    uint64_t delta_checks = 0;
    uint64_t invalid = 0;
    uint64_t rollbacks = 0;

    for (int n : {3, 4, 10, 20, 50, 100, 200}) {

        for (int trial = 0; trial < 8; ++trial) {

            string seq(n, 'H');

            for (char& c : seq) {

                if (
                    trial != 0 &&
                    random() % 3 == 0
                )
                    c = 'P';
            }

            Tempering fast(seq, random());

            Tempering full(seq, 1);

            fast.use_delta = true;

            vector<int> old(n), moved;

            for (int i = 0; i < n; ++i)
                old[i] = fast.center + i;

            int score = full.evaluate(old);

            fast.rebuild_occupancy(old);

            for (int step = 0; step < 4000; ++step) {

                vector<int> q = old;

                bool ok =
                    random() % 10 == 0
                        ? fast.pivot(old, q)
                        : fast.pull(old, q);

                if (!ok)
                    continue;

                moved.clear();

                for (int i = 0; i < n; ++i) {

                    if (q[i] != old[i])
                        moved.push_back(i);
                }

                bool delta =
                    q[0] == old[0]
                    && moved.size() <= size_t(n / 2);

                vector<int> expected_path = q;

                int expected =
                    full.evaluate(expected_path);

                int actual =
                    delta
                        ? fast.evaluate_delta(
                            old,
                            q,
                            score,
                            moved
                        )
                        : fast.evaluate(q);

                ++checked;

                delta_checks += delta;

                if (
                    actual != expected ||
                    (
                        actual >= 0 &&
                        q != expected_path
                    )
                ) {

                    cerr
                        << "Mismatch: n="
                        << n
                        << " trial="
                        << trial
                        << " step="
                        << step
                        << " expected="
                        << expected
                        << " actual="
                        << actual
                        << '\n';

                    return 1;
                }

                if (actual < 0) {

                    ++invalid;

                    if (!delta)
                        fast.rebuild_occupancy(old);

                } else if (random() % 3 != 0) {

                    old = q;

                    score = actual;

                } else {

                    ++rollbacks;

                    if (delta)
                        fast.rollback_delta(
                            old,
                            q,
                            moved
                        );
                    else
                        fast.rebuild_occupancy(old);
                }

                // Validate occupancy.

                for (int i = 0; i < n; ++i) {

                    if (
                        fast.seen[old[i]] != fast.stamp
                        || fast.index[old[i]] != i
                    ) {

                        cerr
                            << "Occupancy mismatch\n";

                        return 2;
                    }
                }

                // Detect stale occupancy entries.

                if (step % 100 == 0) {

                    int occupied = 0;

                    for (int v : fast.seen)
                        occupied += v == fast.stamp;

                    if (occupied != n) {

                        cerr
                            << "Stale occupancy entry\n";

                        return 3;
                    }
                }
            }
        }
    }

    cout
        << "Checked proposals: "
        << checked
        << '\n'

        << "Incremental evaluations: "
        << delta_checks
        << '\n'

        << "Invalid proposals: "
        << invalid
        << '\n'

        << "Rejected valid proposals: "
        << rollbacks
        << '\n'

        << "All comparisons passed.\n";
}
'''


def main():

    with tempfile.TemporaryDirectory() as directory:

        directory = Path(directory)

        source = directory / 'verify.cpp'

        binary = directory / 'verify.exe'

        source.write_text(
            HARNESS,
            encoding='utf-8'
        )

        subprocess.run(
            [
                'g++',
                '-std=c++17',
                '-O2',
                '-I',
                str(NATIVE),
                str(source),
                '-o',
                str(binary)
            ],
            check=True
        )

        subprocess.run(
            [str(binary)],
            check=True
        )


if __name__ == '__main__':
    main()
