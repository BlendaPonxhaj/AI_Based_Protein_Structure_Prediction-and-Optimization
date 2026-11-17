
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
using Clock = chrono::steady_clock;

struct ExactEnumerator {
    string sequence;
    int n, side, offset, best = -1;

    vector<unsigned char> occupied;
    vector<int> current, best_path;

    uint64_t nodes = 0;
    uint64_t complete = 0;

    explicit ExactEnumerator(string s)
        : sequence(move(s)),
          n((int)sequence.size()),
          side(2 * n + 3),
          offset(n + 1),
          occupied((size_t)side * side, 0),
          current(n) {

        if (n < 3 || n > 20)
            throw runtime_error(
                "Exact enumeration supports length 3..20"
            );

        for (char c : sequence)
            if (c != 'H' && c != 'P')
                throw runtime_error(
                    "Only H/P allowed"
                );
    }

    int pos(int x, int y) const {
        return (y + offset) * side + x + offset;
    }

    void dfs(int i, int contacts, bool turned) {
        ++nodes;

        if (i == n) {
            ++complete;

            if (contacts > best) {
                best = contacts;
                best_path = current;
            }

            return;
        }

        int last = current[i - 1];

        const int moves[4] = {
            last + 1,
            last - 1,
            last + side,
            last - side
        };

        for (int next : moves) {
            if (occupied[next])
                continue;

            int y = next / side - offset;

            // Remove reflection symmetry.
            if (!turned && y < 0)
                continue;

            int extra = 0;

            if (sequence[i] == 'H') {
                for (int j = 0; j < i - 1; ++j) {
                    if (sequence[j] != 'H')
                        continue;

                    int old = current[j];

                    if (
                        next == old + 1 ||
                        next == old - 1 ||
                        next == old + side ||
                        next == old - side
                    ) {
                        ++extra;
                    }
                }
            }

            current[i] = next;
            occupied[next] = 1;

            dfs(
                i + 1,
                contacts + extra,
                turned || y != 0
            );

            occupied[next] = 0;
        }
    }

    void solve() {
        // Fix translation and rotation.
        current[0] = pos(0, 0);
        current[1] = pos(1, 0);

        occupied[current[0]] = 1;
        occupied[current[1]] = 1;

        auto start = Clock::now();

        dfs(2, 0, false);

        double seconds =
            chrono::duration<double>(
                Clock::now() - start
            ).count();

        cout << "STATUS OPTIMAL\n";
        cout << "CONTACTS " << best << '\n';
        cout << "ENERGY " << -best << '\n';
        cout << "COMPLETE_FOLDS " << complete << '\n';
        cout << "VISITED_STATES " << nodes << '\n';
        cout << "SECONDS " << seconds << '\n';

        cout << "COORDS";

        for (int cell : best_path) {
            cout << ' '
                 << cell % side - offset
                 << ','
                 << cell / side - offset;
        }

        cout << '\n';
    }
};

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            cerr
                << "Usage: hp_exact_bruteforce SEQUENCE\n";
            return 2;
        }

        ExactEnumerator(argv[1]).solve();

    } catch (const exception& e) {
        cerr << "ERROR " << e.what() << '\n';
        return 1;
    }
}
