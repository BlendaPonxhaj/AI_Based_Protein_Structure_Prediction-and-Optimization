
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace std;
using Clock = chrono::steady_clock;

struct Exact {

    string seq;

    int n, side, off;
    int upper, parity_upper;
    int best = 0;

    vector<unsigned char> grid;

    vector<int> path;
    vector<int> best_path;

    vector<int> even_suffix;
    vector<int> odd_suffix;

    uint64_t nodes = 0;
    uint64_t pruned = 0;

    bool timed_out = false;

    double seconds;

    Clock::time_point start;

    Exact(string s, double sec)
        : seq(move(s)),
          n((int)seq.size()),
          side(2 * n + 3),
          off(n + 1),
          seconds(sec) {

        if (
            n < 3 || n > 200 ||
            !isfinite(sec) || sec <= 0
        ) {
            throw runtime_error(
                "Invalid arguments"
            );
        }

        for (char c : seq) {
            if (c != 'H' && c != 'P') {
                throw runtime_error(
                    "Only H/P allowed"
                );
            }
        }

        grid.assign(side * side, 0);

        path.resize(n);
        best_path.resize(n);

        even_suffix.assign(n + 1, 0);
        odd_suffix.assign(n + 1, 0);

        int h = 0;
        int cov = 0;
        int pairs = 0;

        for (int i = n - 1; i >= 0; --i) {

            even_suffix[i] = even_suffix[i + 1];
            odd_suffix[i] = odd_suffix[i + 1];

            if (seq[i] == 'H') {

                ++h;

                int cap =
                    (i == 0 || i == n - 1)
                    ? 3 : 2;

                if (i % 2) {
                    odd_suffix[i] += cap;
                } else {
                    even_suffix[i] += cap;
                }

                if (
                    i + 1 < n &&
                    seq[i + 1] == 'H'
                ) {
                    ++cov;
                }

                for (
                    int j = i + 3;
                    j < n;
                    j += 2
                ) {
                    pairs += seq[j] == 'H';
                }
            }
        }

        // Original parity upper bound.
        parity_upper = min(
            even_suffix[0],
            odd_suffix[0]
        );

        // Geometric upper bound.
        int perimeter =
            2 * h
            - (int)ceil(2 * sqrt(double(h)))
            - cov;

        // Combined admissible upper bound.
        upper = min({
            parity_upper,
            pairs,
            perimeter
        });

        // Valid fallback: straight chain.
        for (int i = 0; i < n; ++i) {
            best_path[i] = pos(i, 0);
        }
    }

    int pos(int x, int y) const {
        return (y + off) * side + x + off;
    }

    double elapsed() const {
        return chrono::duration<double>(
            Clock::now() - start
        ).count();
    }

    void dfs(
        int i,
        int contacts,
        int oe,
        int oo,
        bool turned
    ) {

        ++nodes;

        // Periodic deadline check.
        if (
            (nodes & 2047ULL) == 0 &&
            elapsed() >= seconds
        ) {
            timed_out = true;
            return;
        }

        if (best == upper || timed_out) {
            return;
        }

        // Complete valid structure.
        if (i == n) {

            if (contacts > best) {
                best = contacts;
                best_path = path;
            }

            return;
        }

        // Branch-and-Bound.
        int a = even_suffix[i];
        int b = odd_suffix[i];

        int ub = min(
            upper,
            contacts + min({
                a + b,
                oe + a,
                oo + b
            })
        );

        if (ub <= best) {
            ++pruned;
            return;
        }

        int last = path[i - 1];

        int dirs[4] = {
            1, -1, side, -side
        };

        struct Move {
            int p;
            int extra;
            int adj;
            int free;
            int y;
        };

        Move moves[4];

        int count = 0;

        bool h = seq[i] == 'H';

        for (int d : dirs) {

            int q = last + d;

            // No overlapping residues.
            if (grid[q]) {
                continue;
            }

            int y = q / side - off;

            // Remove reflection symmetry.
            if (!turned && y < 0) {
                continue;
            }

            int adj = 0;
            int free = 0;

            for (int t : dirs) {
                adj += grid[q + t] == 2;
                free += grid[q + t] == 0;
            }

            // Trapped unfinished chain.
            if (i < n - 1 && free == 0) {
                continue;
            }

            int extra = h
                ? adj - int(grid[last] == 2)
                : 0;

            moves[count++] = {
                q, extra, adj, free, y
            };
        }

        // Explore promising moves first.
        // This changes order, not completeness.
        for (int k = 1; k < count; ++k) {

            Move v = moves[k];

            int j = k;

            while (
                j > 0 &&
                moves[j - 1].extra < v.extra
            ) {
                moves[j] = moves[j - 1];
                --j;
            }

            moves[j] = v;
        }

        for (int k = 0; k < count; ++k) {

            const auto m = moves[k];

            int ne = oe;
            int no = oo;

            if (i & 1) {

                ne -= m.adj;

                if (h) {
                    no += m.free;
                }

            } else {

                no -= m.adj;

                if (h) {
                    ne += m.free;
                }
            }

            // Place residue.
            path[i] = m.p;
            grid[m.p] = h ? 2 : 1;

            dfs(
                i + 1,
                contacts + m.extra,
                ne,
                no,
                turned || m.y != 0
            );

            // Backtracking.
            grid[m.p] = 0;

            if (
                timed_out ||
                best == upper
            ) {
                return;
            }
        }
    }

    void solve() {

        start = Clock::now();

        // Remove translation and rotation.
        path[0] = pos(0, 0);
        path[1] = pos(1, 0);

        grid[path[0]] =
            seq[0] == 'H' ? 2 : 1;

        grid[path[1]] =
            seq[1] == 'H' ? 2 : 1;

        dfs(
            2,
            0,
            seq[0] == 'H' ? 3 : 0,
            seq[1] == 'H' ? 3 : 0,
            false
        );

        bool optimal =
            !timed_out || best == upper;

        cout << setprecision(8);

        cout << "STATUS "
             << (optimal ? "OPTIMAL" : "FEASIBLE")
             << '\n';

        cout << "CONTACTS " << best << '\n';

        cout << "ENERGY " << -best << '\n';

        cout << "PARITY_UB "
             << parity_upper << '\n';

        cout << "GLOBAL_UB "
             << (optimal ? best : upper)
             << '\n';

        cout << "NODES " << nodes << '\n';

        cout << "PRUNED " << pruned << '\n';

        cout << "SECONDS " << elapsed() << '\n';

        cout << "COORDS";

        for (int p : best_path) {
            cout << ' '
                 << p % side - off
                 << ','
                 << p / side - off;
        }

        cout << '\n';
    }
};

int main(int argc, char** argv) {

    try {

        if (argc != 3) {
            throw runtime_error(
                "Usage: hp_exact_bb SEQUENCE SECONDS"
            );
        }

        Exact(
            argv[1],
            stod(argv[2])
        ).solve();

    } catch (const exception& e) {

        cerr << "ERROR "
             << e.what()
             << '\n';

        return 1;
    }
}
