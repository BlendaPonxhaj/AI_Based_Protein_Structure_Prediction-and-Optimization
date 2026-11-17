
#define main sparse_original_main
#include "beam_hp_sparse.cpp"
#undef main


struct Replica {
    vector<int> p;
    int contacts;
};


struct Tempering {

    const string& seq;

    int n, side, center;

    vector<int> seen, index;

    int stamp = 0;

    mt19937_64 rng;

    uniform_real_distribution<double> u{0, 1};

    uint64_t attempts = 0;
    uint64_t valid = 0;
    uint64_t accepted = 0;
    uint64_t swaps = 0;


    Tempering(const string& s, uint64_t seed)
        : seq(s),
          n(int(s.size())),
          side(4 * n + 9),
          center((side / 2) * side + side / 2),
          seen(side * side, 0),
          index(side * side, 0),
          rng(seed) {}


    int rand_int(int k) {
        return int(rng() % uint64_t(k));
    }


    bool adjacent(int a, int b) const {

        int d = abs(a - b);

        return d == 1 || d == side;
    }


    bool empty(
        const vector<int>& p,
        int q
    ) const {

        return find(
            p.begin(),
            p.end(),
            q
        ) == p.end();
    }


    int direction(int k) const {

        const int dirs[4] = {
            1, -1, side, -side
        };

        return dirs[k];
    }


    // Normalize translation and independently
    // validate every generated conformation.

    int evaluate(vector<int>& p) {

        int shift = center - p[0];

        if (++stamp == 2147483647) {

            fill(
                seen.begin(),
                seen.end(),
                0
            );

            stamp = 1;
        }

        int score = 0;

        for (int i = 0; i < n; ++i) {

            p[i] += shift;

            int q = p[i];

            if (
                q < side ||
                q >= side * (side - 1) ||
                q % side == 0 ||
                q % side == side - 1
            ) {
                return -1;
            }

            // Consecutive residues must be adjacent.
            if (
                i &&
                !adjacent(q, p[i - 1])
            ) {
                return -1;
            }

            // Reject overlapping residues.
            if (seen[q] == stamp) {
                return -1;
            }

            // Count nonconsecutive H-H contacts.
            if (seq[i] == 'H') {

                for (int k = 0; k < 4; ++k) {

                    int a = q + direction(k);

                    if (
                        seen[a] == stamp &&
                        index[a] < i - 1 &&
                        seq[index[a]] == 'H'
                    ) {
                        ++score;
                    }
                }
            }

            seen[q] = stamp;
            index[q] = i;
        }

        return score;
    }


    bool inside(int i) const {

        return i >= 0 && i < n;
    }


    // Pull moves in both chain directions.

    bool pull(
        const vector<int>& old,
        vector<int>& q
    ) {

        int i = rand_int(n);

        int d = rand_int(2) ? 1 : -1;

        int anchor = i - d;
        int next = i + d;

        // Single-residue end move.

        if (!inside(next)) {

            if (!inside(anchor)) {
                return false;
            }

            q[i] = old[anchor]
                 + direction(rand_int(4));

            return empty(old, q[i]);
        }

        // End pull.

        if (!inside(anchor)) {

            int l = old[i]
                  + direction(rand_int(4));

            int c = l
                  + direction(rand_int(4));

            if (
                !empty(old, l) ||
                !empty(old, c)
            ) {
                return false;
            }

            q[i] = c;
            q[next] = l;

        } else {

            // Interior pull move.

            int bond = abs(
                old[i] - old[anchor]
            );

            int perp = (
                bond == 1 ? side : 1
            ) * (
                rand_int(2) ? 1 : -1
            );

            int l = old[anchor] + perp;
            int c = old[i] + perp;

            if (!empty(old, l)) {
                return false;
            }

            q[i] = l;

            // Corner move.
            if (c == old[next]) {
                return true;
            }

            if (!empty(old, c)) {
                return false;
            }

            q[next] = c;
        }

        // Propagate the pull if needed.

        for (
            int j = i + 2 * d;
            inside(j);
            j += d
        ) {

            if (
                adjacent(
                    q[j - d],
                    old[j]
                )
            ) {
                break;
            }

            q[j] = old[j - 2 * d];
        }

        return true;
    }


    // Secondary neighborhood:
    // rotate a segment around a pivot.

    bool pivot(
        const vector<int>& old,
        vector<int>& q
    ) {

        int i = rand_int(n);

        int d = rand_int(2) ? 1 : -1;

        int a = old[i];

        int ax = a % side;
        int ay = a / side;

        int rot = 1 + rand_int(3);

        for (
            int j = i + d;
            inside(j);
            j += d
        ) {

            int x = old[j] % side - ax;
            int y = old[j] / side - ay;

            if (rot == 1) {

                q[j] = a - y + x * side;

            } else if (rot == 2) {

                q[j] = a - x - y * side;

            } else {

                q[j] = a + y - x * side;
            }
        }

        return true;
    }


    void run(
        Search& beam,
        double seconds
    ) {

        if (
            n < 3 ||
            beam.best_contacts >= beam.bound
        ) {
            return;
        }

        const double temp[] = {
            0.25, 0.40, 0.60, 0.85,
            1.15, 1.50, 2.00, 2.80
        };

        const int R = 8;

        vector<int> start(n);
        vector<int> q(n);

        int bx = beam.xof(beam.best[0]);
        int by = beam.yof(beam.best[0]);

        // Initialize replicas using Sparse Beam.

        for (int i = 0; i < n; ++i) {

            start[i] =
                center
                + beam.xof(beam.best[i]) - bx
                + (
                    beam.yof(beam.best[i]) - by
                ) * side;
        }

        int initial = evaluate(start);

        if (initial != beam.best_contacts) {

            throw runtime_error(
                "Invalid seed fold"
            );
        }

        vector<Replica> r(
            R,
            {start, initial}
        );

        uint64_t round = 0;

        while (
            beam.elapsed() < seconds &&
            beam.best_contacts < beam.bound
        ) {

            for (int k = 0; k < R; ++k) {

                for (
                    int step = 0;
                    step < 16;
                    ++step
                ) {

                    if (
                        beam.best_contacts >= beam.bound ||
                        beam.elapsed() >= seconds
                    ) {
                        return;
                    }

                    ++attempts;

                    q = r[k].p;

                    // 90% pull moves, 10% pivot moves.

                    bool ok = (
                        rand_int(10) == 0
                    )
                        ? pivot(r[k].p, q)
                        : pull(r[k].p, q);

                    if (!ok) {
                        continue;
                    }

                    int c = evaluate(q);

                    if (c < 0) {
                        continue;
                    }

                    ++valid;

                    int delta =
                        c - r[k].contacts;

                    // Metropolis-style acceptance.

                    if (
                        delta >= 0 ||
                        u(rng) <
                        exp(double(delta) / temp[k])
                    ) {

                        r[k].p.swap(q);

                        r[k].contacts = c;

                        ++accepted;
                    }

                    // Preserve global best solution.

                    if (c > beam.best_contacts) {

                        beam.best_contacts = c;

                        const auto& p = r[k].p;

                        for (int i = 0; i < n; ++i) {

                            beam.best[i] = beam.pos(
                                p[i] % side - center % side,
                                p[i] / side - center / side
                            );
                        }
                    }
                }
            }

            // Exchange neighboring replicas.

            for (
                int k = int(round++ % 2);
                k + 1 < R;
                k += 2
            ) {

                double logp = (
                    1 / temp[k]
                    - 1 / temp[k + 1]
                ) * (
                    r[k + 1].contacts
                    - r[k].contacts
                );

                if (
                    logp >= 0 ||
                    u(rng) < exp(logp)
                ) {

                    swap(r[k], r[k + 1]);

                    ++swaps;
                }
            }
        }
    }
};


int main(int argc, char** argv) {

    try {

        if (argc != 6 && argc != 7) {

            throw runtime_error(
                "Usage: hp_remc SEQ SEED WIDTH "
                "SECONDS RESTARTS [BEAM_SHARE]"
            );
        }

        string seq = argv[1];

        uint64_t seed = stoull(argv[2]);

        int width = stoi(argv[3]);

        double budget = stod(argv[4]);

        int restarts = stoi(argv[5]);

        double share = argc == 7
            ? stod(argv[6])
            : 0.20;

        if (
            width < 1 ||
            width > 20000 ||
            restarts < 1 ||
            !isfinite(budget) ||
            budget <= 0 ||
            budget > 600 ||
            !isfinite(share) ||
            share <= 0 ||
            share >= 1
        ) {

            throw runtime_error(
                "Invalid arguments"
            );
        }

        // Phase 1: Sparse Beam Search.

        Search beam(
            seq,
            seed,
            budget * share,
            .2,
            .3,
            .07
        );

        beam.run(
            width,
            restarts,
            true,
            seed
        );

        // Phase 2: Replica Exchange.

        Tempering mc(
            seq,
            seed ^ 0x9e3779b97f4a7c15ULL
        );

        mc.run(
            beam,
            budget
        );

        beam.output();

        cout << "REMC "
             << mc.attempts << ' '
             << mc.valid << ' '
             << mc.accepted << ' '
             << mc.swaps << '\n';

        return 0;

    } catch (const exception& e) {

        cerr << "ERROR "
             << e.what()
             << '\n';

        return 1;
    }
}
