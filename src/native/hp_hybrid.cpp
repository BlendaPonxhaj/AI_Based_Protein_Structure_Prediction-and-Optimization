
#define main sparse_original_main
#include "beam_hp_sparse.cpp"
#undef main

#define main exact_original_main
#include "hp_exact_bb.cpp"
#undef main

int main(int argc, char** argv) {

    try {

        auto started = Clock::now();

        if (argc != 6) {
            throw runtime_error(
                "Usage: hp_hybrid SEQUENCE SEED WIDTH SECONDS RESTARTS"
            );
        }

        string seq = argv[1];

        uint64_t seed = stoull(argv[2]);

        int width = stoi(argv[3]);

        double budget = stod(argv[4]);

        int restarts = stoi(argv[5]);

        if (
            seq.empty() ||
            seq.size() > 200 ||
            width < 1 ||
            width > 20000 ||
            !isfinite(budget) ||
            budget <= 0 ||
            budget > 600 ||
            restarts < 1
        ) {
            throw runtime_error("Invalid arguments");
        }

        Search beam(
            seq,
            seed,
            budget,
            .2,
            .3,
            .07
        );

        // Shared timer for the entire algorithm.
        beam.start = started;

        const int parity = beam.bound;

        int certified_ub = parity;

        uint64_t exact_nodes = 0;

        // Long sequences: original Sparse Beam.
        if (beam.n < 3 || beam.n > 30) {

            beam.run(
                width,
                restarts,
                true,
                seed
            );

        } else {

            // PHASE 1: Generate a strong incumbent.
            beam.deadline_s = budget * .15;

            beam.run(
                width,
                0,
                true,
                seed
            );

            // PHASE 2: Exact DFS + Branch-and-Bound.
            double exact_end = budget * (
                beam.n <= 25 ? .80 : .50
            );

            if (
                beam.best_contacts < certified_ub &&
                beam.elapsed() < exact_end
            ) {

                Exact ex(
                    seq,
                    exact_end - beam.elapsed()
                );

                // Reuse Sparse solution as incumbent.
                ex.best = beam.best_contacts;

                for (int i = 0; i < beam.n; ++i) {

                    ex.best_path[i] = ex.pos(
                        beam.xof(beam.best[i]),
                        beam.yof(beam.best[i])
                    );
                }

                if (
                    ex.best > ex.upper ||
                    ex.parity_upper != parity
                ) {
                    throw runtime_error(
                        "Inconsistent bounds"
                    );
                }

                certified_ub = ex.upper;

                double remaining =
                    exact_end - beam.elapsed();

                if (
                    remaining > 0 &&
                    ex.best < ex.upper
                ) {

                    ex.seconds = remaining;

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

                    exact_nodes = ex.nodes;

                    // Exhausted search or bound reached.
                    if (
                        !ex.timed_out ||
                        ex.best == ex.upper
                    ) {
                        certified_ub = ex.best;
                    }
                }

                // Preserve the better solution.
                if (ex.best > beam.best_contacts) {

                    beam.best_contacts = ex.best;

                    for (int i = 0; i < beam.n; ++i) {

                        int p = ex.best_path[i];

                        beam.best[i] = beam.pos(
                            p % ex.side - ex.off,
                            p / ex.side - ex.off
                        );
                    }
                }
            }

            // PHASE 3: Continue heuristic search
            // with the remaining shared time.
            beam.deadline_s = budget;

            if (
                beam.best_contacts < certified_ub &&
                !beam.out_of_time()
            ) {

                beam.run(
                    width,
                    restarts,
                    !beam.warm_used,
                    seed
                );
            }
        }

        if (beam.best_contacts > certified_ub) {

            throw runtime_error(
                "Certified upper bound violated"
            );
        }

        beam.output();

        cout << "CERTIFICATE "
             << (
                 beam.best_contacts == certified_ub
                 ? "OPTIMAL"
                 : "FEASIBLE"
             )
             << ' '
             << certified_ub
             << ' '
             << exact_nodes
             << '\n';

    } catch (const exception& e) {

        cerr << "ERROR "
             << e.what()
             << '\n';

        return 1;
    }

    return 0;
}
