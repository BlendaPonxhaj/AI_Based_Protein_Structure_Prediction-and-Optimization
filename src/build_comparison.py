import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "native"

source = (ROOT / "hp_profiled.cpp").read_text(
    encoding="utf-8-sig"
)

comparison_code = r'''
int comparison_main(int argc, char** argv) {

    try {

        if (argc != 7) {
            throw runtime_error(
                "Usage: hp_compare SEQ SEED WIDTH "
                "SECONDS RESTARTS MODE"
            );
        }

        string seq = argv[1];
        uint64_t seed = stoull(argv[2]);
        int width = stoi(argv[3]);
        double budget = stod(argv[4]);
        int restarts = stoi(argv[5]);
        string mode = argv[6];

        if (
            seq.size() < 3 ||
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

        for (char c : seq) {
            if (c != 'H' && c != 'P') {
                throw runtime_error("Only H/P allowed");
            }
        }

        // Run the complete hybrid algorithm.

        if (mode == "AHPFO" || mode == "AHPFO_MW_BOUND" || mode == "AHPFO_MW_EXPOSED" || mode == "AHPFO_MW_CORE" || ((mode == "AHPFO_MW_BEAM" || mode == "AHPFO_MW_INCREMENTAL") || mode == "AHPFO_MW_ADAPTIVE")) {

            char* args[] = {
                argv[0],
                argv[1],
                argv[2],
                argv[3],
                argv[4],
                argv[5],
                nullptr
            };

            return solver_main(6, args, mode != "AHPFO", mode == "AHPFO_MW_EXPOSED" || mode == "AHPFO_MW_CORE" || ((mode == "AHPFO_MW_BEAM" || mode == "AHPFO_MW_INCREMENTAL") || mode == "AHPFO_MW_ADAPTIVE"), mode == "AHPFO_MW_CORE" || ((mode == "AHPFO_MW_BEAM" || mode == "AHPFO_MW_INCREMENTAL") || mode == "AHPFO_MW_ADAPTIVE"), ((mode == "AHPFO_MW_BEAM" || mode == "AHPFO_MW_INCREMENTAL") || mode == "AHPFO_MW_ADAPTIVE"), mode == "AHPFO_MW_ADAPTIVE", mode == "AHPFO_MW_INCREMENTAL");
        }

        Search beam(
            seq,
            seed,
            budget,
            .2,
            .3,
            .07
        );

        beam.start = profile.start;

        int certified_ub = beam.bound;

        uint64_t exact_nodes = 0;

        if (mode == "BEAM") {

            beam.run(
                width,
                restarts,
                true,
                seed
            );

        } else if (mode == "EXACT") {

            Exact ex(seq, budget);

            ex.start = profile.start;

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

            beam.best_contacts = ex.best;

            for (int i = 0; i < beam.n; ++i) {

                int p = ex.best_path[i];

                beam.best[i] = beam.pos(
                    p % ex.side - ex.off,
                    p / ex.side - ex.off
                );
            }

            certified_ub = (
                !ex.timed_out ||
                ex.best == ex.upper
            )
                ? ex.best
                : ex.upper;

        } else if (mode == "REMC") {

            // Standalone REMC starts from a valid
            // straight chain, without Beam Search.

            Tempering mc(
                seq,
                seed ^ 0x9e3779b97f4a7c15ULL
            );

            mc.run(beam, budget);

            cout << "REMC "
                 << mc.attempts << ' '
                 << mc.valid << ' '
                 << mc.accepted << ' '
                 << mc.swaps << '\n';

        } else {

            throw runtime_error(
                "Unknown algorithm mode"
            );
        }

        if (beam.best_contacts > certified_ub) {
            throw runtime_error("Invalid upper bound");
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

        return 0;

    } catch (const exception& e) {

        cerr << "ERROR "
             << e.what()
             << '\n';

        return 1;
    }
}

'''

marker = "int main(int argc, char** argv)"

if source.count(marker) != 1:
    raise RuntimeError("Unexpected main function")

source = source.replace(
    marker,
    comparison_code + "\n" + marker,
    1
)

marker = "int rc = solver_main(argc, argv);"

if source.count(marker) != 1:
    raise RuntimeError("Unexpected dispatcher")

source = source.replace(
    marker,
    "int rc = comparison_main(argc, argv);",
    1
)

cpp = ROOT / "hp_compare.cpp"
exe = ROOT / "hp_compare.exe"

cpp.write_text(
    source,
    encoding="utf-8"
)

subprocess.run([
    "g++",
    "-O3",
    "-std=c++17",
    "-o",
    str(exe),
    str(cpp)
], check=True)

print("Compiled:", exe)
print("Comparison engine built successfully.")