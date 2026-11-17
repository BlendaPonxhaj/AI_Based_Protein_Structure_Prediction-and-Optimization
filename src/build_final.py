
import re
import subprocess

from pathlib import Path

ROOT = Path(__file__).resolve().parent / "native"

MAIN = re.compile(
    r"^int\s+main\s*\(",
    re.MULTILINE
)


def read(name):
    return (ROOT / name).read_text(
        encoding="utf-8-sig"
    )


def without_main(source):

    matches = list(MAIN.finditer(source))

    if len(matches) != 1:
        raise RuntimeError("Invalid main function")

    return source[:matches[0].start()]


def rename_main(source, name):

    result, count = MAIN.subn(
        f"int {name}(",
        source
    )

    if count != 1:
        raise RuntimeError("Could not rename main")

    return result


def remove_preamble(source, count):

    parts = source.split("#undef main", count)

    if len(parts) != count + 1:
        raise RuntimeError("Invalid source preamble")

    return parts[-1]


sparse = without_main(
    read("beam_hp_sparse.cpp")
)

exact = without_main(
    read("hp_exact_bb.cpp")
)

hybrid = rename_main(
    remove_preamble(
        read("hp_hybrid.cpp"), 2
    ),
    "run_short"
)

remc = rename_main(
    remove_preamble(
        read("hp_remc.cpp"), 1
    ),
    "run_long"
)

# Standardize the certificate output.
marker = "beam.output();"

if remc.count(marker) != 1:
    raise RuntimeError("Unexpected REMC output")

remc = remc.replace(
    marker,
    marker + r'''

        cout << "CERTIFICATE "
             << (
                 beam.best_contacts == beam.bound
                 ? "OPTIMAL"
                 : "FEASIBLE"
             )
             << ' '
             << beam.bound
             << " 0\n";
'''
)

dispatcher = r'''
int main(int argc, char** argv) {

    if (argc != 6) {

        cerr << "Usage: hp_final SEQUENCE SEED "
             << "WIDTH SECONDS RESTARTS\n";

        return 2;
    }

    string seq = argv[1];

    int n = int(seq.size());

    // Short proteins:
    // Sparse Beam + Exact DFS + B&B.

    if (n <= 30) {
        return run_short(argc, argv);
    }

    // Medium proteins: 20% Beam, 80% REMC.
    // Long proteins:   80% Beam, 20% REMC.

    char share[] = "0.2";

    if (n > 64) {
        share[2] = '8';
    }

    char* args[] = {
        argv[0],
        argv[1],
        argv[2],
        argv[3],
        argv[4],
        argv[5],
        share,
        nullptr
    };

    return run_long(7, args);
}
'''

source = "\n\n".join([
    "// AHPFO: Adaptive Hybrid Protein Folding Optimization",
    sparse,
    exact,
    hybrid,
    remc,
    dispatcher
])

cpp = ROOT / "hp_final.cpp"
exe = ROOT / "hp_final.exe"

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

print("Generated:", cpp)
print("Compiled:", exe)
print("AHPFO built successfully.")
