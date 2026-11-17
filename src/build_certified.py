import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "native"

source = (ROOT / "hp_final.cpp").read_text(
    encoding="utf-8-sig"
)


def replace_once(text, old, new):

    if text.count(old) != 1:
        raise RuntimeError(
            f"Unexpected source: {old}"
        )

    return text.replace(old, new, 1)


start = source.index("int run_long(")
end = source.index("int main(", start)

long_code = source[start:end]

long_code = replace_once(
    long_code,
    "beam.run(",
    r"""
        const int parity_bound = beam.bound;

        int h = 0;
        int backbone_hh = 0;

        for (int i = 0; i < int(seq.size()); ++i) {

            h += seq[i] == 'H';

            if (
                i > 0 &&
                seq[i] == 'H' &&
                seq[i - 1] == 'H'
            ) {
                ++backbone_hh;
            }
        }

        // Exact integer computation of ceil(2*sqrt(h)).
        int root = 0;

        while (root * root < 4 * h) {
            ++root;
        }

        int geometric_bound =
            2 * h - root - backbone_hh;

        const int tight_bound = min(
            parity_bound,
            geometric_bound
        );

        // Stronger bound for pruning and early stopping.
        beam.bound = tight_bound;

        beam.run("""
)

long_code = replace_once(
    long_code,
    "beam.output();",
    r"""
        if (beam.best_contacts > tight_bound) {
            throw runtime_error(
                "Geometric upper bound violated"
            );
        }

        // Preserve original benchmark denominator.
        beam.bound = parity_bound;

        beam.output();
"""
)

long_code = replace_once(
    long_code,
    "beam.best_contacts == beam.bound",
    "beam.best_contacts == tight_bound"
)

long_code = replace_once(
    long_code,
    "<< beam.bound",
    "<< tight_bound"
)

source = (
    source[:start]
    + long_code
    + source[end:]
)

cpp = ROOT / "hp_certified.cpp"
exe = ROOT / "hp_certified.exe"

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
print("AHPFO Certified built successfully.")