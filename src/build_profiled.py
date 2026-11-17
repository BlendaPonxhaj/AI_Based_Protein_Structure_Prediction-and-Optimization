
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "native"

source = (ROOT / "hp_anchor.cpp").read_text(
    encoding="utf-8-sig"
)


def replace_once(text, old, new):

    if text.count(old) != 1:
        raise RuntimeError(
            f"Unexpected source structure: {old}"
        )

    return text.replace(old, new, 1)


def after(text, marker, addition):

    return replace_once(
        text,
        marker,
        marker + "\n" + addition
    )


def edit_section(text, start, end, transform):

    a = text.index(start)
    b = text.index(end, a + len(start))

    return (
        text[:a]
        + transform(text[a:b])
        + text[b:]
    )


# Shared instrumentation.

profile_code = r'''
struct ProfileCounters {

    uint64_t expanded = 0;
    uint64_t generated = 0;
    uint64_t valid = 0;
    uint64_t overlap = 0;

    uint64_t symmetry = 0;
    uint64_t trapped = 0;
    uint64_t bounded = 0;
    uint64_t beam = 0;

    uint64_t closure = 0;
    uint64_t domain = 0;

    uint64_t nodes = 0;
    uint64_t complete = 0;
};


struct ProfilePoint {

    double seconds;
    int contacts;
    const char* phase;
};


struct Profile {

    Clock::time_point start;

    ProfileCounters exact;
    ProfileCounters anchor;

    uint64_t sparse_complete = 0;

    uint64_t remc_unavailable = 0;
    uint64_t remc_invalid = 0;

    int best = 0;

    vector<ProfilePoint> history;

    double elapsed() const {

        return chrono::duration<double>(
            Clock::now() - start
        ).count();
    }

    void record(int contacts, const char* phase) {

        if (contacts > best) {

            best = contacts;

            history.push_back({
                elapsed(),
                contacts,
                phase
            });
        }
    }
};


static Profile profile;

'''

source = replace_once(
    source,
    "struct Search {",
    profile_code + "\nstruct Search {"
)


# Sparse Beam convergence.

source = after(
    source,
    "best_contacts=s.contacts;",
    '            profile.record(best_contacts, "SPARSE");'
)

source = replace_once(
    source,
    "if(bounded)\n            ++complete;",
    """
        profile.sparse_complete += states.size();

        if(bounded)
            ++complete;"""
)


# Exact DFS instrumentation.

def instrument_exact(text):

    text = after(
        text,
        "++nodes;",
        "        ++profile.exact.nodes;"
    )

    text = after(
        text,
        "++pruned;",
        "            ++profile.exact.bounded;"
    )

    text = after(
        text,
        "if (i == n) {",
        "            ++profile.exact.complete;"
    )

    text = after(
        text,
        "best = contacts;",
        '                profile.record(best, "EXACT");'
    )

    text = after(
        text,
        "int q = last + d;",
        "            ++profile.exact.generated;"
    )

    text = after(
        text,
        "if (grid[q]) {",
        "                ++profile.exact.overlap;"
    )

    text = replace_once(
        text,
        "int y = q / side - off;",
        """
            ++profile.exact.valid;

            int y = q / side - off;"""
    )

    text = after(
        text,
        "if (!turned && y < 0) {",
        "                ++profile.exact.symmetry;"
    )

    text = after(
        text,
        "if (i < n - 1 && free == 0) {",
        "                ++profile.exact.trapped;"
    )

    return text


source = edit_section(
    source,
    "struct Exact {",
    "int run_short(",
    instrument_exact
)


# Replica Exchange instrumentation.

def instrument_remc(text):

    text = after(
        text,
        "if (!ok) {",
        "                        ++profile.remc_unavailable;"
    )

    text = after(
        text,
        "if (c < 0) {",
        "                        ++profile.remc_invalid;"
    )

    text = after(
        text,
        "beam.best_contacts = c;",
        '                        profile.record(c, "REMC");'
    )

    return text


source = edit_section(
    source,
    "struct Tempering {",
    "struct AnchorState {",
    instrument_remc
)


# Anchored Beam instrumentation.

def instrument_anchor(text):

    # Keep Anchored statistics separate from Sparse.
    text = text.replace(
        "s.totals.",
        "profile.anchor."
    )

    text = replace_once(
        text,
        "++profile.anchor.valid;",
        ""
    )

    text = replace_once(
        text,
        "int px = s.xof(q);",
        """
                ++profile.anchor.valid;

                int px = s.xof(q);"""
    )

    text = replace_once(
        text,
        """abs(py) > n
                ) {
                    continue;""",
        """abs(py) > n
                ) {
                    ++profile.anchor.domain;
                    continue;"""
    )

    text = replace_once(
        text,
        """((remaining - dist) & 1)
                ) {
                    continue;""",
        """((remaining - dist) & 1)
                ) {
                    ++profile.anchor.closure;
                    continue;"""
    )

    text = replace_once(
        text,
        """free == 0
                ) {
                    continue;""",
        """free == 0
                ) {
                    ++profile.anchor.trapped;
                    continue;"""
    )

    text = replace_once(
        text,
        "cands.resize(keep);",
        """
        profile.anchor.beam += cands.size() - keep;

        cands.resize(keep);"""
    )

    text = replace_once(
        text,
        "for (auto& v : states) {",
        """
    profile.anchor.complete += states.size();

    for (auto& v : states) {"""
    )

    text = after(
        text,
        "s.best_contacts = v.score;",
        '            profile.record(v.score, "ANCHORED");'
    )

    return text


source = edit_section(
    source,
    "struct AnchorState {",
    "int run_long(",
    instrument_anchor
)


# Preserve the original dispatcher.

source = replace_once(
    source,
    "int main(int argc, char** argv)",
    "int solver_main(int argc, char** argv)"
)


# Print the new statistics after normal solver output.

source += r'''

int main(int argc, char** argv) {

    profile.start = Clock::now();

    profile.history.reserve(401);

    profile.history.push_back({
        0.0, 0, "START"
    });

    int rc = solver_main(argc, argv);

    if (rc != 0) {
        return rc;
    }

    auto& a = profile.anchor;
    auto& e = profile.exact;

    cout << "PROFILE ANCHOR "
         << a.expanded << ' '
         << a.generated << ' '
         << a.valid << ' '
         << a.overlap << ' '
         << a.symmetry << ' '
         << a.trapped << ' '
         << a.bounded << ' '
         << a.beam << ' '
         << a.closure << ' '
         << a.domain << ' '
         << a.complete << '\n';

    cout << "PROFILE EXACT "
         << e.nodes << ' '
         << e.generated << ' '
         << e.valid << ' '
         << e.overlap << ' '
         << e.symmetry << ' '
         << e.trapped << ' '
         << e.bounded << ' '
         << e.complete << '\n';

    cout << "PROFILE SPARSE_COMPLETE "
         << profile.sparse_complete
         << '\n';

    cout << "PROFILE REMC_REJECTS "
         << profile.remc_unavailable << ' '
         << profile.remc_invalid << '\n';

    profile.history.push_back({
        profile.elapsed(),
        profile.best,
        "END"
    });

    cout << setprecision(10);

    for (const auto& point : profile.history) {

        cout << "TRACE "
             << point.seconds << ' '
             << point.contacts << ' '
             << point.phase << '\n';
    }

    return 0;
}
'''

cpp = ROOT / "hp_profiled.cpp"
exe = ROOT / "hp_profiled.exe"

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
print("AHPFO Profiled built successfully.")
