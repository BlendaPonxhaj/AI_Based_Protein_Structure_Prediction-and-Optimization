import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "native"

source = (ROOT / "hp_certified.cpp").read_text(
    encoding="utf-8-sig"
)

anchor_code = r'''
struct AnchorState {

    vector<int> path;

    SparseBits occ, hyd;

    int score = 0;
    int hc = 0, hx = 0, hy = 0, hs = 0;
};

struct AnchorCandidate {

    double rank;

    int parent, p, score;
    int hc, hx, hy, hs;
};


bool anchor_grow(
    Search& s,
    int width,
    int ax,
    int ay,
    int style
) {

    int n = s.n;

    AnchorState st;

    st.path.assign(n, -1);

    // Anchor both endpoints.

    st.path[0] = s.pos(0, 0);
    st.path[n - 1] = s.pos(ax, ay);

    auto md = [&](int a, int b) {

        return abs(s.xof(a) - s.xof(b))
             + abs(s.yof(a) - s.yof(b));
    };

    for (int i : {0, n - 1}) {

        int p = st.path[i];

        st.occ.set(p);

        if (s.seq[i] == 'H') {

            st.hyd.set(p);

            ++st.hc;

            st.hx += s.xof(p);
            st.hy += s.yof(p);

            st.hs +=
                s.xof(p) * s.xof(p)
                + s.yof(p) * s.yof(p);
        }
    }

    if (
        s.seq[0] == 'H' &&
        s.seq[n - 1] == 'H' &&
        md(st.path[0], st.path[n - 1]) == 1
    ) {
        st.score = 1;
    }

    vector<AnchorState> states{move(st)};

    int lo = 0;
    int hi = n - 1;

    for (int depth = 2; depth < n; ++depth) {

        if (s.out_of_time()) {
            return false;
        }

        // Alternate construction directions.

        bool left = style == 0
            ? ((depth & 1) == 0)
            : style == 1
                ? ((depth % 4) < 2)
                : (
                    depth < n / 2
                    ? true
                    : depth % 2 == 0
                );

        int idx = left ? lo + 1 : hi - 1;

        int prev = left ? lo : hi;
        int other = left ? hi : lo;

        int remaining = abs(other - idx);

        bool h = s.seq[idx] == 'H';

        vector<AnchorCandidate> cands;

        cands.reserve(states.size() * 3);

        for (int j = 0; j < int(states.size()); ++j) {

            const auto& v = states[j];

            ++s.totals.expanded;

            for (int k = 0; k < 4; ++k) {

                ++s.totals.generated;

                int q = s.neigh(v.path[prev], k);

                if (v.occ.has(q)) {

                    ++s.totals.overlap;

                    continue;
                }

                int px = s.xof(q);
                int py = s.yof(q);

                if (
                    abs(px) > n ||
                    abs(py) > n
                ) {
                    continue;
                }

                int dist = md(
                    q,
                    v.path[other]
                );

                // Necessary conditions for chain closure.

                if (
                    dist > remaining ||
                    ((remaining - dist) & 1)
                ) {
                    continue;
                }

                int adj = 0;
                int free = 0;

                for (int d = 0; d < 4; ++d) {

                    int a = s.neigh(q, d);

                    adj += v.hyd.has(a);
                    free += !v.occ.has(a);
                }

                if (
                    remaining > 1 &&
                    free == 0
                ) {
                    continue;
                }

                ++s.totals.valid;

                // Exclude covalent backbone bonds.

                int c = v.score + (
                    h
                    ? adj
                        - int(v.hyd.has(v.path[prev]))
                        - int(
                            remaining == 1 &&
                            v.hyd.has(v.path[other])
                        )
                    : 0
                );

                int hc = v.hc + h;

                int hx = v.hx + (h ? px : 0);
                int hy = v.hy + (h ? py : 0);

                int hs = v.hs + (
                    h ? px * px + py * py : 0
                );

                double rg = hc
                    ? sqrt(
                        max(
                            0.0,
                            double(hs) / hc
                            - pow(double(hx) / hc, 2)
                            - pow(double(hy) / hc, 2)
                        )
                    )
                    : 0.0;

                double rank =
                    c
                    - .2 * rg
                    - .1 * dist
                    + .7 * s.uniform(s.rng);

                cands.push_back({
                    rank,
                    j,
                    q,
                    c,
                    hc,
                    hx,
                    hy,
                    hs
                });
            }
        }

        if (cands.empty()) {
            return false;
        }

        auto better = [](auto& a, auto& b) {
            return a.rank > b.rank;
        };

        size_t keep = min(
            size_t(width),
            cands.size()
        );

        if (keep < cands.size()) {

            nth_element(
                cands.begin(),
                cands.begin() + keep,
                cands.end(),
                better
            );
        }

        cands.resize(keep);

        vector<AnchorState> nxt;

        nxt.reserve(keep);

        for (auto& c : cands) {

            auto v = states[c.parent];

            v.path[idx] = c.p;

            v.occ.set(c.p);

            if (h) {
                v.hyd.set(c.p);
            }

            v.score = c.score;

            v.hc = c.hc;
            v.hx = c.hx;
            v.hy = c.hy;
            v.hs = c.hs;

            nxt.push_back(move(v));
        }

        states = move(nxt);

        if (left) {
            ++lo;
        } else {
            --hi;
        }
    }

    // Preserve the best complete structure.

    for (auto& v : states) {

        if (v.score > s.best_contacts) {

            s.best_contacts = v.score;
            s.best = v.path;
        }
    }

    return true;
}


void run_anchored(
    Search& s,
    int width,
    double deadline
) {

    // Use this strategy only for medium proteins
    // with hydrophobic-rich terminal segments.

    if (
        s.n < 31 ||
        s.n > 64 ||
        count(
            s.seq.begin(),
            s.seq.begin() + 12,
            'H'
        ) < 9 ||
        count(
            s.seq.end() - 12,
            s.seq.end(),
            'H'
        ) < 9 ||
        s.elapsed() >= deadline ||
        s.best_contacts >= s.bound
    ) {
        return;
    }

    double old_deadline = s.deadline_s;

    s.deadline_s = deadline;

    // Endpoint displacements must respect parity.

    vector<pair<int, int>> ends =
        s.n % 2
        ? vector<pair<int, int>>{
            {1,1},
            {2,0},
            {2,2},
            {3,1},
            {4,0}
        }
        : vector<pair<int, int>>{
            {1,0},
            {2,1},
            {3,0},
            {3,2},
            {4,1},
            {5,0}
        };

    int it = 0;

    while (
        !s.out_of_time() &&
        s.best_contacts < s.bound
    ) {

        auto [x, y] = ends[it % ends.size()];

        anchor_grow(
            s,
            width,
            x,
            y,
            (it / ends.size()) % 3
        );

        ++it;
    }

    s.deadline_s = old_deadline;
}

'''

marker = "int run_long("

if source.count(marker) != 1:
    raise RuntimeError("Unexpected source structure")

source = source.replace(
    marker,
    anchor_code + "\n\n" + marker,
    1
)

marker = "mc.run("

if source.count(marker) != 1:
    raise RuntimeError("REMC phase not found")

source = source.replace(
    marker,
    """
        run_anchored(
            beam,
            width,
            budget * 0.40
        );

        mc.run(""",
    1
)

cpp = ROOT / "hp_anchor.cpp"
exe = ROOT / "hp_anchor.exe"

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
print("AHPFO Anchored built successfully.")