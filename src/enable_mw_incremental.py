
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
BASE = 'AHPFO_MW_BEAM'
NEW = 'AHPFO_MW_INCREMENTAL'


def once(s, old, new):
    if s.count(old) != 1:
        raise RuntimeError(f'Expected one match: {old!r}')
    return s.replace(old, new, 1)


def regex_once(s, pattern, replacement):
    s, count = re.subn(pattern, replacement, s)
    if count != 1:
        raise RuntimeError(
            f'Expected one match, got {count}: {pattern}'
        )
    return s


DELTA = r'''    // Occupancy of the currently active replica.
    void rebuild_occupancy(const vector<int>& p) {
        if (++stamp == 2147483647) {
            fill(seen.begin(), seen.end(), 0);
            stamp = 1;
        }

        for (int i = 0; i < n; ++i) {
            seen[p[i]] = stamp;
            index[p[i]] = i;
        }
    }

    bool inside_grid(int q) const {
        return q >= side
            && q < side * (side - 1)
            && q % side != 0
            && q % side != side - 1;
    }

    // Count every affected contact exactly once.
    int affected_contacts(
        const vector<int>& p,
        const vector<int>& old,
        const vector<int>& candidate,
        const vector<int>& moved
    ) const {

        int count = 0;

        for (int i : moved) {

            if (seq[i] != 'H')
                continue;

            for (int d = 0; d < 4; ++d) {

                int q = p[i] + direction(d);

                if (seen[q] != stamp)
                    continue;

                int j = index[q];

                if (seq[j] != 'H' || abs(i - j) <= 1)
                    continue;

                if (j < i && old[j] != candidate[j])
                    continue;

                ++count;
            }
        }

        return count;
    }

    // Restore occupancy after rejected proposals.
    void rollback_delta(
        const vector<int>& old,
        const vector<int>& candidate,
        const vector<int>& moved
    ) {

        for (int i : moved) {

            int q = candidate[i];

            if (seen[q] == stamp && index[q] == i)
                seen[q] = 0;
        }

        for (int i : moved) {

            seen[old[i]] = stamp;

            index[old[i]] = i;
        }
    }

    // Incremental contact evaluation.
    int evaluate_delta(
        const vector<int>& old,
        const vector<int>& candidate,
        int old_score,
        const vector<int>& moved
    ) {

        for (int i : moved) {

            int q = candidate[i];

            if (!inside_grid(q))
                return -1;

            if (
                i > 0 &&
                !adjacent(q, candidate[i - 1])
            )
                return -1;

            if (
                i + 1 < n &&
                !adjacent(q, candidate[i + 1])
            )
                return -1;
        }

        int lost = affected_contacts(
            old,
            old,
            candidate,
            moved
        );

        for (int i : moved)
            seen[old[i]] = 0;

        for (int i : moved) {

            int q = candidate[i];

            if (seen[q] == stamp) {

                rollback_delta(
                    old,
                    candidate,
                    moved
                );

                return -1;
            }

            seen[q] = stamp;

            index[q] = i;
        }

        return old_score - lost
            + affected_contacts(
                candidate,
                old,
                candidate,
                moved
            );
    }

'''


def main():

    native = ROOT / 'src/native/hp_profiled.cpp'
    build = ROOT / 'src/build_comparison.py'
    api = ROOT / 'src/algorithms/ahpfo.py'
    app = ROOT / 'app.py'

    files = {
        p: p.read_text(encoding='utf-8-sig')
        for p in (native, build, api, app)
    }

    if NEW in files[api]:

        print(
            'Incremental mode already registered. '
            'No changes made.'
        )

        return

    if (
        'AHPFO_MW_ADAPTIVE' not in files[api]
        or BASE not in files[build]
    ):

        raise RuntimeError(
            'Expected MW Beam and MW Adaptive '
            'to be integrated.'
        )

    # ==========================================
    # 1. Native REMC implementation
    # ==========================================

    s = files[native]

    a = s.index('struct Tempering {')

    z = s.index('struct AnchorState {', a)

    t = s[a:z]

    t = once(
        t,
        '    int stamp = 0;',
        '    int stamp = 0;\n'
        '    bool use_delta = false;'
    )

    t = once(
        t,
        '    bool inside(int i) const {',
        DELTA + '    bool inside(int i) const {'
    )

    t = once(
        t,
        '        return find(\n'
        '            p.begin(),',
        '''        if (use_delta) {
            return inside_grid(q)
                && seen[q] != stamp;
        }

        return find(
            p.begin(),'''
    )

    t = once(
        t,
        '        vector<int> q(n);',
        '        vector<int> q(n);\n'
        '        vector<int> moved;\n'
        '        moved.reserve(n);'
    )

    t = once(
        t,
        '            for (int k = 0; k < R; ++k) {',
        '''            for (int k = 0; k < R; ++k) {

                if (use_delta)
                    rebuild_occupancy(r[k].p);'''
    )

    t = once(
        t,
        '                    int c = evaluate(q);',
        '''                    bool incremental = false;

                    int c;

                    if (use_delta) {

                        moved.clear();

                        for (int i = 0; i < n; ++i) {

                            if (q[i] != r[k].p[i])
                                moved.push_back(i);
                        }

                        incremental =
                            q[0] == r[k].p[0]
                            && moved.size() <= size_t(n / 2);
                    }

                    if (incremental) {

                        c = evaluate_delta(
                            r[k].p,
                            q,
                            r[k].contacts,
                            moved
                        );

                    } else {

                        c = evaluate(q);
                    }'''
    )

    t = once(
        t,
        '                    if (c < 0) {',
        '''                    if (c < 0) {

                        if (use_delta && !incremental)
                            rebuild_occupancy(r[k].p);'''
    )

    t = once(
        t,
        '                        ++accepted;\n'
        '                    }',
        '''                        ++accepted;

                    } else if (use_delta) {

                        if (incremental)
                            rollback_delta(
                                r[k].p,
                                q,
                                moved
                            );
                        else
                            rebuild_occupancy(r[k].p);
                    }'''
    )

    s = s[:a] + t + s[z:]

    # ==========================================
    # 2. Integrate incremental evaluation
    # ==========================================

    for name in ('run_long', 'solver_main'):

        s = regex_once(
            s,
            rf'(int\s+{name}\s*\([^)]*'
            rf'\bbool\s+use_adaptive\s*=\s*false)'
            rf'\s*\)',
            r'\1, bool use_incremental = false)'
        )

    a = s.index('int run_long(')

    z = s.index('int solver_main(', a)

    t = s[a:z]

    t = regex_once(
        t,
        r'(Tempering\s+mc\s*\([^;]*?\);)',
        r'\1\n        mc.use_delta = use_incremental;'
    )

    s = s[:a] + t + s[z:]

    s = regex_once(
        s,
        r'(return\s+run_long\('
        r'\s*7\s*,'
        r'\s*args\s*,'
        r'\s*use_minwalk\s*,'
        r'\s*use_beam_core\s*,'
        r'\s*use_adaptive)'
        r'\s*\);',
        r'\1, use_incremental);'
    )

    files[native] = s

    # ==========================================
    # 3. Native comparison dispatcher
    # ==========================================

    s = files[build]

    # Inherit Beam flags without enabling
    # the experimental Adaptive strategy.

    s = s.replace(
        f'mode == "{BASE}"',
        f'(mode == "{BASE}" || mode == "{NEW}")'
    )

    s = regex_once(
        s,
        r'(return\s+solver_main\('
        r'\s*6\s*,'
        r'\s*args\s*,'
        r'[^;]*?)\s*\);',
        rf'\1, mode == "{NEW}");'
    )

    files[build] = s

    # ==========================================
    # 4. Python algorithm interface
    # ==========================================

    files[api] = regex_once(
        files[api],
        r'(\bMETHODS\s*=\s*\([^)]*'
        r'"AHPFO_MW_ADAPTIVE")'
        r'\s*,?\s*\)',
        rf'\1, "{NEW}")'
    )

    # ==========================================
    # 5. Streamlit interface
    # ==========================================

    files[app] = once(
        files[app],
        '"AHPFO_MW_ADAPTIVE": '
        '"AHPFO + MINWALK Adaptive",',

        '"AHPFO_MW_ADAPTIVE": '
        '"AHPFO + MINWALK Adaptive",\n'

        '    "AHPFO_MW_INCREMENTAL": '
        '"AHPFO + MINWALK Incremental",'
    )

    # ==========================================
    # 6. Save validated changes
    # ==========================================

    for p, content in files.items():

        p.write_text(
            content,
            encoding='utf-8'
        )

        print(
            'Updated:',
            p.relative_to(ROOT)
        )


if __name__ == '__main__':
    main()
