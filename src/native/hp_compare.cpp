// AHPFO: Adaptive Hybrid Protein Folding Optimization


#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace std;
using Clock = chrono::steady_clock;

// MINWALK-inspired area bound for H and HPH singlets.
static int minwalk_area_bound(const string& seq) {
    int h = 0, hh = 0, ps = 0;

    for (int i = 0; i < int(seq.size()); ++i) {
        h += seq[i] == 'H';

        if (i > 0 && seq[i-1] == 'H' && seq[i] == 'H')
            ++hh;

        if (i > 0 && i+1 < int(seq.size()) &&
            seq[i-1] == 'H' &&
            seq[i] == 'P' &&
            seq[i+1] == 'H')
            ++ps;
    }

    int root = 0;

    while (root * root < 4 * (h + ps))
        ++root;

    return max(0, 2*h - hh - root);
}

struct Counts {
    uint64_t expanded=0, generated=0, valid=0, overlap=0;
    uint64_t symmetry=0, trapped=0, bounded=0, beam=0;

    void add(const Counts& c) {
        expanded+=c.expanded;
        generated+=c.generated;
        valid+=c.valid;
        overlap+=c.overlap;
        symmetry+=c.symmetry;
        trapped+=c.trapped;
        bounded+=c.bounded;
        beam+=c.beam;
    }
};


// Store only the occupied 64-cell blocks.
struct SparseBits {
    vector<pair<int, uint64_t>> parts;

    bool has(int p) const {
        int word = p >> 6;

        auto it = lower_bound(
            parts.begin(), parts.end(), word,
            [](const pair<int, uint64_t>& a, int b) {
                return a.first < b;
            }
        );

        return it != parts.end()
            && it->first == word
            && ((it->second >> (p & 63)) & 1ULL);
    }

    void set(int p) {
        int word = p >> 6;
        uint64_t bit = 1ULL << (p & 63);

        auto it = lower_bound(
            parts.begin(), parts.end(), word,
            [](const pair<int, uint64_t>& a, int b) {
                return a.first < b;
            }
        );

        if (it != parts.end() && it->first == word)
            it->second |= bit;
        else
            parts.insert(it, {word, bit});
    }
};

// Projection-based geometric bound.
struct BeamCoreProjection {

    SparseBits rows, cols;

    int r = 0;
    int c = 0;

    void add(int x, int y) {

        if (!rows.has(y)) {
            rows.set(y);
            ++r;
        }

        if (!cols.has(x)) {
            cols.set(x);
            ++c;
        }
    }
};

struct State {
    vector<int> coords;
    SparseBits occupied, hydrophobic;

    BeamCoreProjection core;
    int contacts=0, open_even=0, open_odd=0;
    int hc=0, hx=0, hy=0, hs=0;
    bool turned=false;
};

struct Candidate {
    double score;
    int parent, pos, contacts, oe, oo, hc, hx, hy, hs;
    bool turned;
    size_t order;
};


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


struct Search {
    string seq;
    int n, side, offset, words, bound;
    double deadline_s, compact=.2, jitter=.3, bound_weight=.07;
    Clock::time_point start;
    Counts totals;

    mt19937_64 rng;
    uniform_real_distribution<double> uniform{0.0,1.0};

    vector<pair<int,int>> suffix;
    vector<int> best;

    int best_contacts=0, restarts=0, complete=0;
    bool warm_used=false;

    bool use_beam_core=false;

    vector<unsigned char> core_selected;
    vector<int> core_semi;

    int core_area=0;
    int core_base=0;

    void enable_beam_core() {

        use_beam_core=true;

        core_selected.assign(n, 0);

        int h=0;
        int hh=0;

        for (int i=0; i<n; ++i) {

            bool singlet =
                i>0 &&
                i+1<n &&
                seq[i]=='P' &&
                seq[i-1]=='H' &&
                seq[i+1]=='H';

            core_selected[i] =
                seq[i]=='H' || singlet;

            core_area += core_selected[i];

            h += seq[i]=='H';

            hh +=
                i>0 &&
                seq[i]=='H' &&
                seq[i-1]=='H';
        }

        core_base=2*h-hh;

        int d=core_area+1;

        core_semi.assign(
            d*d,
            2*core_area+1
        );

        // Dynamic programming table.

        for (int r=core_area; r>=0; --r) {

            for (int c=core_area; c>=0; --c) {

                int& v=core_semi[r*d+c];

                if (r*c>=core_area)
                    v=r+c;

                if (r<core_area)
                    v=min(
                        v,
                        core_semi[(r+1)*d+c]
                    );

                if (c<core_area)
                    v=min(
                        v,
                        core_semi[r*d+c+1]
                    );
            }
        }
    }

    int beam_core_upper(
        const State& s,
        int i,
        int q
    ) const {

        int r=s.core.r;
        int c=s.core.c;

        if (core_selected[i]) {

            r += !s.core.rows.has(q/side);

            c += !s.core.cols.has(q%side);
        }

        return core_base
            - core_semi[r*(core_area+1)+c];
    }

    Search(
        string s,
        uint64_t seed,
        double sec,
        double cw,
        double jw,
        double bw
    ) : seq(move(s)),
        n(int(seq.size())),
        side(2*n+3),
        offset(n+1),
        words((side*side+63)/64),
        bound(0),
        deadline_s(sec),
        compact(cw),
        jitter(jw),
        bound_weight(bw),
        start(Clock::now()),
        rng(seed)
    {
        if(n<1 || n>200)
            throw runtime_error("length must be 1..200");

        for(char c:seq)
            if(c!='H' && c!='P')
                throw runtime_error("only H/P allowed");

        int cap[2]={0,0};
        suffix.assign(n+1,{0,0});

        for(int i=n-1;i>=0;--i) {
            suffix[i]=suffix[i+1];

            if(seq[i]=='H') {
                int k=(i==0 || i==n-1)?3:2;
                cap[i&1]+=k;

                if(i&1)
                    suffix[i].second+=k;
                else
                    suffix[i].first+=k;
            }
        }

        bound=n<3?0:min(cap[0],cap[1]);

        best.resize(n);

        for(int i=0;i<n;++i)
            best[i]=pos(i,0);
    }

    double elapsed() const {
        return chrono::duration<double>(
            Clock::now()-start
        ).count();
    }

    bool out_of_time() const {
        return elapsed()>=deadline_s;
    }

    int pos(int x,int y) const {
        return (y+offset)*side+(x+offset);
    }

    int xof(int p) const {
        return p%side-offset;
    }

    int yof(int p) const {
        return p/side-offset;
    }

    static bool has(const SparseBits& b, int p) { return b.has(p); }
    static void set(SparseBits& b, int p) { b.set(p); }
    int neigh(int p,int k) const {
        if(k==0) return p+1;
        if(k==1) return p-1;
        if(k==2) return p+side;
        return p-side;
    }

    State initial() const {
        State s;

        

        s.coords.push_back(pos(0,0));

        if(n>1)
            s.coords.push_back(pos(1,0));

        for(int i=0;i<int(s.coords.size());++i) {
            int p=s.coords[i];
            set(s.occupied,p);

            if (use_beam_core && core_selected[i])
                s.core.add(p%side,p/side);

            if(seq[i]=='H') {
                set(s.hydrophobic,p);
                ++s.hc;
                s.hx+=xof(p);
                s.hy+=yof(p);
                s.hs+=xof(p)*xof(p)+yof(p)*yof(p);
            }
        }

        for(int p:s.coords) {
            if(!has(s.hydrophobic,p))
                continue;

            int free=0;

            for(int k=0;k<4;++k)
                free+=!has(s.occupied,neigh(p,k));

            if((xof(p)+yof(p))&1)
                s.open_odd+=free;
            else
                s.open_even+=free;
        }

        return s;
    }

    void consider(const State& s) {
        if(s.contacts>best_contacts) {
            best_contacts=s.contacts;
            profile.record(best_contacts, "SPARSE");
            best=s.coords;
        }
    }

    bool grow(
        bool bounded,
        int width,
        Counts& counts
    ) {
        vector<State> states{initial()};
        int first=int(states[0].coords.size());

        for(int i=first;i<n;++i) {
            if(out_of_time())
                return false;

            bool is_h=(seq[i]=='H');
            vector<Candidate> candidates;
            candidates.reserve(states.size()*3);

            for(int j=0;j<int(states.size());++j) {
                const State& s=states[j];
                ++counts.expanded;

                int prev=s.coords.back();

                for(int k=0;k<4;++k) {
                    ++counts.generated;
                    int q=neigh(prev,k);

                    if(has(s.occupied,q)) {
                        ++counts.overlap;
                        continue;
                    }

                    ++counts.valid;

                    int px=xof(q);
                    int py=yof(q);

                    if(bounded && !s.turned && py<0) {
                        ++counts.symmetry;
                        continue;
                    }

                    int free=0;
                    int adj=0;

                    for(int t=0;t<4;++t) {
                        int a=neigh(q,t);
                        free+=!has(s.occupied,a);
                        adj+=has(s.hydrophobic,a);
                    }

                    if(bounded && i<n-1 && free==0) {
                        ++counts.trapped;
                        continue;
                    }

                    int oe=s.open_even;
                    int oo=s.open_odd;

                    if(bounded) {
                        if((px+py)&1)
                            oe-=adj;
                        else
                            oo-=adj;

                        if(is_h) {
                            if(i&1)
                                oo+=free;
                            else
                                oe+=free;
                        }
                    }

                    int contacts=s.contacts+(
                        is_h
                        ? adj-int(has(s.hydrophobic,prev))
                        : 0
                    );

                    int upper=bound;

                    if(bounded) {
                        auto [a,b]=suffix[i+1];

                        upper=min(
                            bound,
                            contacts+min({
                                oe+a,
                                oo+b,
                                a+b
                            })
                        );

                        if (use_beam_core)
                            upper=min(
                                upper,
                                beam_core_upper(s,i,q)
                            );

                        if(upper<=best_contacts) {
                            ++counts.bounded;
                            continue;
                        }
                    }

                    int hc=s.hc+int(is_h);
                    int hx=s.hx+(is_h?px:0);
                    int hy=s.hy+(is_h?py:0);
                    int hs=s.hs+(is_h?(px*px+py*py):0);

                    double rg=0.0;

                    if(hc) {
                        double a=double(hx)/hc;
                        double b=double(hy)/hc;

                        rg=sqrt(
                            max(
                                0.0,
                                double(hs)/hc-a*a-b*b
                            )
                        );
                    }

                    double score=
                        contacts
                        -compact*rg
                        +(bounded
                            ? bound_weight*(upper-contacts)
                            : 0.0)
                        +jitter*uniform(rng);

                    candidates.push_back({
                        score,
                        j,
                        q,
                        contacts,
                        oe,
                        oo,
                        hc,
                        hx,
                        hy,
                        hs,
                        s.turned||py!=0, candidates.size()});
                }
            }

            if(candidates.empty())
                return false;

            size_t keep=min(
                size_t(width),
                candidates.size()
            );

            
            auto better = [](
                const Candidate& a,
                const Candidate& b
            ) {
                if (a.score != b.score)
                    return a.score > b.score;

                return a.order < b.order;
            };

            if (keep < candidates.size()) {
                nth_element(
                    candidates.begin(),
                    candidates.begin() + keep,
                    candidates.end(),
                    better
                );
            }

            sort(
                candidates.begin(),
                candidates.begin() + keep,
                better
            );

            counts.beam+=candidates.size()-keep;

            vector<State> next;
            next.reserve(keep);

            for(size_t k=0;k<keep;++k) {
                const Candidate& c=candidates[k];

                State child=states[c.parent];

                child.coords.push_back(c.pos);
                set(child.occupied,c.pos);

                if (
                    use_beam_core &&
                    bounded &&
                    core_selected[i]
                ) {
                    child.core.add(
                        c.pos%side,
                        c.pos/side
                    );
                }

                if(is_h)
                    set(child.hydrophobic,c.pos);

                child.contacts=c.contacts;
                child.open_even=c.oe;
                child.open_odd=c.oo;
                child.hc=c.hc;
                child.hx=c.hx;
                child.hy=c.hy;
                child.hs=c.hs;
                child.turned=c.turned;

                next.push_back(move(child));
            }

            states=move(next);
        }

        
        profile.sparse_complete += states.size();

        if(bounded)
            ++complete;
        else
            complete+=int(states.size());

        int id=0;

        for(int j=1;j<int(states.size());++j) {
            if(states[j].contacts>states[id].contacts)
                id=j;
        }

        consider(states[id]);
        return true;
    }

    void run(
        int width,
        int max_restarts,
        bool warm,
        uint64_t seed
    ) {
        if(warm && !out_of_time()) {
            auto saved_rng=rng;
            rng.seed(seed*100003ULL);

            Counts c;
            bool ok=grow(false,width,c);

            totals.add(c);
            rng=saved_rng;

            if(ok) {
                warm_used=true;
                ++restarts;
            }
        }

        for(
            int i=0;
            i<max_restarts
                && best_contacts<bound
                && !out_of_time();
            ++i
        ) {
            Counts c;
            bool ok=grow(true,width,c);
            totals.add(c);

            if(ok)
                ++restarts;
        }
    }

    void output() const {
        cout<<setprecision(9)
            <<"RESULT "
            <<-best_contacts<<' '
            <<bound<<' '
            <<elapsed()<<' '
            <<restarts<<' '
            <<complete<<' '
            <<int(warm_used)<<' '
            <<totals.expanded<<' '
            <<totals.generated<<' '
            <<totals.valid<<' '
            <<totals.overlap<<' '
            <<totals.symmetry<<' '
            <<totals.trapped<<' '
            <<totals.bounded<<' '
            <<totals.beam<<'\n';

        cout<<"COORDS";

        for(int p:best)
            cout<<' '<<xof(p)<<','<<yof(p);

        cout<<'\n';
    }
};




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

// MINWALK-inspired geometric bound.
struct CoreBound {

    vector<unsigned char> selected;

    vector<uint64_t> row_a, row_p;
    vector<uint64_t> col_a, col_p;

    vector<int> semi;

    int side = 0;
    int area = 0;
    int base = 0;

    int rows = 0;
    int cols = 0;
    int splits = 0;

    // Count mandatory runs separated by fixed
    // excluded polar residues.

    static int runs(uint64_t a, uint64_t p) {

        int count = 0;

        while (a) {

            ++count;

            uint64_t first =
                a & (uint64_t(0) - a);

            uint64_t after =
                p & ~(first - 1);

            if (!after)
                break;

            uint64_t barrier =
                after & (uint64_t(0) - after);

            a &= ~(barrier - 1);
        }

        return count;
    }

    // Initialize the geometric representation.

    void init(const string& seq, int grid_side) {

        side = grid_side;

        if (side > 64)
            throw runtime_error(
                "Core grid too wide"
            );

        int n = int(seq.size());

        int h = 0;
        int hh = 0;

        selected.assign(n, 0);

        area = rows = cols = splits = 0;

        for (int i = 0; i < n; ++i) {

            bool singlet =
                i > 0 &&
                i + 1 < n &&
                seq[i] == 'P' &&
                seq[i-1] == 'H' &&
                seq[i+1] == 'H';

            selected[i] =
                seq[i] == 'H' || singlet;

            area += selected[i];

            h += seq[i] == 'H';

            hh +=
                i > 0 &&
                seq[i-1] == 'H' &&
                seq[i] == 'H';
        }

        base = 2*h - hh;

        row_a.assign(side, 0);
        row_p.assign(side, 0);

        col_a.assign(side, 0);
        col_p.assign(side, 0);

        // Precompute the minimum possible
        // row + column count satisfying r*c >= area.

        int d = area + 1;

        semi.assign(d*d, 2*area + 1);

        for (int r = area; r >= 0; --r) {

            for (int c = area; c >= 0; --c) {

                int& v = semi[r*d+c];

                if (r*c >= area)
                    v = r+c;

                if (r < area)
                    v = min(
                        v,
                        semi[(r+1)*d+c]
                    );

                if (c < area)
                    v = min(
                        v,
                        semi[r*d+c+1]
                    );
            }
        }
    }

    // Incrementally update one row or column.

    void toggle_line(
        uint64_t& a,
        uint64_t& p,
        uint64_t bit,
        bool member,
        int& lines
    ) {

        int before = a != 0;

        int old = runs(a, p) - before;

        if (member)
            a ^= bit;
        else
            p ^= bit;

        int after = a != 0;

        lines += after - before;

        splits +=
            runs(a, p) - after - old;
    }

    // Apply placement or undo placement.
    // XOR allows reversible DFS updates.

    void toggle(int i, int q) {

        int x = q % side;
        int y = q / side;

        toggle_line(
            row_a[y],
            row_p[y],
            uint64_t(1) << x,
            selected[i],
            rows
        );

        toggle_line(
            col_a[x],
            col_p[x],
            uint64_t(1) << y,
            selected[i],
            cols
        );
    }

    // Constant-time lookup of the geometric bound.

    int upper() const {

        return base
            - semi[rows*(area+1)+cols]
            - splits;
    }
};

struct Exact {

    string seq;

    int n, side, off;
    int upper, parity_upper;
    int best = 0;

    vector<unsigned char> grid;

    bool use_exposed = false;
    bool use_core = false;
    CoreBound core;

    vector<unsigned char> exposure;

    int sites[2][5] = {};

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

    int site_parity(int q) const {
        return (q % side + q / side) & 1;
    }

    void add_exposure(int q, int delta) {

        int old = exposure[q];

        if (old)
            --sites[site_parity(q)][old];

        exposure[q] = old + delta;

        if (exposure[q])
            ++sites[site_parity(q)][exposure[q]];
    }

    void init_exposed() {

        exposure.assign(grid.size(), 0);

        for (int j = 0; j < 2; ++j) {

            int q = path[j];

            if (grid[q] != 2)
                continue;

            for (int d : {1, -1, side, -side}) {

                if (!grid[q + d])
                    add_exposure(q + d, 1);
            }
        }
    }

    void place_exposed(int q, bool h) {

        if (exposure[q])
            --sites[site_parity(q)][exposure[q]];

        grid[q] = h ? 2 : 1;

        if (h) {

            for (int d : {1, -1, side, -side}) {

                if (!grid[q + d])
                    add_exposure(q + d, 1);
            }
        }
    }

    void unplace_exposed(int q, bool h) {

        if (h) {

            for (int d : {1, -1, side, -side}) {

                if (!grid[q + d])
                    add_exposure(q + d, -1);
            }
        }

        grid[q] = 0;

        if (exposure[q])
            ++sites[site_parity(q)][exposure[q]];
    }

    int exposed_capacity(int i, int p) const {

        int cap = p
            ? odd_suffix[i]
            : even_suffix[i];

        int left = cap / 2;

        bool terminal = cap % 2;

        int value = 0;

        for (int w = 4; w >= 1 && left > 0; --w) {

            int take = min(left, sites[p][w]);

            value += take * min(w, 2);

            if (terminal && take && w >= 3) {

                ++value;
                terminal = false;
            }

            left -= take;
        }

        return value;
    }

    void dfs(
        int i,
        int contacts,
        int oe,
        int oo,
        bool turned
    ) {

        if (use_exposed && i == 2)
            init_exposed();

        if (use_core && i == 2) {

            core.init(seq, side);

            core.toggle(0, path[0]);

            core.toggle(1, path[1]);
        }

        ++nodes;
        ++profile.exact.nodes;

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
            ++profile.exact.complete;

            if (contacts > best) {
                best = contacts;
                profile.record(best, "EXACT");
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

        if (use_exposed) {

            ub = min(
                ub,
                contacts + min(
                    a + exposed_capacity(i, 1),
                    b + exposed_capacity(i, 0)
                )
            );
        }

        if (use_core)
            ub = min(ub, core.upper());

        if (ub <= best) {
            ++pruned;
            ++profile.exact.bounded;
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
            ++profile.exact.generated;

            // No overlapping residues.
            if (grid[q]) {
                ++profile.exact.overlap;
                continue;
            }

            
            ++profile.exact.valid;

            int y = q / side - off;

            // Remove reflection symmetry.
            if (!turned && y < 0) {
                ++profile.exact.symmetry;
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
                ++profile.exact.trapped;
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
            if (use_exposed)
                place_exposed(m.p, h);
            else
                grid[m.p] = h ? 2 : 1;

            if (use_core)
                core.toggle(i, m.p);

            dfs(
                i + 1,
                contacts + m.extra,
                ne,
                no,
                turned || m.y != 0
            );

            if (use_core)
                core.toggle(i, m.p);

            // Backtracking.
            if (use_exposed)
                unplace_exposed(m.p, h);
            else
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





int run_short(int argc, char** argv, bool use_minwalk = false, bool use_exposed = false, bool use_core = false) {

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

        if (use_minwalk) {
            certified_ub = min(
                parity,
                minwalk_area_bound(seq)
            );

            beam.bound = certified_ub;
        }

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

                if (use_minwalk) {
                    ex.upper = min(
                        ex.upper,
                        certified_ub
                    );
                }

                ex.use_exposed = use_exposed;
                ex.use_core = use_core;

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

            if (use_minwalk)
                beam.bound = certified_ub;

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

        if (use_minwalk)
            beam.bound = parity;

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





struct Replica {
    vector<int> p;
    int contacts;
};


struct Tempering {

    const string& seq;

    int n, side, center;

    vector<int> seen, index;

    int stamp = 0;
    bool use_delta = false;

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

        if (use_delta) {
            return inside_grid(q)
                && seen[q] != stamp;
        }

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


    // Occupancy of the currently active replica.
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
        vector<int> moved;
        moved.reserve(n);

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

                if (use_delta)
                    rebuild_occupancy(r[k].p);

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
                        ++profile.remc_unavailable;
                        continue;
                    }

                    bool incremental = false;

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
                    }

                    if (c < 0) {

                        if (use_delta && !incremental)
                            rebuild_occupancy(r[k].p);
                        ++profile.remc_invalid;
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

                    } else if (use_delta) {

                        if (incremental)
                            rollback_delta(
                                r[k].p,
                                q,
                                moved
                            );
                        else
                            rebuild_occupancy(r[k].p);
                    }

                    // Preserve global best solution.

                    if (c > beam.best_contacts) {

                        beam.best_contacts = c;
                        profile.record(c, "REMC");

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

            ++profile.anchor.expanded;

            for (int k = 0; k < 4; ++k) {

                ++profile.anchor.generated;

                int q = s.neigh(v.path[prev], k);

                if (v.occ.has(q)) {

                    ++profile.anchor.overlap;

                    continue;
                }

                
                ++profile.anchor.valid;

                int px = s.xof(q);
                int py = s.yof(q);

                if (
                    abs(px) > n ||
                    abs(py) > n
                ) {
                    ++profile.anchor.domain;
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
                    ++profile.anchor.closure;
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
                    ++profile.anchor.trapped;
                    continue;
                }

                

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

        
        profile.anchor.beam += cands.size() - keep;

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

    
    profile.anchor.complete += states.size();

    for (auto& v : states) {

        if (v.score > s.best_contacts) {

            s.best_contacts = v.score;
            profile.record(v.score, "ANCHORED");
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



int run_long(int argc, char** argv, bool use_minwalk = false, bool use_beam_core = false, bool use_adaptive = false, bool use_incremental = false) {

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

        int tight_bound = min(
            parity_bound,
            geometric_bound
        );

        if (use_minwalk) {
            tight_bound = min(
                tight_bound,
                minwalk_area_bound(seq)
            );
        }

        // Stronger bound for pruning and early stopping.
        beam.bound = tight_bound;

        if (use_beam_core)
            beam.enable_beam_core();

        if (!use_adaptive) {

            beam.run(
                width,
                restarts,
                true,
                seed
            );

        } else if (beam.best_contacts < tight_bound) {

            // Absolute deadlines relative
            // to beam.start.

            const bool long_protein =
                beam.n > 64;

            const double probe_share =
                long_protein ? .35 : .15;

            beam.deadline_s =
                budget * probe_share;

            beam.run(
                width,
                restarts,
                true,
                seed
            );

            const int gap = max(
                0,
                tight_bound - beam.best_contacts
            );

            if (gap > 0) {

                double beam_share;

                if (long_protein) {

                    beam_share =
                        gap <= 2 ? .45 :
                        gap <= 5 ? .60 :
                                   .70;

                } else {

                    beam_share =
                        gap <= 2 ? .20 :
                        gap <= 5 ? .25 :
                                   .30;
                }

                beam.deadline_s =
                    budget * beam_share;

                beam.run(
                    width,
                    restarts,
                    false,
                    seed
                );
            }
        }

        // Phase 2: Replica Exchange.

        Tempering mc(
            seq,
            seed ^ 0x9e3779b97f4a7c15ULL
        );
        mc.use_delta = use_incremental;

        
        run_anchored(
            beam,
            width,
            budget * 0.40
        );

        mc.run(
            beam,
            budget
        );

        
        if (beam.best_contacts > tight_bound) {
            throw runtime_error(
                "Geometric upper bound violated"
            );
        }

        // Preserve original benchmark denominator.
        beam.bound = parity_bound;

        beam.output();


        cout << "CERTIFICATE "
             << (
                 beam.best_contacts == tight_bound
                 ? "OPTIMAL"
                 : "FEASIBLE"
             )
             << ' '
             << tight_bound
             << " 0\n";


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



int solver_main(int argc, char** argv, bool use_minwalk = false, bool use_exposed = false, bool use_core = false, bool use_beam_core = false, bool use_adaptive = false, bool use_incremental = false) {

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
        return run_short(argc, argv, use_minwalk, use_exposed, use_core);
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

    return run_long(
        7,
        args,
        use_minwalk,
        use_beam_core, use_adaptive, use_incremental);
}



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


int main(int argc, char** argv) {

    profile.start = Clock::now();

    profile.history.reserve(401);

    profile.history.push_back({
        0.0, 0, "START"
    });

    int rc = comparison_main(argc, argv);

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
