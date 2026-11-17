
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

struct State {
    vector<int> coords;
    SparseBits occupied, hydrophobic;
    int contacts=0, open_even=0, open_odd=0;
    int hc=0, hx=0, hy=0, hs=0, core=0;
    bool turned=false;
};

struct Candidate {
    double score;
    int parent, pos, contacts, oe, oo, hc, hx, hy, hs, core;
    bool turned;
    size_t order;
};

struct Search {
    string seq;
    int n, side, offset, words, bound;
    double deadline_s, compact=.2, jitter=.3, bound_weight=.07, core_weight=0.0;
    Clock::time_point start;
    Counts totals;

    mt19937_64 rng;
    uniform_real_distribution<double> uniform{0.0,1.0};

    vector<pair<int,int>> suffix;
    vector<int> best;

    int best_contacts=0, restarts=0, complete=0;
    bool warm_used=false;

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


                    // Potential future H-H contact sites.
                    // Used only for ranking, not B&B pruning.
                    int core=s.core;

                    if(core_weight>0.0) {
                        core-=max(0,adj-1);

                        if(is_h) {
                            for(int t=0;t<4;++t) {
                                int a=neigh(q,t);

                                if(has(s.occupied,a))
                                    continue;

                                int nh=0;

                                for(int z=0;z<4;++z)
                                    nh+=int(
                                        has(
                                            s.hydrophobic,
                                            neigh(a,z)
                                        )
                                    );

                                if(nh>0)
                                    ++core;
                            }
                        }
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
                        +core_weight*core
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
                        core,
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

                if(is_h)
                    set(child.hydrophobic,c.pos);

                child.contacts=c.contacts;
                child.open_even=c.oe;
                child.open_odd=c.oo;
                child.hc=c.hc;
                child.hx=c.hx;
                child.hy=c.hy;
                child.hs=c.hs;
                child.core=c.core;
                child.turned=c.turned;

                next.push_back(move(child));
            }

            states=move(next);
        }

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

    void run_hybrid(
        int width,
        int max_restarts,
        uint64_t seed,
        double base_share,
        double hcore_weight
    ) {
        if(n<70) {
            core_weight=0.0;
            run(width,max_restarts,true,seed);
            return;
        }

        const double full_budget=deadline_s;

        // Phase 1: original Sparse.
        core_weight=0.0;
        deadline_s=full_budget*base_share;
        run(width,max_restarts,true,seed);

        // Phase 2: H-core guidance.
        // Keep the best structure from Phase 1.
        core_weight=hcore_weight;
        deadline_s=full_budget;
        run(width,max_restarts,false,seed);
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

int main(int argc,char**argv) {
    try {
        if(argc!=6 && argc!=7 && argc!=8) {
            cerr<<"Usage: beam_hp SEQUENCE SEED WIDTH SECONDS RESTARTS [BASE_SHARE] [HCORE_WEIGHT]\n";
            return 2;
        }

        string seq=argv[1];
        uint64_t seed=stoull(argv[2]);
        int width=stoi(argv[3]);
        double seconds=stod(argv[4]);
        int restarts=stoi(argv[5]);
        double base_share=(argc>=7)?stod(argv[6]):0.40;
        double hcore_weight=(argc>=8)?stod(argv[7]):0.50;

        if(
            width<1
            || width>20000
            || restarts<1
            || seconds<=0
            || seconds>600
            || base_share<=0.0 || base_share>=1.0
            || hcore_weight<0.0 || hcore_weight>3.0
        ) {
            throw runtime_error("invalid arguments");
        }

        Search search(
            seq,
            seed,
            seconds,
            .2,
            .3,
            .07
        );

        search.run_hybrid(
            width,
            restarts,
            seed,
            base_share,
            hcore_weight
        );

        search.output();

    } catch(const exception& e) {
        cerr<<"ERROR "<<e.what()<<'\n';
        return 1;
    }
}
