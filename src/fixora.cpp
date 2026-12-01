// Fixora: Integer-Only On-Device Neural Network Training in C++ with Occupancy-Guided Shift Control

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace std;

struct Data {
    int n = 0, d = 0, c = 0;
    vector<uint8_t> X;
    vector<int> y;
};

static Data load_csv(const string& path) {
    Data D;
    FILE* f = fopen(path.c_str(), "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    if (fscanf(f, "%d %d %d", &D.n, &D.d, &D.c) != 3) exit(1);
    D.X.resize((size_t)D.n * D.d);
    D.y.resize(D.n);
    for (int i = 0; i < D.n; i++) {
        int v;
        if (fscanf(f, "%d", &D.y[i]) != 1) exit(1);
        for (int k = 0; k < D.d; k++) {
            if (fscanf(f, ",%d", &v) != 1) exit(1);
            D.X[(size_t)i * D.d + k] = (uint8_t)v;
        }
    }
    fclose(f);
    return D;
}

struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed ? seed : 1u) {}
    uint32_t next() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
};

static void split(const Data& D, uint32_t seed, vector<int>& tr, vector<int>& te) {
    Rng r(seed * 2654435761u + 7);
    tr.clear(); te.clear();
    for (int c = 0; c < D.c; c++) {
        vector<int> idx;
        for (int i = 0; i < D.n; i++) if (D.y[i] == c) idx.push_back(i);
        for (int i = (int)idx.size() - 1; i > 0; i--) swap(idx[i], idx[r.next() % (i + 1)]);
        int nte = (int)idx.size() / 5;
        for (int i = 0; i < (int)idx.size(); i++) (i < nte ? te : tr).push_back(idx[i]);
    }
}

struct FloatMLP {
    int d, h, c;
    vector<float> W1, b1, W2, b2, z1, a1, p;

    FloatMLP(int d_, int h_, int c_, uint32_t seed) : d(d_), h(h_), c(c_) {
        Rng r(seed);
        W1.resize(h * d); b1.assign(h, 0); W2.resize(c * h); b2.assign(c, 0);
        float l1 = sqrtf(6.f / d), l2 = sqrtf(6.f / h);
        for (auto& w : W1) w = ((r.next() % 20001) / 10000.f - 1.f) * l1;
        for (auto& w : W2) w = ((r.next() % 20001) / 10000.f - 1.f) * l2;
        z1.resize(h); a1.resize(h); p.resize(c);
    }

    void forward(const uint8_t* x) {
        for (int j = 0; j < h; j++) {
            float s = b1[j];
            for (int k = 0; k < d; k++) s += W1[j * d + k] * (x[k] / 128.f);
            z1[j] = s;
            a1[j] = s > 0 ? s : 0;
        }
        float m = -1e30f;
        for (int i = 0; i < c; i++) {
            float s = b2[i];
            for (int j = 0; j < h; j++) s += W2[i * h + j] * a1[j];
            p[i] = s;
            m = max(m, s);
        }
        float S = 0;
        for (int i = 0; i < c; i++) { p[i] = expf(p[i] - m); S += p[i]; }
        for (int i = 0; i < c; i++) p[i] /= S;
    }

    void train(const uint8_t* x, int y, float lr) {
        forward(x);
        vector<float> d2(c), d1(h, 0);
        for (int i = 0; i < c; i++) d2[i] = p[i] - (i == y);
        for (int j = 0; j < h; j++) {
            if (z1[j] <= 0) continue;
            float s = 0;
            for (int i = 0; i < c; i++) s += d2[i] * W2[i * h + j];
            d1[j] = s;
        }
        for (int i = 0; i < c; i++) {
            for (int j = 0; j < h; j++) W2[i * h + j] -= lr * d2[i] * a1[j];
            b2[i] -= lr * d2[i];
        }
        for (int j = 0; j < h; j++) {
            if (d1[j] == 0) continue;
            for (int k = 0; k < d; k++) W1[j * d + k] -= lr * d1[j] * (x[k] / 128.f);
            b1[j] -= lr * d1[j];
        }
    }

    int predict(const uint8_t* x) {
        forward(x);
        return (int)(max_element(p.begin(), p.end()) - p.begin());
    }
};

static int32_t EXP2LUT[256];

static void init_lut() {
    for (int f = 0; f < 256; f++) EXP2LUT[f] = (int32_t)lround(32768.0 * pow(2.0, -f / 256.0));
}

static inline int64_t ashift(int64_t v, int s) { return s >= 0 ? (v >> s) : (v << (-s)); }

struct IntCfg {
    int wbits = 8;
    int F = 6;
    bool stochastic = true;
    bool ogsc = true;
    int L = 5;
    int window = 256;
    int occ_hi = 250;
    int occ_lo = 10;
};

struct IntMLP {
    int d, h, c;
    IntCfg cfg;
    Rng rng;
    vector<int32_t> W1, b1, W2, b2;
    vector<int64_t> z1;
    vector<int32_t> hq, logit, p;
    int sh = 0, wmax;
    int off1 = 0, off2 = 0;
    int64_t nz1 = 0, at1 = 0, nz2 = 0, at2 = 0;
    int seen = 0;
    int64_t enz1 = 0, eat1 = 0, enz2 = 0, eat2 = 0;
    int epoch = 0, epochs = 1;

    static int64_t isqrt(int64_t v) {
        int64_t r = 0, b = (int64_t)1 << 40;
        while (b > v) b >>= 2;
        while (b) {
            if (v >= r + b) { v -= r + b; r = (r >> 1) + b; } else r >>= 1;
            b >>= 2;
        }
        return r;
    }

    IntMLP(int d_, int h_, int c_, IntCfg cf, uint32_t seed) : d(d_), h(h_), c(c_), cfg(cf), rng(seed) {
        wmax = (1 << (cfg.wbits - 1)) - 1;
        W1.resize(h * d); b1.assign(h, 0); W2.resize(c * h); b2.assign(c, 0);
        int64_t one = (int64_t)1 << cfg.F;
        int64_t l1 = max<int64_t>(1, isqrt(6 * one * one / d));
        int64_t l2 = max<int64_t>(1, isqrt(6 * one * one / h));
        for (auto& w : W1) w = (int32_t)clampv((int64_t)(rng.next() % (2 * l1 + 1)) - l1);
        for (auto& w : W2) w = (int32_t)clampv((int64_t)(rng.next() % (2 * l2 + 1)) - l2);
        z1.resize(h); hq.resize(h); logit.resize(c); p.resize(c);
    }

    int64_t clampv(int64_t v) const { return v > wmax ? wmax : (v < -wmax ? -wmax : v); }

    int64_t rnd(int64_t v, int s) {
        if (s <= 0) return v << (-s);
        if (s > 62) return 0;
        if (cfg.stochastic) {
            uint64_t r = ((uint64_t)rng.next() << 32) | rng.next();
            return (v + (int64_t)(r & ((1ull << s) - 1))) >> s;
        }
        return (v + ((int64_t)1 << (s - 1))) >> s;
    }

    void forward(const uint8_t* x) {
        int64_t mx = 0;
        for (int j = 0; j < h; j++) {
            int64_t s = (int64_t)b1[j] << 7;
            const int32_t* w = &W1[j * d];
            for (int k = 0; k < d; k++) s += (int64_t)x[k] * w[k];
            z1[j] = s;
            if (s > mx) mx = s;
        }
        sh = 0;
        while ((mx >> sh) > 127) sh++;
        for (int j = 0; j < h; j++) hq[j] = z1[j] > 0 ? (int32_t)(z1[j] >> sh) : 0;
        int32_t m = INT32_MIN;
        int lsh = sh + 1 - 2 * cfg.F;
        for (int i = 0; i < c; i++) {
            int64_t s = 0;
            const int32_t* w = &W2[i * h];
            for (int j = 0; j < h; j++) s += (int64_t)hq[j] * w[j];
            int64_t l = ashift(s, -lsh) + ((int64_t)b2[i] << (8 - cfg.F));
            l = max<int64_t>(-8192, min<int64_t>(8192, l));
            logit[i] = (int32_t)l;
            m = max(m, logit[i]);
        }
        int64_t S = 0;
        for (int i = 0; i < c; i++) {
            int32_t t = (int32_t)(((int64_t)(m - logit[i]) * 369) >> 8);
            int q = t >> 8, fr = t & 255;
            p[i] = q > 15 ? 0 : (EXP2LUT[fr] >> q);
            S += p[i];
        }
        for (int i = 0; i < c; i++) p[i] = (int32_t)(((int64_t)p[i] << 15) / S);
    }

    void apply(int32_t& w, int64_t g, int s, int64_t& nz, int64_t& at) {
        if (g == 0) return;
        at++;
        int64_t u = rnd(g, s);
        if (u) { nz++; w = (int32_t)clampv(w - u); }
    }

    void train(const uint8_t* x, int y) {
        forward(x);
        int32_t d2[64];
        int64_t d1[512];
        for (int i = 0; i < c; i++) d2[i] = p[i] - (i == y ? 32768 : 0);
        for (int j = 0; j < h; j++) {
            d1[j] = 0;
            if (z1[j] <= 0) continue;
            for (int i = 0; i < c; i++) d1[j] += (int64_t)d2[i] * W2[i * h + j];
        }
        int s2 = 22 + cfg.L - sh + off2, s1 = 22 + cfg.L + off1;
        int sb2 = 15 + cfg.L - cfg.F + off2, sb1 = 15 + cfg.L + off1;
        for (int i = 0; i < c; i++) {
            for (int j = 0; j < h; j++) apply(W2[i * h + j], (int64_t)d2[i] * hq[j], s2, nz2, at2);
            apply(b2[i], d2[i], sb2, nz2, at2);
        }
        for (int j = 0; j < h; j++) {
            if (!d1[j]) continue;
            for (int k = 0; k < d; k++) apply(W1[j * d + k], d1[j] * x[k], s1, nz1, at1);
            apply(b1[j], d1[j], sb1, nz1, at1);
        }
        if (++seen >= cfg.window) control();
    }

    void control() {
        int stage = (3 * epoch) / max(1, epochs);
        int hi = cfg.occ_hi >> stage, lo = cfg.occ_lo;
        auto step = [&](int64_t nz, int64_t at, int& off) {
            if (at == 0) return;
            int64_t occ = 1000 * nz / at;
            if (occ > hi) off++;
            else if (occ < lo) off--;
            off = max(-8, min(10, off));
        };
        if (cfg.ogsc) { step(nz1, at1, off1); step(nz2, at2, off2); }
        enz1 += nz1; eat1 += at1; enz2 += nz2; eat2 += at2;
        nz1 = at1 = nz2 = at2 = 0;
        seen = 0;
    }

    int predict(const uint8_t* x) {
        forward(x);
        return (int)(max_element(p.begin(), p.end()) - p.begin());
    }
};

static int ptq_predict(const FloatMLP& M, const uint8_t* x) {
    auto q = [](const vector<float>& v, vector<int>& out, float& sc) {
        float m = 1e-9f;
        for (float a : v) m = max(m, fabsf(a));
        sc = m / 127.f;
        out.resize(v.size());
        for (size_t i = 0; i < v.size(); i++) out[i] = (int)lroundf(v[i] / sc);
    };
    vector<int> q1, q2;
    float s1, s2;
    q(M.W1, q1, s1);
    q(M.W2, q2, s2);
    vector<float> a(M.h);
    float best = -1e30f;
    int arg = 0;
    for (int j = 0; j < M.h; j++) {
        long s = 0;
        for (int k = 0; k < M.d; k++) s += (long)q1[j * M.d + k] * x[k];
        float z = s * s1 / 128.f + M.b1[j];
        a[j] = z > 0 ? z : 0;
    }
    for (int i = 0; i < M.c; i++) {
        float z = M.b2[i];
        for (int j = 0; j < M.h; j++) z += q2[i * M.h + j] * s2 * a[j];
        if (z > best) { best = z; arg = i; }
    }
    return arg;
}

template <class M>
static int errors(M& m, const Data& D, const vector<int>& te) {
    int e = 0;
    for (int i : te) e += m.predict(&D.X[(size_t)i * D.d]) != D.y[i];
    return e;
}

int main(int argc, char** argv) {
    init_lut();
    if (argc < 3) {
        fprintf(stderr, "usage: fixora <data.csv> <float|ptq|rtn|sr|fixora> [-L shift] [-h hidden] [-e epochs] [-s splits] [-curve 1]\n");
        return 1;
    }
    Data D = load_csv(argv[1]);
    string mode = argv[2];
    auto getarg = [&](const char* k, int def) {
        for (int i = 3; i + 1 < argc; i++) if (!strcmp(argv[i], k)) return atoi(argv[i + 1]);
        return def;
    };
    int H = getarg("-h", 32), E = getarg("-e", 30), seeds = getarg("-s", 5);
    int L = getarg("-L", 5), wb = getarg("-w", 8), F = getarg("-F", 6), curve = getarg("-curve", 0);
    long total_err = 0, total_n = 0;
    double secs = 0;

    for (int sd = 1; sd <= seeds; sd++) {
        vector<int> tr, te;
        split(D, sd, tr, te);
        Rng shuf(1000 + sd);
        auto t0 = chrono::steady_clock::now();
        if (mode == "float" || mode == "ptq") {
            FloatMLP M(D.d, H, D.c, 77 + sd);
            float lr = ldexpf(1.f, -L);
            for (int e = 0; e < E; e++) {
                for (int i = (int)tr.size() - 1; i > 0; i--) swap(tr[i], tr[shuf.next() % (i + 1)]);
                for (int i : tr) M.train(&D.X[(size_t)i * D.d], D.y[i], lr);
                if (curve && sd == 1) printf("curve %d %d\n", e, (int)te.size() - errors(M, D, te));
            }
            if (mode == "float") total_err += errors(M, D, te);
            else {
                int e = 0;
                for (int i : te) e += ptq_predict(M, &D.X[(size_t)i * D.d]) != D.y[i];
                total_err += e;
            }
        } else {
            IntCfg cf;
            cf.wbits = wb; cf.F = F; cf.L = L;
            cf.stochastic = (mode != "rtn");
            cf.ogsc = (mode == "fixora");
            IntMLP M(D.d, H, D.c, cf, 77 + sd);
            M.epochs = E;
            for (int e = 0; e < E; e++) {
                M.epoch = e;
                M.enz1 = M.eat1 = M.enz2 = M.eat2 = 0;
                for (int i = (int)tr.size() - 1; i > 0; i--) swap(tr[i], tr[shuf.next() % (i + 1)]);
                for (int i : tr) M.train(&D.X[(size_t)i * D.d], D.y[i]);
                M.control();
                if (curve && sd == 1) {
                    int64_t den = M.eat1 + M.eat2;
                    int64_t occ = den ? 1000 * (M.enz1 + M.enz2) / den : 0;
                    printf("curve %d %d %lld %d %d\n", e, (int)te.size() - errors(M, D, te), (long long)occ, M.off1, M.off2);
                }
            }
            total_err += errors(M, D, te);
        }
        secs += chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        total_n += te.size();
    }
    printf("result mode=%s L=%d w=%d err=%ld n=%ld acc_permille=%ld train_ms=%ld\n", mode.c_str(), L, wb,
           total_err, total_n, 1000 * (total_n - total_err) / total_n, (long)(secs * 1000 / seeds));
    return 0;
}
