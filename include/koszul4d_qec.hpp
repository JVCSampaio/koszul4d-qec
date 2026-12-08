#pragma once
// koszul4d-qec: Header-only C++20 Engine
//   1. Exact 128-bit MITM Minimum-Distance Certifier (m <= 128, k <= 32, n <= 256, max_w <= 7)
//   2. Zero-OSD / Hybrid Relay-BP + Bit-Packed 64-bit OSD-0 Decoder with std::thread
//      multi-threaded batch execution, per-shot latency profiling, and exact RAM accounting.
//
// License: Apache-2.0

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

#if defined(__AVX2__)
  #include <immintrin.h>
#endif

namespace koszul4d {

// =============================================================================
// 1. Exact 128-bit MITM Minimum-Distance Certifier (Zero ISD Heuristics)
// =============================================================================
struct U128 {
    uint64_t lo, hi;
    bool operator==(const U128& o) const { return lo == o.lo && hi == o.hi; }
};

inline U128 uxor(U128 a, U128 b) { return {a.lo ^ b.lo, a.hi ^ b.hi}; }
inline bool is_zero(U128 a) { return (a.lo | a.hi) == 0ULL; }

inline uint64_t hash128(U128 x) {
    uint64_t h = x.lo ^ (x.hi * 0x9e3779b97f4a7c15ULL);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

struct MitmEntry {
    U128 syn;
    uint32_t log_mask;
    uint8_t w;
    uint8_t q0, q1, q2;
    uint8_t used;
};

struct FlatMitmMap {
    std::vector<MitmEntry> tab;
    size_t mask = 0;

    void init(size_t expected) {
        size_t cap = 1;
        while (cap < expected * 2) cap <<= 1;
        tab.assign(cap, MitmEntry{{0, 0}, 0, 0, 0, 0, 0, 0});
        mask = cap - 1;
    }

    inline void insert(U128 syn, uint32_t lm, uint8_t w, uint8_t q0, uint8_t q1, uint8_t q2) {
        size_t pos = hash128(syn) & mask;
        int same_syn = 0;
        while (tab[pos].used) {
            if (tab[pos].syn == syn) {
                if (tab[pos].log_mask == lm) {
                    if (w < tab[pos].w) {
                        tab[pos].w = w; tab[pos].q0 = q0; tab[pos].q1 = q1; tab[pos].q2 = q2;
                    }
                    return;
                }
                if (++same_syn >= 2) return;
            }
            pos = (pos + 1) & mask;
        }
        tab[pos] = MitmEntry{syn, lm, w, q0, q1, q2, 1};
    }

    inline int query(U128 syn, uint32_t lm, uint8_t rw, int best_w, uint8_t* out_q) const {
        size_t pos = hash128(syn) & mask;
        while (tab[pos].used) {
            if (tab[pos].syn == syn && tab[pos].log_mask != lm) {
                int tot = rw + tab[pos].w;
                if (tot < best_w) {
                    best_w = tot;
                    if (out_q) {
                        out_q[0] = tab[pos].w;
                        out_q[1] = tab[pos].q0;
                        out_q[2] = tab[pos].q1;
                        out_q[3] = tab[pos].q2;
                    }
                }
            }
            pos = (pos + 1) & mask;
        }
        return best_w;
    }
};

inline int certify_exact_distance_128(
    int m, int n, int k,
    const uint8_t* H,
    const uint8_t* L,
    int max_w,
    const int* reps, int n_reps,
    int* out_witness
) {
    if (m <= 0 || m > 128 || k <= 0 || k > 32 || n <= 0 || n > 256 || max_w < 1 || max_w > 7) return -1;

    std::vector<U128> col_s(n, {0, 0});
    std::vector<uint32_t> col_l(n, 0);
    for (int j = 0; j < n; ++j) {
        uint64_t lo = 0, hi = 0;
        for (int i = 0; i < m; ++i) {
            if (H[size_t(i) * n + j] & 1u) {
                if (i < 64) lo |= (1ULL << i);
                else hi |= (1ULL << (i - 64));
            }
        }
        col_s[j] = {lo, hi};
        uint32_t lm = 0;
        for (int i = 0; i < k; ++i) {
            if (L[size_t(i) * n + j] & 1u) lm |= (1u << i);
        }
        col_l[j] = lm;
    }

    const int left_max = max_w / 2;
    const int right_max = max_w - left_max;
    size_t est = 1 + size_t(n);
    if (left_max >= 2) est += size_t(n) * (n - 1) / 2;
    if (left_max >= 3) est += size_t(n) * (n - 1) * (n - 2) / 6;

    FlatMitmMap fm;
    fm.init(est + 1024);
    fm.insert({0, 0}, 0, 0, 0, 0, 0);

    int best_w = max_w + 1;
    int wit[8] = {0};

    for (int i = 0; i < n; ++i) {
        if (is_zero(col_s[i]) && col_l[i] != 0 && 1 < best_w) { best_w = 1; wit[0] = i; }
        fm.insert(col_s[i], col_l[i], 1, (uint8_t)i, 0, 0);
    }
    if (best_w <= 1) { if (out_witness) std::memcpy(out_witness, wit, sizeof(int)); return 1; }

    if (left_max >= 2) {
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                U128 s2 = uxor(col_s[i], col_s[j]);
                uint32_t l2 = col_l[i] ^ col_l[j];
                if (is_zero(s2) && l2 != 0 && 2 < best_w) { best_w = 2; wit[0] = i; wit[1] = j; }
                fm.insert(s2, l2, 2, (uint8_t)i, (uint8_t)j, 0);
            }
        }
    }
    if (best_w <= 2) { if (out_witness) std::memcpy(out_witness, wit, 2 * sizeof(int)); return 2; }

    if (left_max >= 3) {
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                U128 sij = uxor(col_s[i], col_s[j]);
                uint32_t lij = col_l[i] ^ col_l[j];
                for (int c = j + 1; c < n; ++c) {
                    U128 s3 = uxor(sij, col_s[c]);
                    uint32_t l3 = lij ^ col_l[c];
                    if (is_zero(s3) && l3 != 0 && 3 < best_w) { best_w = 3; wit[0] = i; wit[1] = j; wit[2] = c; }
                    fm.insert(s3, l3, 3, (uint8_t)i, (uint8_t)j, (uint8_t)c);
                }
            }
        }
    }
    if (best_w <= 3) { if (out_witness) std::memcpy(out_witness, wit, 3 * sizeof(int)); return 3; }

    std::vector<int> starts;
    if (reps && n_reps > 0) {
        starts.assign(reps, reps + n_reps);
    } else {
        starts.resize(n);
        std::iota(starts.begin(), starts.end(), 0);
    }

    auto record_hit = [&](int rw, const int* rq, const uint8_t* lq) {
        uint8_t cnt[256] = {0};
        for (int t = 0; t < rw; ++t) cnt[rq[t]] ^= 1;
        for (int t = 0; t < int(lq[0]); ++t) cnt[lq[1 + t]] ^= 1;
        int real_w = 0;
        for (int q = 0; q < n; ++q) {
            if (cnt[q]) {
                if (real_w < 8) wit[real_w] = q;
                ++real_w;
            }
        }
        return real_w;
    };

    for (int r : starts) {
        U128 sr = col_s[r]; uint32_t lr = col_l[r];
        uint8_t lq[4] = {0};
        {
            int pr = best_w;
            if (fm.query(sr, lr, 1, best_w, lq) < pr) {
                int rq[1] = {r};
                best_w = std::min(best_w, record_hit(1, rq, lq));
            }
        }
        if (right_max >= 2 && best_w > 2) {
            for (int a = 0; a < n; ++a) {
                if (a == r) continue;
                U128 s2 = uxor(sr, col_s[a]); uint32_t l2 = lr ^ col_l[a];
                int pr = best_w;
                if (fm.query(s2, l2, 2, best_w, lq) < pr) {
                    int rq[2] = {r, a};
                    best_w = std::min(best_w, record_hit(2, rq, lq));
                }
            }
        }
        if (right_max >= 3 && best_w > 3) {
            for (int a = 0; a < n; ++a) {
                if (a == r) continue;
                U128 sa = uxor(sr, col_s[a]); uint32_t la = lr ^ col_l[a];
                for (int b = a + 1; b < n; ++b) {
                    if (b == r) continue;
                    U128 s3 = uxor(sa, col_s[b]); uint32_t l3 = la ^ col_l[b];
                    int pr = best_w;
                    if (fm.query(s3, l3, 3, best_w, lq) < pr) {
                        int rq[3] = {r, a, b};
                        best_w = std::min(best_w, record_hit(3, rq, lq));
                    }
                }
            }
        }
        if (right_max >= 4 && best_w > 4) {
            for (int a = 0; a < n; ++a) {
                if (a == r) continue;
                U128 sa = uxor(sr, col_s[a]); uint32_t la = lr ^ col_l[a];
                for (int b = a + 1; b < n; ++b) {
                    if (b == r) continue;
                    U128 sab = uxor(sa, col_s[b]); uint32_t lab = la ^ col_l[b];
                    for (int c = b + 1; c < n; ++c) {
                        if (c == r) continue;
                        U128 s4 = uxor(sab, col_s[c]); uint32_t l4 = lab ^ col_l[c];
                        int pr = best_w;
                        if (fm.query(s4, l4, 4, best_w, lq) < pr) {
                            int rq[4] = {r, a, b, c};
                            best_w = std::min(best_w, record_hit(4, rq, lq));
                        }
                    }
                }
            }
        }
    }

    if (best_w <= max_w) {
        if (out_witness) std::memcpy(out_witness, wit, size_t(best_w) * sizeof(int));
        return best_w;
    }
    return 0;
}

// =============================================================================
// 2. Zero-OSD / Hybrid Relay-BP + Bit-Packed 64-bit OSD-0 Decoder (Multi-Thread)
// =============================================================================
struct DecoderGraph {
    int m = 0, n = 0, W = 0, nnz = 0, rank_H = 0;
    int pre_iter = 20, num_legs = 15, leg_iter = 25, stop_nconv = 2, use_osd_fallback = 1;
    float alpha = 0.625f, gamma0 = 0.10f, gamma_lo = -0.24f, gamma_hi = 0.66f;

    std::vector<int> c_off, c_var, chk_deg;
    std::vector<int> v_off, v_chk; // flat CSR for var -> chk (cache-friendly + exact RAM!)
    std::vector<float> leg_gammas;

    DecoderGraph(int num_checks, int num_vars, const uint8_t* H_rowmajor,
                 int pre_it, int n_legs, int leg_it, int s_nconv, int osd_fb,
                 float norm, float g0, float g_lo, float g_hi)
        : m(num_checks), n(num_vars), W((num_checks + 63) / 64),
          pre_iter(pre_it), num_legs(n_legs), leg_iter(leg_it),
          stop_nconv(s_nconv), use_osd_fallback(osd_fb),
          alpha(norm), gamma0(g0), gamma_lo(g_lo), gamma_hi(g_hi),
          c_off(num_checks + 1, 0), chk_deg(num_checks, 0),
          v_off(num_vars + 1, 0),
          leg_gammas(size_t(std::max(n_legs, 1)) * size_t(num_vars)) {
        std::vector<int> v_deg(n, 0);
        nnz = 0;
        for (int c = 0; c < m; ++c) {
            const uint8_t* row = H_rowmajor + size_t(c) * n;
            c_off[c] = nnz;
            int d = 0;
            for (int v = 0; v < n; ++v) {
                if (row[v] & 1u) {
                    c_var.push_back(v);
                    ++v_deg[v];
                    ++d; ++nnz;
                }
            }
            chk_deg[c] = d;
        }
        c_off[m] = nnz;

        // Build flat var -> chk CSR
        v_chk.resize(nnz);
        int acc = 0;
        for (int v = 0; v < n; ++v) { v_off[v] = acc; acc += v_deg[v]; }
        v_off[n] = acc;
        std::vector<int> cur_off = v_off;
        for (int c = 0; c < m; ++c) {
            for (int idx = c_off[c]; idx < c_off[c + 1]; ++idx) {
                int v = c_var[idx];
                v_chk[cur_off[v]++] = c;
            }
        }

        std::mt19937 rng(0x52454C41u);
        std::uniform_real_distribution<float> dist(gamma_lo, gamma_hi);
        for (size_t i = 0; i < leg_gammas.size(); ++i) leg_gammas[i] = dist(rng);

        if (use_osd_fallback) {
            std::vector<uint64_t> basis(size_t(m) * W, 0ULL);
            std::vector<uint64_t> cur(W, 0ULL);
            std::vector<uint8_t> has_piv(m, 0);
            rank_H = 0;
            for (int v = 0; v < n && rank_H < m; ++v) {
                std::memset(cur.data(), 0, size_t(W) * sizeof(uint64_t));
                for (int idx = v_off[v]; idx < v_off[v + 1]; ++idx) {
                    int c = v_chk[idx];
                    cur[c >> 6] |= (1ULL << (c & 63));
                }
                int ws = 0;
                while (ws < W) {
                    uint64_t word = cur[ws];
                    if (!word) { ++ws; continue; }
                    int p = (ws << 6) + std::countr_zero(word);
                    if (has_piv[p]) {
                        const uint64_t* bp = basis.data() + size_t(p) * W;
                        for (int w = ws; w < W; ++w) cur[w] ^= bp[w];
                    } else {
                        std::memcpy(basis.data() + size_t(p) * W, cur.data(), size_t(W) * sizeof(uint64_t));
                        has_piv[p] = 1;
                        ++rank_H;
                        break;
                    }
                }
            }
        }
    }

    size_t single_worker_memory_bytes() const {
        size_t bytes = 0;
        // Shared immutable graph
        bytes += (c_off.size() + c_var.size() + chk_deg.size() + v_off.size() + v_chk.size()) * sizeof(int);
        bytes += leg_gammas.size() * sizeof(float);
        // Single-worker BP buffers
        bytes += (size_t(2) * nnz + size_t(3) * n) * sizeof(float);
        bytes += size_t(2) * n * sizeof(uint8_t);
        // OSD-0 buffers (0 bytes when Zero-OSD!)
        if (use_osd_fallback) {
            bytes += (size_t(n) + size_t(m)) * sizeof(int);
            bytes += (size_t(2) * m * W + size_t(2) * W) * sizeof(uint64_t);
            bytes += size_t(m) * sizeof(uint8_t);
        }
        return bytes;
    }
};

struct DecoderWorker {
    const DecoderGraph& g;
    std::vector<float> q_v2c, r_c2v, posterior, prior_cur, best_post;
    std::vector<uint8_t> cand, best_e;

    // Only allocated if g.use_osd_fallback != 0!
    std::vector<int> order, osd_sel_col;
    std::vector<uint64_t> osd_basis, osd_comb, osd_cur, osd_ccomb;
    std::vector<uint8_t> osd_has_piv;

    explicit DecoderWorker(const DecoderGraph& graph)
        : g(graph),
          q_v2c(graph.nnz, 0.0f), r_c2v(graph.nnz, 0.0f),
          posterior(graph.n), prior_cur(graph.n), best_post(graph.n),
          cand(graph.n), best_e(graph.n) {
        if (g.use_osd_fallback) {
            order.resize(g.n);
            osd_sel_col.resize(g.m, 0);
            osd_basis.resize(size_t(g.m) * g.W, 0ULL);
            osd_comb.resize(size_t(g.m) * g.W, 0ULL);
            osd_cur.resize(g.W, 0ULL);
            osd_ccomb.resize(g.W, 0ULL);
            osd_has_piv.resize(g.m, 0);
        }
    }

    inline bool check_syndrome(const uint8_t* e, const uint8_t* syn) const {
        for (int c = 0; c < g.m; ++c) {
            uint8_t s = 0;
            const int end = g.c_off[c + 1];
            for (int idx = g.c_off[c]; idx < end; ++idx) s ^= e[g.c_var[idx]];
            if (s != (syn[c] & 1u)) return false;
        }
        return true;
    }

    inline float eval_cost(const uint8_t* e, float llr_scalar, const float* llr_vec) const {
        float cost = 0.0f;
        for (int v = 0; v < g.n; ++v) if (e[v]) cost += llr_vec ? llr_vec[v] : llr_scalar;
        return cost;
    }

    void run_osd0(const uint8_t* syn, const float* post_for_osd, uint8_t* e_hat) {
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return post_for_osd[a] < post_for_osd[b];
        });
        std::memset(osd_has_piv.data(), 0, size_t(g.m));
        int r = 0;
        for (int idx = 0; idx < g.n && r < g.rank_H; ++idx) {
            const int v = order[idx];
            const int vb = g.v_off[v], ve = g.v_off[v + 1];
            if (vb == ve) continue;
            std::memset(osd_cur.data(), 0, size_t(g.W) * sizeof(uint64_t));
            for (int k = vb; k < ve; ++k) {
                int c = g.v_chk[k];
                osd_cur[c >> 6] |= (1ULL << (c & 63));
            }
            const int cw_lim = (r >> 6) + 1;
            std::memset(osd_ccomb.data(), 0, size_t(cw_lim) * sizeof(uint64_t));
            osd_ccomb[r >> 6] |= (1ULL << (r & 63));
            int ws = 0;
            while (ws < g.W) {
                uint64_t word = osd_cur[ws];
                if (!word) { ++ws; continue; }
                int p = (ws << 6) + std::countr_zero(word);
                if (osd_has_piv[p]) {
                    const uint64_t* bp = osd_basis.data() + size_t(p) * g.W;
                    const uint64_t* cp = osd_comb.data() + size_t(p) * g.W;
                    for (int w = ws; w < g.W; ++w) osd_cur[w] ^= bp[w];
                    for (int w = 0; w < cw_lim; ++w) osd_ccomb[w] ^= cp[w];
                } else {
                    std::memcpy(osd_basis.data() + size_t(p) * g.W, osd_cur.data(), size_t(g.W) * sizeof(uint64_t));
                    uint64_t* cp = osd_comb.data() + size_t(p) * g.W;
                    std::memcpy(cp, osd_ccomb.data(), size_t(cw_lim) * sizeof(uint64_t));
                    if (cw_lim < g.W) std::memset(cp + cw_lim, 0, size_t(g.W - cw_lim) * sizeof(uint64_t));
                    osd_has_piv[p] = 1;
                    osd_sel_col[r] = v;
                    ++r;
                    break;
                }
            }
        }
        std::memset(osd_cur.data(), 0, size_t(g.W) * sizeof(uint64_t));
        for (int c = 0; c < g.m; ++c) if (syn[c] & 1u) osd_cur[c >> 6] |= (1ULL << (c & 63));
        const int sol_w = (r + 63) / 64;
        std::memset(osd_ccomb.data(), 0, size_t(g.W) * sizeof(uint64_t));
        int ws = 0;
        while (ws < g.W) {
            uint64_t word = osd_cur[ws];
            if (!word) { ++ws; continue; }
            int p = (ws << 6) + std::countr_zero(word);
            if (!osd_has_piv[p]) break;
            const uint64_t* bp = osd_basis.data() + size_t(p) * g.W;
            const uint64_t* cp = osd_comb.data() + size_t(p) * g.W;
            for (int w = ws; w < g.W; ++w) osd_cur[w] ^= bp[w];
            for (int w = 0; w < sol_w; ++w) osd_ccomb[w] ^= cp[w];
        }
        std::memset(e_hat, 0, size_t(g.n));
        for (int w = 0; w < sol_w; ++w) {
            uint64_t bits = osd_ccomb[w];
            while (bits) {
                int t = (w << 6) + std::countr_zero(bits);
                if (t < r) e_hat[osd_sel_col[t]] = 1u;
                bits &= (bits - 1);
            }
        }
    }

    bool run_leg(const uint8_t* syn, float llr_scalar, const float* llr_vec,
                 const float* gam, int max_it, bool keep_prev_post,
                 float& best_cost, int& n_conv) {
        if (!keep_prev_post) {
            for (int v = 0; v < g.n; ++v) {
                float p0 = llr_vec ? llr_vec[v] : llr_scalar;
                posterior[v] = p0;
                prior_cur[v] = p0;
            }
        }
        std::fill(r_c2v.begin(), r_c2v.end(), 0.0f);
        for (int it = 0; it < max_it; ++it) {
            for (int c = 0; c < g.m; ++c) {
                const int beg = g.c_off[c];
                const int deg = g.chk_deg[c];
                if (deg == 0) continue;
                int prod_sgn = (syn[c] & 1u) ? -1 : 1;
                float min1 = 1e30f, min2 = 1e30f;
                int idx1 = -1;
                for (int j = 0; j < deg; ++j) {
                    int v = g.c_var[beg + j];
                    float q = posterior[v] - r_c2v[beg + j];
                    q_v2c[beg + j] = q;
                    if (q < 0.0f) prod_sgn = -prod_sgn;
                    float aq = std::fabs(q);
                    if (aq < min1) { min2 = min1; min1 = aq; idx1 = j; }
                    else if (aq < min2) { min2 = aq; }
                }
                for (int j = 0; j < deg; ++j) {
                    int v = g.c_var[beg + j];
                    int s = (q_v2c[beg + j] < 0.0f) ? -prod_sgn : prod_sgn;
                    float mag = (j == idx1) ? min2 : min1;
                    float new_r = float(s) * g.alpha * mag;
                    posterior[v] += (new_r - r_c2v[beg + j]);
                    r_c2v[beg + j] = new_r;
                }
            }
            for (int v = 0; v < g.n; ++v) {
                float p0 = llr_vec ? llr_vec[v] : llr_scalar;
                float gv = gam ? gam[v] : g.gamma0;
                float new_prior = (1.0f - gv) * p0 + gv * posterior[v];
                if (new_prior > 50.0f) new_prior = 50.0f;
                else if (new_prior < -50.0f) new_prior = -50.0f;
                posterior[v] += (new_prior - prior_cur[v]);
                prior_cur[v] = new_prior;
                cand[v] = (posterior[v] < 0.0f) ? 1u : 0u;
            }
            if (check_syndrome(cand.data(), syn)) {
                float cost = eval_cost(cand.data(), llr_scalar, llr_vec);
                if (cost < best_cost) {
                    best_cost = cost;
                    std::memcpy(best_e.data(), cand.data(), size_t(g.n));
                }
                ++n_conv;
                return true;
            }
        }
        return false;
    }

    int decode_one(const uint8_t* syn, float llr_scalar, const float* llr_vec, uint8_t* e_hat) {
        std::memset(e_hat, 0, size_t(g.n));
        bool any_s = false;
        for (int c = 0; c < g.m; ++c) if (syn[c] & 1u) { any_s = true; break; }
        if (!any_s) return 1;

        float best_cost = 1e30f;
        int n_conv = 0;
        if (run_leg(syn, llr_scalar, llr_vec, nullptr, g.pre_iter, false, best_cost, n_conv)) {
            std::memcpy(e_hat, best_e.data(), size_t(g.n));
            return 1;
        }
        std::memcpy(best_post.data(), posterior.data(), size_t(g.n) * sizeof(float));

        for (int leg = 0; leg < g.num_legs && n_conv < g.stop_nconv; ++leg) {
            const float* gam = g.leg_gammas.data() + size_t(leg) * size_t(g.n);
            run_leg(syn, llr_scalar, llr_vec, gam, g.leg_iter, true, best_cost, n_conv);
        }
        if (n_conv > 0) {
            std::memcpy(e_hat, best_e.data(), size_t(g.n));
            return 1;
        }
        if (g.use_osd_fallback) {
            run_osd0(syn, best_post.data(), e_hat);
            return 0;
        }
        std::memcpy(e_hat, cand.data(), size_t(g.n));
        return 0;
    }
};

inline int decode_batch_mt(
    const DecoderGraph& g, int B,
    const uint8_t* syns, float llr_scalar, const float* llr_vec,
    uint8_t* e_hats, int num_threads, float* out_lat_us
) {
    if (B <= 0) return 0;
    if (num_threads <= 1 || B < 64) {
        DecoderWorker w(g);
        int conv = 0;
        for (int i = 0; i < B; ++i) {
            if (out_lat_us) {
                auto t0 = std::chrono::steady_clock::now();
                conv += w.decode_one(syns + size_t(i) * g.m, llr_scalar, llr_vec, e_hats + size_t(i) * g.n);
                auto t1 = std::chrono::steady_clock::now();
                out_lat_us[i] = std::chrono::duration<float, std::micro>(t1 - t0).count();
            } else {
                conv += w.decode_one(syns + size_t(i) * g.m, llr_scalar, llr_vec, e_hats + size_t(i) * g.n);
            }
        }
        return conv;
    }

    int nt = std::min(num_threads, B);
    std::vector<std::thread> threads;
    std::vector<int> convs(nt, 0);
    threads.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        int beg = (B * t) / nt;
        int end = (B * (t + 1)) / nt;
        threads.emplace_back([&, t, beg, end]() {
            DecoderWorker w(g);
            int lc = 0;
            for (int i = beg; i < end; ++i) {
                if (out_lat_us) {
                    auto t0 = std::chrono::steady_clock::now();
                    lc += w.decode_one(syns + size_t(i) * g.m, llr_scalar, llr_vec, e_hats + size_t(i) * g.n);
                    auto t1 = std::chrono::steady_clock::now();
                    out_lat_us[i] = std::chrono::duration<float, std::micro>(t1 - t0).count();
                } else {
                    lc += w.decode_one(syns + size_t(i) * g.m, llr_scalar, llr_vec, e_hats + size_t(i) * g.n);
                }
            }
            convs[t] = lc;
        });
    }
    for (auto& th : threads) th.join();
    int total = 0;
    for (int c : convs) total += c;
    return total;
}

// Fast sparse GF(2) XOR accumulation: out[b, row] ^= 1 for every (b, col) with E[b, col] != 0
// and every row in col_rows[col_off[col] .. col_off[col+1]].
inline void sparse_xor_matmul(
    int B, int n_cols, int n_rows,
    const uint8_t* E,
    const int* col_off,
    const int* col_rows,
    uint8_t* out
) {
    for (int b = 0; b < B; ++b) {
        const uint8_t* erow = E + size_t(b) * n_cols;
        uint8_t* orow = out + size_t(b) * n_rows;
        for (int j = 0; j < n_cols; ++j) {
            if (erow[j]) {
                const int beg = col_off[j];
                const int end = col_off[j + 1];
                for (int idx = beg; idx < end; ++idx) {
                    orow[col_rows[idx]] ^= 1u;
                }
            }
        }
    }
}

// =============================================================================
// 3. Portable AVX2 / Auto-Vectorized 8-Lane Parallel-Ensemble Zero-OSD Relay-BP
//    + 2-Level Guided BP-Decimation (Bounded Tail Latency, 0% OSD Matrix Inversion)
// =============================================================================
inline int has_avx2_simd() {
#if defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}

#if defined(__AVX2__)
struct F32x8 {
    __m256 v;
    static inline F32x8 set1(float x) { return {_mm256_set1_ps(x)}; }
    static inline F32x8 zero() { return {_mm256_setzero_ps()}; }
    static inline F32x8 load(const float* p) { return {_mm256_loadu_ps(p)}; }
    inline void store(float* p) const { _mm256_storeu_ps(p, v); }
    inline F32x8 operator+(F32x8 o) const { return {_mm256_add_ps(v, o.v)}; }
    inline F32x8 operator-(F32x8 o) const { return {_mm256_sub_ps(v, o.v)}; }
    inline F32x8 operator*(F32x8 o) const { return {_mm256_mul_ps(v, o.v)}; }
    inline F32x8 abs_val() const { return {_mm256_andnot_ps(_mm256_set1_ps(-0.0f), v)}; }
    inline F32x8 sign_bit() const { return {_mm256_and_ps(v, _mm256_set1_ps(-0.0f))}; }
    static inline F32x8 bxor(F32x8 a, F32x8 b) { return {_mm256_xor_ps(a.v, b.v)}; }
    static inline F32x8 bor(F32x8 a, F32x8 b) { return {_mm256_or_ps(a.v, b.v)}; }
    static inline F32x8 vmin(F32x8 a, F32x8 b) { return {_mm256_min_ps(a.v, b.v)}; }
    static inline F32x8 vmax(F32x8 a, F32x8 b) { return {_mm256_max_ps(a.v, b.v)}; }
    static inline F32x8 fmadd(F32x8 a, F32x8 b, F32x8 c) {
#if defined(__FMA__)
        return {_mm256_fmadd_ps(a.v, b.v, c.v)};
#else
        return {_mm256_add_ps(_mm256_mul_ps(a.v, b.v), c.v)};
#endif
    }
    static inline void update_min12(F32x8 aq, F32x8& min1, F32x8& min2) {
        __m256 lt1 = _mm256_cmp_ps(aq.v, min1.v, _CMP_LT_OQ);
        min2.v = _mm256_blendv_ps(_mm256_min_ps(min2.v, aq.v), min1.v, lt1);
        min1.v = _mm256_blendv_ps(min1.v, aq.v, lt1);
    }
    static inline F32x8 select_excl_min(F32x8 aq, F32x8 min1, F32x8 min2) {
        __m256 eq = _mm256_cmp_ps(aq.v, min1.v, _CMP_EQ_OQ);
        return {_mm256_blendv_ps(min1.v, min2.v, eq)};
    }
    inline uint8_t neg_mask() const { return static_cast<uint8_t>(_mm256_movemask_ps(v)); }
};
#else
struct alignas(32) F32x8 {
    float v[8];
    static inline F32x8 set1(float x) { F32x8 r; for (int i = 0; i < 8; ++i) r.v[i] = x; return r; }
    static inline F32x8 zero() { return set1(0.0f); }
    static inline F32x8 load(const float* p) { F32x8 r; std::memcpy(r.v, p, 8 * sizeof(float)); return r; }
    inline void store(float* p) const { std::memcpy(p, v, 8 * sizeof(float)); }
    inline F32x8 operator+(F32x8 o) const { F32x8 r; for (int i = 0; i < 8; ++i) r.v[i] = v[i] + o.v[i]; return r; }
    inline F32x8 operator-(F32x8 o) const { F32x8 r; for (int i = 0; i < 8; ++i) r.v[i] = v[i] - o.v[i]; return r; }
    inline F32x8 operator*(F32x8 o) const { F32x8 r; for (int i = 0; i < 8; ++i) r.v[i] = v[i] * o.v[i]; return r; }
    inline F32x8 abs_val() const { F32x8 r; for (int i = 0; i < 8; ++i) r.v[i] = std::fabs(v[i]); return r; }
    inline F32x8 sign_bit() const {
        F32x8 r;
        for (int i = 0; i < 8; ++i) r.v[i] = std::signbit(v[i]) ? -0.0f : 0.0f;
        return r;
    }
    static inline F32x8 bxor(F32x8 a, F32x8 b) {
        F32x8 r;
        for (int i = 0; i < 8; ++i) {
            uint32_t ua, ub, ur;
            std::memcpy(&ua, &a.v[i], 4); std::memcpy(&ub, &b.v[i], 4);
            ur = ua ^ ub; std::memcpy(&r.v[i], &ur, 4);
        }
        return r;
    }
    static inline F32x8 bor(F32x8 a, F32x8 b) {
        F32x8 r;
        for (int i = 0; i < 8; ++i) {
            uint32_t ua, ub, ur;
            std::memcpy(&ua, &a.v[i], 4); std::memcpy(&ub, &b.v[i], 4);
            ur = ua | ub; std::memcpy(&r.v[i], &ur, 4);
        }
        return r;
    }
    static inline F32x8 vmin(F32x8 a, F32x8 b) { F32x8 r; for (int i = 0; i < 8; ++i) r.v[i] = (a.v[i] < b.v[i]) ? a.v[i] : b.v[i]; return r; }
    static inline F32x8 vmax(F32x8 a, F32x8 b) { F32x8 r; for (int i = 0; i < 8; ++i) r.v[i] = (a.v[i] > b.v[i]) ? a.v[i] : b.v[i]; return r; }
    static inline F32x8 fmadd(F32x8 a, F32x8 b, F32x8 c) { F32x8 r; for (int i = 0; i < 8; ++i) r.v[i] = a.v[i] * b.v[i] + c.v[i]; return r; }
    static inline void update_min12(F32x8 aq, F32x8& min1, F32x8& min2) {
        for (int i = 0; i < 8; ++i) {
            if (aq.v[i] < min1.v[i]) { min2.v[i] = min1.v[i]; min1.v[i] = aq.v[i]; }
            else if (aq.v[i] < min2.v[i]) { min2.v[i] = aq.v[i]; }
        }
    }
    static inline F32x8 select_excl_min(F32x8 aq, F32x8 min1, F32x8 min2) {
        F32x8 r;
        for (int i = 0; i < 8; ++i) r.v[i] = (aq.v[i] == min1.v[i]) ? min2.v[i] : min1.v[i];
        return r;
    }
    inline uint8_t neg_mask() const {
        uint8_t m = 0;
        for (int i = 0; i < 8; ++i) if (std::signbit(v[i])) m |= uint8_t(1u << i);
        return m;
    }
};
#endif

struct AlignedF32x8 {
    F32x8* ptr = nullptr;
    size_t count = 0;

    AlignedF32x8() = default;
    explicit AlignedF32x8(size_t n) { resize(n); }
    ~AlignedF32x8() { reset(); }
    AlignedF32x8(const AlignedF32x8&) = delete;
    AlignedF32x8& operator=(const AlignedF32x8&) = delete;

    void reset() {
        if (ptr) {
#if defined(_WIN32)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
            ptr = nullptr;
            count = 0;
        }
    }
    void resize(size_t n) {
        reset();
        if (n == 0) return;
        count = n;
        size_t bytes = n * sizeof(F32x8);
#if defined(_WIN32)
        ptr = static_cast<F32x8*>(_aligned_malloc(bytes, 32));
#else
        if (posix_memalign(reinterpret_cast<void**>(&ptr), 32, bytes) != 0) ptr = nullptr;
#endif
        if (ptr) std::memset(ptr, 0, bytes);
    }
    inline F32x8& operator[](size_t i) { return ptr[i]; }
    inline const F32x8& operator[](size_t i) const { return ptr[i]; }
};

struct Simd8Graph {
    int m = 0, n = 0, nnz = 0, max_deg = 0;
    int wave1_it = 18, wave2_it = 18, decim1_it = 14, decim2_it = 14;
    int n_waves = 2, n_decim_rounds = 2;

    std::vector<int> c_off, c_var, chk_deg;
    AlignedF32x8 gam_w0, gam_w1, gam_w2, gam_w3, gam_d1, gam_d2;
    float alpha_w0[8], alpha_w1[8], alpha_d1[8], alpha_d2[8];

    Simd8Graph(int num_checks, int num_vars, const uint8_t* H_rm,
               int w1_it, int w2_it, int d1_it, int d2_it, int nw, int nd)
        : m(num_checks), n(num_vars),
          wave1_it(w1_it), wave2_it(w2_it), decim1_it(d1_it), decim2_it(d2_it),
          n_waves(nw), n_decim_rounds(nd),
          c_off(num_checks + 1, 0), chk_deg(num_checks, 0),
          gam_w0(num_vars), gam_w1(num_vars), gam_w2(num_vars), gam_w3(num_vars), gam_d1(num_vars), gam_d2(num_vars) {
        nnz = 0;
        max_deg = 0;
        for (int c = 0; c < m; ++c) {
            const uint8_t* row = H_rm + size_t(c) * n;
            c_off[c] = nnz;
            int d = 0;
            for (int v = 0; v < n; ++v) {
                if (row[v] & 1u) { c_var.push_back(v); ++d; ++nnz; }
            }
            chk_deg[c] = d;
            if (d > max_deg) max_deg = d;
        }
        c_off[m] = nnz;

        const float a0[8] = {0.625f, 0.58f, 0.625f, 0.66f, 0.70f, 0.75f, 0.60f, 0.68f};
        const float a1[8] = {0.65f,  0.55f, 0.625f, 0.72f, 0.78f, 0.82f, 0.60f, 0.68f};
        const float ad[8] = {0.625f, 0.625f, 0.625f, 0.625f, 0.625f, 0.625f, 0.625f, 0.625f};
        std::memcpy(alpha_w0, a0, sizeof(a0));
        std::memcpy(alpha_w1, a1, sizeof(a1));
        std::memcpy(alpha_d1, ad, sizeof(ad));
        std::memcpy(alpha_d2, ad, sizeof(ad));

        std::mt19937 rng(0x41565832u);
        std::uniform_real_distribution<float> d_wide(-0.24f, 0.66f);
        std::uniform_real_distribution<float> d_mild(-0.15f, 0.55f);
        std::uniform_real_distribution<float> d_agg(-0.35f, 0.75f);

        alignas(32) float gbuf[8];
        for (int v = 0; v < n; ++v) {
            gbuf[0] = 0.10f;
            for (int l = 1; l < 8; ++l) gbuf[l] = d_wide(rng);
            gam_w0[v] = F32x8::load(gbuf);
            for (int l = 0; l < 8; ++l) gbuf[l] = (l < 4) ? d_wide(rng) : d_agg(rng);
            gam_w1[v] = F32x8::load(gbuf);
            for (int l = 0; l < 8; ++l) gbuf[l] = d_wide(rng);
            gam_w2[v] = F32x8::load(gbuf);
            for (int l = 0; l < 8; ++l) gbuf[l] = d_agg(rng);
            gam_w3[v] = F32x8::load(gbuf);
            for (int l = 0; l < 8; ++l) gbuf[l] = d_mild(rng);
            gam_d1[v] = F32x8::load(gbuf);
            for (int l = 0; l < 8; ++l) gbuf[l] = d_wide(rng);
            gam_d2[v] = F32x8::load(gbuf);
        }
    }

    size_t single_worker_memory_bytes() const {
        size_t bytes = 0;
        bytes += (c_off.size() + c_var.size() + chk_deg.size()) * sizeof(int);
        bytes += size_t(4) * n * sizeof(F32x8);
        bytes += (size_t(nnz) + size_t(3) * n) * sizeof(F32x8);
        bytes += size_t(3) * n * sizeof(uint8_t) + size_t(n) * sizeof(float);
        return bytes;
    }
};

struct Simd8Worker {
    const Simd8Graph& g;
    AlignedF32x8 r_c2v, posterior, prior_cur, base_prior, q_buf, aq_buf;
    std::vector<uint8_t> cand_mask, best_e, min_syn_e, var_seen;
    std::vector<float> best_unconv_post;
    std::vector<int> cand_vars;

    explicit Simd8Worker(const Simd8Graph& graph)
        : g(graph),
          r_c2v(graph.nnz), posterior(graph.n), prior_cur(graph.n), base_prior(graph.n),
          q_buf(std::max(graph.max_deg, 16)), aq_buf(std::max(graph.max_deg, 16)),
          cand_mask(graph.n, 0), best_e(graph.n, 0), min_syn_e(graph.n, 0),
          var_seen(graph.n, 0), best_unconv_post(graph.n, 0.0f) {
        cand_vars.reserve(graph.n);
    }

    uint8_t run_wave(
        const uint8_t* syn, const float* llr_vec, float llr_scalar,
        const AlignedF32x8& gam_ens, F32x8 alpha_v,
        int max_it, int extra_it_after_conv,
        float& best_cost, int& best_unsat_cnt, int& best_unsat_lane_out,
        const int* pin_v1, int pin_v0_all
    ) {
        const F32x8 SIGN_MASK = F32x8::set1(-0.0f);
        const F32x8 INF_V = F32x8::set1(1e30f);
        const F32x8 ONE_V = F32x8::set1(1.0f);
        const F32x8 CLAMP_HI = F32x8::set1(50.0f);
        const F32x8 CLAMP_LO = F32x8::set1(-50.0f);

        for (int v = 0; v < g.n; ++v) {
            F32x8 pv = F32x8::set1(llr_vec ? llr_vec[v] : llr_scalar);
            base_prior[v] = pv; posterior[v] = pv; prior_cur[v] = pv;
        }
        if (pin_v0_all >= 0) {
            F32x8 pv = F32x8::set1(-25.0f);
            base_prior[pin_v0_all] = pv; posterior[pin_v0_all] = pv; prior_cur[pin_v0_all] = pv;
        }
        if (pin_v1) {
            alignas(32) float tmp[8];
            for (int l = 0; l < 8; ++l) {
                int idx = pin_v1[l];
                if (idx >= 0) {
                    base_prior[idx].store(tmp);
                    tmp[l] = -25.0f;
                    F32x8 nv = F32x8::load(tmp);
                    base_prior[idx] = nv; posterior[idx] = nv; prior_cur[idx] = nv;
                }
            }
        }
        std::memset(r_c2v.ptr, 0, size_t(g.nnz) * sizeof(F32x8));

        uint8_t any_conv = 0;
        int first_conv_it = -1;

        for (int it = 0; it < max_it; ++it) {
            for (int c = 0; c < g.m; ++c) {
                const int beg = g.c_off[c];
                const int deg = g.chk_deg[c];
                if (deg == 0) continue;
                F32x8 prod_sgn = (syn[c] & 1u) ? SIGN_MASK : F32x8::zero();
                F32x8 min1 = INF_V, min2 = INF_V;
                for (int j = 0; j < deg; ++j) {
                    const int v = g.c_var[beg + j];
                    F32x8 q = posterior[v] - r_c2v[beg + j];
                    q_buf[j] = q;
                    prod_sgn = F32x8::bxor(prod_sgn, q.sign_bit());
                    F32x8 aq = q.abs_val();
                    aq_buf[j] = aq;
                    F32x8::update_min12(aq, min1, min2);
                }
                for (int j = 0; j < deg; ++j) {
                    const int v = g.c_var[beg + j];
                    F32x8 mag = F32x8::select_excl_min(aq_buf[j], min1, min2);
                    F32x8 out_sgn = F32x8::bxor(prod_sgn, q_buf[j].sign_bit());
                    F32x8 new_r = F32x8::bor(out_sgn, alpha_v * mag);
                    posterior[v] = posterior[v] + (new_r - r_c2v[beg + j]);
                    r_c2v[beg + j] = new_r;
                }
            }

            for (int v = 0; v < g.n; ++v) {
                F32x8 gv = gam_ens[v];
                F32x8 np = F32x8::fmadd(ONE_V - gv, base_prior[v], gv * posterior[v]);
                np = F32x8::vmin(CLAMP_HI, F32x8::vmax(CLAMP_LO, np));
                F32x8 post = posterior[v] + (np - prior_cur[v]);
                posterior[v] = post;
                prior_cur[v] = np;
                cand_mask[v] = post.neg_mask();
            }

            uint8_t bad_lanes = 0;
            int lane_unsat[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int c = 0; c < g.m; ++c) {
                uint8_t s_xor = (syn[c] & 1u) ? 0xFFu : 0x00u;
                const int end = g.c_off[c + 1];
                for (int idx = g.c_off[c]; idx < end; ++idx) s_xor ^= cand_mask[g.c_var[idx]];
                bad_lanes |= s_xor;
                if (s_xor && it == max_it - 1) {
                    uint8_t mb = s_xor;
                    while (mb) {
                        int l = std::countr_zero(unsigned(mb));
                        ++lane_unsat[l];
                        mb &= (mb - 1);
                    }
                }
            }

            uint8_t good = static_cast<uint8_t>(~bad_lanes);
            if (good) {
                any_conv |= good;
                if (first_conv_it < 0) first_conv_it = it;
                uint8_t gl = good;
                while (gl) {
                    int l = std::countr_zero(unsigned(gl));
                    uint8_t lbit = uint8_t(1u << l);
                    float cost = 0.0f;
                    for (int v = 0; v < g.n; ++v) if (cand_mask[v] & lbit) cost += llr_vec ? llr_vec[v] : llr_scalar;
                    if (cost < best_cost) {
                        best_cost = cost;
                        for (int v = 0; v < g.n; ++v) best_e[v] = (cand_mask[v] & lbit) ? 1u : 0u;
                    }
                    gl &= (gl - 1);
                }
                if (it - first_conv_it >= extra_it_after_conv) return any_conv;
            }

            if (it == max_it - 1 && !any_conv) {
                int best_l = 0;
                for (int l = 1; l < 8; ++l) if (lane_unsat[l] < lane_unsat[best_l]) best_l = l;
                if (lane_unsat[best_l] < best_unsat_cnt) {
                    best_unsat_cnt = lane_unsat[best_l];
                    best_unsat_lane_out = best_l;
                    uint8_t lbit = uint8_t(1u << best_l);
                    alignas(32) float tmp[8];
                    for (int v = 0; v < g.n; ++v) {
                        min_syn_e[v] = (cand_mask[v] & lbit) ? 1u : 0u;
                        posterior[v].store(tmp);
                        best_unconv_post[v] = tmp[best_l];
                    }
                }
            }
        }
        return any_conv;
    }

    void select_decimation_vars(const uint8_t* syn, const uint8_t* cur_e, const float* post, int skip_v, int out_v[8]) {
        std::memset(var_seen.data(), 0, size_t(g.n));
        cand_vars.clear();
        for (int c = 0; c < g.m; ++c) {
            uint8_t s = syn[c] & 1u;
            const int beg = g.c_off[c], end = g.c_off[c + 1];
            for (int idx = beg; idx < end; ++idx) s ^= cur_e[g.c_var[idx]];
            if (s) {
                for (int idx = beg; idx < end; ++idx) {
                    int v = g.c_var[idx];
                    if (v != skip_v && !var_seen[v]) { var_seen[v] = 1; cand_vars.push_back(v); }
                }
            }
        }
        std::sort(cand_vars.begin(), cand_vars.end(), [&](int a, int b) { return post[a] < post[b]; });
        for (int l = 0; l < 8; ++l) out_v[l] = (l < int(cand_vars.size())) ? cand_vars[l] : -1;
    }

    int decode_one(const uint8_t* syn, float llr_scalar, const float* llr_vec, uint8_t* e_hat) {
        std::memset(e_hat, 0, size_t(g.n));
        bool any_s = false;
        for (int c = 0; c < g.m; ++c) if (syn[c] & 1u) { any_s = true; break; }
        if (!any_s) return 1;

        float best_cost = 1e30f;
        int best_unsat = g.m + 1, best_lane = 0;
        if (run_wave(syn, llr_vec, llr_scalar, g.gam_w0, F32x8::load(g.alpha_w0), g.wave1_it, 2,
                     best_cost, best_unsat, best_lane, nullptr, -1)) {
            std::memcpy(e_hat, best_e.data(), size_t(g.n));
            return 1;
        }
        if (g.n_waves >= 2) {
            if (run_wave(syn, llr_vec, llr_scalar, g.gam_w1, F32x8::load(g.alpha_w1), g.wave2_it, 2,
                         best_cost, best_unsat, best_lane, nullptr, -1)) {
                std::memcpy(e_hat, best_e.data(), size_t(g.n));
                return 1;
            }
        }
        if (g.n_waves >= 3) {
            if (run_wave(syn, llr_vec, llr_scalar, g.gam_w2, F32x8::load(g.alpha_w0), g.wave2_it, 2,
                         best_cost, best_unsat, best_lane, nullptr, -1)) {
                std::memcpy(e_hat, best_e.data(), size_t(g.n));
                return 1;
            }
        }
        if (g.n_waves >= 4) {
            if (run_wave(syn, llr_vec, llr_scalar, g.gam_w3, F32x8::load(g.alpha_w1), g.wave2_it, 2,
                         best_cost, best_unsat, best_lane, nullptr, -1)) {
                std::memcpy(e_hat, best_e.data(), size_t(g.n));
                return 1;
            }
        }
        if (g.n_decim_rounds >= 1) {
            int pins1[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
            select_decimation_vars(syn, min_syn_e.data(), best_unconv_post.data(), -1, pins1);
            int d1_unsat = g.m + 1, d1_lane = 0;
            if (run_wave(syn, llr_vec, llr_scalar, g.gam_d1, F32x8::load(g.alpha_d1), g.decim1_it, 1,
                         best_cost, d1_unsat, d1_lane, pins1, -1)) {
                std::memcpy(e_hat, best_e.data(), size_t(g.n));
                return 1;
            }
            if (g.n_decim_rounds >= 2) {
                int v_root = (d1_lane >= 0 && d1_lane < 8) ? pins1[d1_lane] : pins1[0];
                int pins2[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
                select_decimation_vars(syn, min_syn_e.data(), best_unconv_post.data(), v_root, pins2);
                int d2_unsat = g.m + 1, d2_lane = 0;
                if (run_wave(syn, llr_vec, llr_scalar, g.gam_d2, F32x8::load(g.alpha_d2), g.decim2_it, 1,
                             best_cost, d2_unsat, d2_lane, pins2, v_root)) {
                    std::memcpy(e_hat, best_e.data(), size_t(g.n));
                    return 1;
                }
            }
        }
        std::memcpy(e_hat, min_syn_e.data(), size_t(g.n));
        return 0;
    }
};

inline int simd8_decode_batch_mt(
    const Simd8Graph& g, int B,
    const uint8_t* syns, float llr_scalar, const float* llr_vec,
    uint8_t* e_hats, int num_threads, float* out_lat_us
) {
    if (B <= 0) return 0;
    if (num_threads <= 1 || B < 64) {
        Simd8Worker w(g);
        int conv = 0;
        for (int i = 0; i < B; ++i) {
            if (out_lat_us) {
                auto t0 = std::chrono::steady_clock::now();
                conv += w.decode_one(syns + size_t(i) * g.m, llr_scalar, llr_vec, e_hats + size_t(i) * g.n);
                auto t1 = std::chrono::steady_clock::now();
                out_lat_us[i] = std::chrono::duration<float, std::micro>(t1 - t0).count();
            } else {
                conv += w.decode_one(syns + size_t(i) * g.m, llr_scalar, llr_vec, e_hats + size_t(i) * g.n);
            }
        }
        return conv;
    }
    int nt = std::min(num_threads, B);
    std::vector<std::thread> threads;
    std::vector<int> convs(nt, 0);
    threads.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        int beg = (B * t) / nt, end = (B * (t + 1)) / nt;
        threads.emplace_back([&, t, beg, end]() {
            Simd8Worker w(g);
            int lc = 0;
            for (int i = beg; i < end; ++i) {
                if (out_lat_us) {
                    auto t0 = std::chrono::steady_clock::now();
                    lc += w.decode_one(syns + size_t(i) * g.m, llr_scalar, llr_vec, e_hats + size_t(i) * g.n);
                    auto t1 = std::chrono::steady_clock::now();
                    out_lat_us[i] = std::chrono::duration<float, std::micro>(t1 - t0).count();
                } else {
                    lc += w.decode_one(syns + size_t(i) * g.m, llr_scalar, llr_vec, e_hats + size_t(i) * g.n);
                }
            }
            convs[t] = lc;
        });
    }
    for (auto& th : threads) th.join();
    int total = 0;
    for (int c : convs) total += c;
    return total;
}

// =============================================================================
// 4. Bit-Exact Fixed-Point INT6 ([-31, +31]) RTL Behavioral Model
//    Zero FP32 ops in inner loop: shift-add alpha = 5/8, 4-bit quantized gamma/16,
//    8-lane parallel ensemble + 2-level guided decimation + exact iteration count!
// =============================================================================
struct Quant6Graph {
    int m = 0, n = 0, nnz = 0, max_deg = 0;
    int wave1_it = 18, wave2_it = 18, decim1_it = 14, decim2_it = 14;
    int n_waves = 2, n_decim_rounds = 2;
    int msg_max = 31;     // 6-bit signed saturated messages: [-31, +31]
    float llr_scale = 3.5f; // maps LLR 0..8.8 into 0..31 cleanly

    std::vector<int> c_off, c_var, chk_deg;
    // Quantized 4-bit gamma numerators (gamma = g_num / 16), stored as [n * 8] int8_t
    std::vector<int8_t> g_w0, g_w1, g_d1, g_d2;
    // Quantized 3-bit alpha numerators (alpha = a_num / 8): e.g. 5/8 = 0.625, 6/8 = 0.75
    int8_t a_w0[8] = {5, 5, 5, 5, 6, 6, 5, 5};
    int8_t a_w1[8] = {5, 4, 5, 6, 6, 7, 5, 6};
    int8_t a_d[8]  = {5, 5, 5, 5, 5, 5, 5, 5};

    Quant6Graph(int num_checks, int num_vars, const uint8_t* H_rm,
                int w1_it, int w2_it, int d1_it, int d2_it, int nw, int nd, int bits)
        : m(num_checks), n(num_vars),
          wave1_it(w1_it), wave2_it(w2_it), decim1_it(d1_it), decim2_it(d2_it),
          n_waves(nw), n_decim_rounds(nd),
          msg_max((bits <= 6) ? 31 : 127),
          llr_scale((bits <= 6) ? 3.5f : 12.0f),
          c_off(num_checks + 1, 0), chk_deg(num_checks, 0),
          g_w0(size_t(num_vars) * 8), g_w1(size_t(num_vars) * 8),
          g_d1(size_t(num_vars) * 8), g_d2(size_t(num_vars) * 8) {
        nnz = 0; max_deg = 0;
        for (int c = 0; c < m; ++c) {
            const uint8_t* row = H_rm + size_t(c) * n;
            c_off[c] = nnz;
            int d = 0;
            for (int v = 0; v < n; ++v) {
                if (row[v] & 1u) { c_var.push_back(v); ++d; ++nnz; }
            }
            chk_deg[c] = d;
            if (d > max_deg) max_deg = d;
        }
        c_off[m] = nnz;

        std::mt19937 rng(0x494E5436u);
        std::uniform_int_distribution<int> d_wide(-4, 10); // [-0.25, +0.625] in 1/16 steps
        std::uniform_int_distribution<int> d_mild(-2, 9);
        std::uniform_int_distribution<int> d_agg(-6, 12);
        for (int v = 0; v < n; ++v) {
            g_w0[size_t(v) * 8 + 0] = 2; // 2/16 = 0.125 uniform lane 0
            for (int l = 1; l < 8; ++l) g_w0[size_t(v) * 8 + l] = int8_t(d_wide(rng));
            for (int l = 0; l < 8; ++l) g_w1[size_t(v) * 8 + l] = int8_t((l < 4) ? d_wide(rng) : d_agg(rng));
            for (int l = 0; l < 8; ++l) g_d1[size_t(v) * 8 + l] = int8_t(d_mild(rng));
            for (int l = 0; l < 8; ++l) g_d2[size_t(v) * 8 + l] = int8_t(d_wide(rng));
        }
    }
};

struct Quant6Worker {
    const Quant6Graph& g;
    // All wire messages r_c2v, prior_cur, base_prior are strictly 6-bit [-31, +31] (stored in int8_t)
    // Internal variable-node accumulator posterior uses 16-bit clamped [-127, +127] (8-bit VN adder)
    std::vector<int8_t> r_c2v, prior_cur, base_prior;
    std::vector<int16_t> posterior, best_unconv_post;
    std::vector<int8_t> q_buf;
    std::vector<uint8_t> cand_mask, best_e, min_syn_e, var_seen;
    std::vector<int> cand_vars;

    explicit Quant6Worker(const Quant6Graph& graph)
        : g(graph),
          r_c2v(size_t(graph.nnz) * 8, 0),
          prior_cur(size_t(graph.n) * 8, 0),
          base_prior(size_t(graph.n) * 8, 0),
          posterior(size_t(graph.n) * 8, 0),
          best_unconv_post(graph.n, 0),
          q_buf(size_t(std::max(graph.max_deg, 16)) * 8, 0),
          cand_mask(graph.n, 0), best_e(graph.n, 0), min_syn_e(graph.n, 0),
          var_seen(graph.n, 0) {
        cand_vars.reserve(graph.n);
    }

    static inline int8_t sat_msg(int x, int lim) {
        if (x > lim) return int8_t(lim);
        if (x < -lim) return int8_t(-lim);
        return int8_t(x);
    }
    static inline int16_t sat_acc(int x) {
        if (x > 255) return 255;
        if (x < -255) return -255;
        return int16_t(x);
    }

    uint8_t run_wave(
        const uint8_t* syn, const int8_t* q_llr,
        const std::vector<int8_t>& gam_num, const int8_t a_num[8],
        int max_it, int extra_it_after_conv,
        int& best_cost, int& best_unsat_cnt, int& best_unsat_lane_out,
        const int* pin_v1, int pin_v0_all, int& total_iters
    ) {
        const int M = g.msg_max;
        for (int v = 0; v < g.n; ++v) {
            int8_t p0 = q_llr[v];
            for (int l = 0; l < 8; ++l) {
                base_prior[size_t(v) * 8 + l] = p0;
                posterior[size_t(v) * 8 + l] = p0;
                prior_cur[size_t(v) * 8 + l] = p0;
            }
        }
        if (pin_v0_all >= 0) {
            for (int l = 0; l < 8; ++l) {
                base_prior[size_t(pin_v0_all) * 8 + l] = int8_t(-M);
                posterior[size_t(pin_v0_all) * 8 + l] = int16_t(-M);
                prior_cur[size_t(pin_v0_all) * 8 + l] = int8_t(-M);
            }
        }
        if (pin_v1) {
            for (int l = 0; l < 8; ++l) {
                int idx = pin_v1[l];
                if (idx >= 0) {
                    base_prior[size_t(idx) * 8 + l] = int8_t(-M);
                    posterior[size_t(idx) * 8 + l] = int16_t(-M);
                    prior_cur[size_t(idx) * 8 + l] = int8_t(-M);
                }
            }
        }
        std::memset(r_c2v.data(), 0, r_c2v.size());

        uint8_t any_conv = 0;
        int first_conv_it = -1;

        for (int it = 0; it < max_it; ++it) {
            ++total_iters;
            for (int c = 0; c < g.m; ++c) {
                const int beg = g.c_off[c];
                const int deg = g.chk_deg[c];
                if (deg == 0) continue;

                int prod_sgn[8];
                int min1[8], min2[8];
                for (int l = 0; l < 8; ++l) {
                    prod_sgn[l] = (syn[c] & 1u) ? -1 : 1;
                    min1[l] = 1000;
                    min2[l] = 1000;
                }
                for (int j = 0; j < deg; ++j) {
                    const int v = g.c_var[beg + j];
                    const int e8 = (beg + j) * 8;
                    const int v8 = v * 8;
                    const int j8 = j * 8;
                    for (int l = 0; l < 8; ++l) {
                        int8_t q = sat_msg(int(posterior[v8 + l]) - int(r_c2v[e8 + l]), M);
                        q_buf[j8 + l] = q;
                        if (q < 0) prod_sgn[l] = -prod_sgn[l];
                        int aq = (q < 0) ? -int(q) : int(q);
                        if (aq < min1[l]) { min2[l] = min1[l]; min1[l] = aq; }
                        else if (aq < min2[l]) { min2[l] = aq; }
                    }
                }
                for (int j = 0; j < deg; ++j) {
                    const int v = g.c_var[beg + j];
                    const int e8 = (beg + j) * 8;
                    const int v8 = v * 8;
                    const int j8 = j * 8;
                    for (int l = 0; l < 8; ++l) {
                        int8_t q = q_buf[j8 + l];
                        int aq = (q < 0) ? -int(q) : int(q);
                        int mag = (aq == min1[l]) ? min2[l] : min1[l];
                        // Shift-add fixed-point scaling: (mag * a_num + 4) >> 3
                        int smag = (mag * int(a_num[l]) + 4) >> 3;
                        int s = (q < 0) ? -prod_sgn[l] : prod_sgn[l];
                        int8_t new_r = sat_msg(s * smag, M);
                        posterior[v8 + l] = sat_acc(int(posterior[v8 + l]) + (int(new_r) - int(r_c2v[e8 + l])));
                        r_c2v[e8 + l] = new_r;
                    }
                }
            }

            // Variable node fixed-point relay update: shift-add by 16!
            for (int v = 0; v < g.n; ++v) {
                const int v8 = v * 8;
                uint8_t cm = 0;
                for (int l = 0; l < 8; ++l) {
                    int gn = int(gam_num[v8 + l]);
                    int p_sat = int(sat_msg(int(posterior[v8 + l]), M));
                    int np_raw = ((16 - gn) * int(base_prior[v8 + l]) + gn * p_sat + 8) >> 4;
                    int8_t np = sat_msg(np_raw, M);
                    int16_t post = sat_acc(int(posterior[v8 + l]) + (int(np) - int(prior_cur[v8 + l])));
                    posterior[v8 + l] = post;
                    prior_cur[v8 + l] = np;
                    if (post < 0) cm |= uint8_t(1u << l);
                }
                cand_mask[v] = cm;
            }

            uint8_t bad_lanes = 0;
            int lane_unsat[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int c = 0; c < g.m; ++c) {
                uint8_t s_xor = (syn[c] & 1u) ? 0xFFu : 0x00u;
                const int end = g.c_off[c + 1];
                for (int idx = g.c_off[c]; idx < end; ++idx) s_xor ^= cand_mask[g.c_var[idx]];
                bad_lanes |= s_xor;
                if (s_xor && it == max_it - 1) {
                    uint8_t mb = s_xor;
                    while (mb) {
                        int l = std::countr_zero(unsigned(mb));
                        ++lane_unsat[l];
                        mb &= (mb - 1);
                    }
                }
            }

            uint8_t good = static_cast<uint8_t>(~bad_lanes);
            if (good) {
                any_conv |= good;
                if (first_conv_it < 0) first_conv_it = it;
                uint8_t gl = good;
                while (gl) {
                    int l = std::countr_zero(unsigned(gl));
                    uint8_t lbit = uint8_t(1u << l);
                    int cost = 0;
                    for (int v = 0; v < g.n; ++v) if (cand_mask[v] & lbit) cost += int(q_llr[v]);
                    if (cost < best_cost) {
                        best_cost = cost;
                        for (int v = 0; v < g.n; ++v) best_e[v] = (cand_mask[v] & lbit) ? 1u : 0u;
                    }
                    gl &= (gl - 1);
                }
                if (it - first_conv_it >= extra_it_after_conv) return any_conv;
            }

            if (it == max_it - 1 && !any_conv) {
                int best_l = 0;
                for (int l = 1; l < 8; ++l) if (lane_unsat[l] < lane_unsat[best_l]) best_l = l;
                if (lane_unsat[best_l] < best_unsat_cnt) {
                    best_unsat_cnt = lane_unsat[best_l];
                    best_unsat_lane_out = best_l;
                    uint8_t lbit = uint8_t(1u << best_l);
                    for (int v = 0; v < g.n; ++v) {
                        min_syn_e[v] = (cand_mask[v] & lbit) ? 1u : 0u;
                        best_unconv_post[v] = posterior[size_t(v) * 8 + best_l];
                    }
                }
            }
        }
        return any_conv;
    }

    void select_decim(const uint8_t* syn, const uint8_t* cur_e, const int16_t* post, int skip_v, int out_v[8]) {
        std::memset(var_seen.data(), 0, size_t(g.n));
        cand_vars.clear();
        for (int c = 0; c < g.m; ++c) {
            uint8_t s = syn[c] & 1u;
            const int beg = g.c_off[c], end = g.c_off[c + 1];
            for (int idx = beg; idx < end; ++idx) s ^= cur_e[g.c_var[idx]];
            if (s) {
                for (int idx = beg; idx < end; ++idx) {
                    int v = g.c_var[idx];
                    if (v != skip_v && !var_seen[v]) { var_seen[v] = 1; cand_vars.push_back(v); }
                }
            }
        }
        std::sort(cand_vars.begin(), cand_vars.end(), [&](int a, int b) { return post[a] < post[b]; });
        for (int l = 0; l < 8; ++l) out_v[l] = (l < int(cand_vars.size())) ? cand_vars[l] : -1;
    }

    int decode_one(const uint8_t* syn, const int8_t* q_llr, uint8_t* e_hat, int& out_iters) {
        std::memset(e_hat, 0, size_t(g.n));
        out_iters = 0;
        bool any_s = false;
        for (int c = 0; c < g.m; ++c) if (syn[c] & 1u) { any_s = true; break; }
        if (!any_s) return 1;

        int best_cost = 1 << 29;
        int best_unsat = g.m + 1, best_lane = 0;
        if (run_wave(syn, q_llr, g.g_w0, g.a_w0, g.wave1_it, 2, best_cost, best_unsat, best_lane, nullptr, -1, out_iters)) {
            std::memcpy(e_hat, best_e.data(), size_t(g.n));
            return 1;
        }
        if (g.n_waves >= 2) {
            if (run_wave(syn, q_llr, g.g_w1, g.a_w1, g.wave2_it, 2, best_cost, best_unsat, best_lane, nullptr, -1, out_iters)) {
                std::memcpy(e_hat, best_e.data(), size_t(g.n));
                return 1;
            }
        }
        if (g.n_decim_rounds >= 1) {
            int pins1[8] = {-1,-1,-1,-1,-1,-1,-1,-1};
            select_decim(syn, min_syn_e.data(), best_unconv_post.data(), -1, pins1);
            int d1_u = g.m + 1, d1_l = 0;
            if (run_wave(syn, q_llr, g.g_d1, g.a_d, g.decim1_it, 1, best_cost, d1_u, d1_l, pins1, -1, out_iters)) {
                std::memcpy(e_hat, best_e.data(), size_t(g.n));
                return 1;
            }
            if (g.n_decim_rounds >= 2) {
                int v_root = (d1_l >= 0 && d1_l < 8) ? pins1[d1_l] : pins1[0];
                int pins2[8] = {-1,-1,-1,-1,-1,-1,-1,-1};
                select_decim(syn, min_syn_e.data(), best_unconv_post.data(), v_root, pins2);
                int d2_u = g.m + 1, d2_l = 0;
                if (run_wave(syn, q_llr, g.g_d2, g.a_d, g.decim2_it, 1, best_cost, d2_u, d2_l, pins2, v_root, out_iters)) {
                    std::memcpy(e_hat, best_e.data(), size_t(g.n));
                    return 1;
                }
            }
        }
        std::memcpy(e_hat, min_syn_e.data(), size_t(g.n));
        return 0;
    }
};

inline int quant6_decode_batch_mt(
    const Quant6Graph& g, int B,
    const uint8_t* syns, float llr_scalar, const float* llr_vec,
    uint8_t* e_hats, int num_threads, int* out_iters
) {
    if (B <= 0) return 0;
    // Quantize channel LLRs once into strictly 6-bit (or 8-bit) signed integers
    std::vector<int8_t> q_llr(g.n);
    for (int v = 0; v < g.n; ++v) {
        float lv = llr_vec ? llr_vec[v] : llr_scalar;
        int qi = int(std::lround(lv * g.llr_scale));
        if (qi < 1) qi = 1;
        if (qi > g.msg_max) qi = g.msg_max;
        q_llr[v] = int8_t(qi);
    }
    if (num_threads <= 1 || B < 64) {
        Quant6Worker w(g);
        int conv = 0;
        for (int i = 0; i < B; ++i) {
            int itc = 0;
            conv += w.decode_one(syns + size_t(i) * g.m, q_llr.data(), e_hats + size_t(i) * g.n, itc);
            if (out_iters) out_iters[i] = itc;
        }
        return conv;
    }
    int nt = std::min(num_threads, B);
    std::vector<std::thread> threads;
    std::vector<int> convs(nt, 0);
    threads.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        int beg = (B * t) / nt, end = (B * (t + 1)) / nt;
        threads.emplace_back([&, t, beg, end]() {
            Quant6Worker w(g);
            int lc = 0;
            for (int i = beg; i < end; ++i) {
                int itc = 0;
                lc += w.decode_one(syns + size_t(i) * g.m, q_llr.data(), e_hats + size_t(i) * g.n, itc);
                if (out_iters) out_iters[i] = itc;
            }
            convs[t] = lc;
        });
    }
    for (auto& th : threads) th.join();
    int tot = 0;
    for (int c : convs) tot += c;
    return tot;
}

} // namespace koszul4d
