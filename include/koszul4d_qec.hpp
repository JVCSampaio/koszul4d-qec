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
#include <cstring>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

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

} // namespace koszul4d
