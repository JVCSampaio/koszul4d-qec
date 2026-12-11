"""
Exact algebraic constructors and GF(2) verification routines for:
  1. 4D Multivariate Koszul qLDPC codes K(A_0, A_1, A_2, A_3) over Z_l x Z_m
     - 4D-Koszul [[144, 12, 8]] over Z_24      (4-cycles = 0, w_chk <= 8, avg 7.50)
     - 4D-Koszul [[126, 12, 7]] over Z_21      (4-cycles = 0, w_chk <= 8, avg 7.50)
     - 4D-Koszul [[90,  12, 8]] over Z_15      (w_chk <= 9, k d^2 / n = 8.53)
     - 4D-Koszul [[108, 12, 8]] over Z_3 x Z_6 (w_chk <= 9, k d^2 / n = 7.11)
  2. 4D Abelian Cubical Single-Shot Baselines (weight-6):
     - Microsoft Quantum / Lin-Pryadko 4D Hadamard Lattice [[96, 6, 8]] (arXiv:2506.15130)
     - 4D Cyclic Quotients [[66, 6, 6]], [[90, 6, 7]], [[96, 6, 8]]
  3. IBM Bivariate Bicycle (Bravyi et al., Nature 2024) Baselines:
     - IBM Gross [[144, 12, 12]] over Z_12 x Z_6
     - IBM BB    [[72,  12, 6]]  over Z_6 x Z_6
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

PLANES = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
PLANE_IDX = {p: i for i, p in enumerate(PLANES)}


# -----------------------------------------------------------------------------
# Fast GF(2) Linear Algebra & Graph Diagnostics
# -----------------------------------------------------------------------------
def rank_mod2(M: np.ndarray) -> int:
    A = M.copy().astype(np.uint8) & 1
    rows, cols = A.shape
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        nz = np.nonzero(A[r:, c])[0]
        if nz.size == 0:
            continue
        p = r + int(nz[0])
        if p != r:
            A[[r, p]] = A[[p, r]]
        mask = A[r + 1 :, c] == 1
        if np.any(mask):
            A[r + 1 :][mask] ^= A[r]
        r += 1
    return r


def independent_rows(H: np.ndarray) -> np.ndarray:
    """Single-pass GF(2) RREF on H^T returning a full-row-rank subset of rows of H."""
    A = H.T.copy().astype(np.uint8) & 1
    rows, cols = A.shape
    keep: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        nz = np.nonzero(A[r:, c])[0]
        if nz.size == 0:
            continue
        p = r + int(nz[0])
        if p != r:
            A[[r, p]] = A[[p, r]]
        mask = A[r + 1 :, c] == 1
        if np.any(mask):
            A[r + 1 :][mask] ^= A[r]
        keep.append(c)
        r += 1
    return H[keep].copy()


def extract_logical_basis(H_same: np.ndarray, H_dual: np.ndarray) -> np.ndarray:
    """Single-pass GF(2) logical basis extractor: returns k rows in ker(H_dual) \\ rowspace(H_same)."""
    A = H_dual.copy().astype(np.uint8) & 1
    rows, cols = A.shape
    pivs: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        nz = np.nonzero(A[r:, c])[0]
        if nz.size == 0:
            continue
        p = r + int(nz[0])
        if p != r:
            A[[r, p]] = A[[p, r]]
        mask = A[:, c] == 1
        mask[r] = False
        if np.any(mask):
            A[mask] ^= A[r]
        pivs.append(c)
        r += 1
    pset = set(pivs)
    free = [c for c in range(cols) if c not in pset]
    ker = np.zeros((len(free), cols), dtype=np.uint8)
    for i, fc in enumerate(free):
        ker[i, fc] = 1
        for pi, pc in enumerate(pivs):
            if A[pi, fc]:
                ker[i, pc] = 1

    B = H_same.copy().astype(np.uint8) & 1
    br, bc = B.shape
    bpivs: list[tuple[int, int]] = []
    r = 0
    for c in range(bc):
        if r >= br:
            break
        nz = np.nonzero(B[r:, c])[0]
        if nz.size == 0:
            continue
        p = r + int(nz[0])
        if p != r:
            B[[r, p]] = B[[p, r]]
        mask = B[r + 1 :, c] == 1
        if np.any(mask):
            B[r + 1 :][mask] ^= B[r]
        bpivs.append((r, c))
        r += 1

    echelon = {c: B[ri].copy() for ri, c in bpivs}
    logs: list[np.ndarray] = []
    for vec in ker:
        v = vec.copy()
        while True:
            nz = np.nonzero(v)[0]
            if nz.size == 0:
                break
            lead = int(nz[0])
            if lead in echelon:
                v ^= echelon[lead]
            else:
                echelon[lead] = v
                logs.append(vec.copy())
                break
    return np.array(logs, dtype=np.uint8)


def count_4cycles(H: np.ndarray) -> int:
    """Exact number of 4-cycles in the bipartite Tanner graph of H."""
    G = H.astype(np.int32) @ H.T.astype(np.int32)
    iu = np.triu_indices(G.shape[0], k=1)
    v = G[iu]
    return int(np.sum(v * (v - 1) // 2))


def connected_components_tanner(H: np.ndarray) -> int:
    """Exact number of connected components of the bipartite Tanner graph of H."""
    m, n = H.shape
    vis_q = [False] * n
    vis_c = [False] * m
    adj_q = [np.nonzero(H[:, q])[0].tolist() for q in range(n)]
    adj_c = [np.nonzero(H[c, :])[0].tolist() for c in range(m)]
    comps = 0
    for q0 in range(n):
        if vis_q[q0]:
            continue
        comps += 1
        dq = deque([(0, q0)])
        vis_q[q0] = True
        while dq:
            tp, u = dq.popleft()
            if tp == 0:
                for c in adj_q[u]:
                    if not vis_c[c]:
                        vis_c[c] = True
                        dq.append((1, c))
            else:
                for q in adj_c[u]:
                    if not vis_q[q]:
                        vis_q[q] = True
                        dq.append((0, q))
    return comps


def audit_hodge_fold_cz(N: int, l: int, m: int, Hx: np.ndarray, Hz: np.ndarray) -> dict:
    """
    Audit the exact Depth-1 Hodge-duality involution pi on 4D Koszul codes:
      plane p in {0..5} <-> complement plane (5 - p)
      group element u = (x, y) in Z_l x Z_m <-> -u = (-x mod l, -y mod m)
    Verifies:
      1. Exact X <-> Z duality: H_Z = H_X * P_pi (up to row permutation)
      2. Fold-CZ sign-fixability (even overlap of every X-check with its pi-image)
      3. Symplectic logical bilinear form rank B_H(i, j) = (L_X[i] * P_pi * L_X[j]^T) mod 2
    """
    n = 6 * N
    perm = np.zeros(n, dtype=np.int32)
    for p in range(6):
        p_dual = 5 - p
        for u in range(N):
            ux, uy = divmod(u, m)
            u_neg = ((-ux) % l) * m + ((-uy) % m)
            perm[p * N + u] = p_dual * N + u_neg

    assert np.all(perm[perm] == np.arange(n)), "Hodge map is not an involution!"
    fixed_pts = int(np.sum(perm == np.arange(n)))

    # Check exact row-set equality between Hx[:, perm] and Hz
    hx_rows = {tuple(row.tolist()) for row in Hx[:, perm]}
    hz_rows = {tuple(row.tolist()) for row in Hz}
    exact_xz_dual = hx_rows == hz_rows

    # Check fold-CZ stabilizer preservation: every X-check has even overlap with its pi-image
    overlaps = np.sum(Hx & Hx[:, perm], axis=1) % 2
    sign_fixable = bool(np.all(overlaps == 0))

    # Logical bilinear form B_H on L_X
    Hx_i = independent_rows(Hx)
    Lx = extract_logical_basis(Hx_i, Hz)
    B_H = (Lx @ Lx[:, perm].T) & 1
    bh_rank = rank_mod2(B_H)
    return {
        "exact_xz_dual": exact_xz_dual,
        "fixed_points": fixed_pts,
        "fold_cz_sign_fixable": sign_fixable,
        "logical_bilinear_rank": bh_rank,
        "k": int(Lx.shape[0]),
    }


# -----------------------------------------------------------------------------
# 1. 4D Multivariate Koszul Complex Family
# -----------------------------------------------------------------------------
@dataclass
class Koszul4DCode:
    name: str
    group_name: str
    l: int
    m: int
    N: int
    polys: list[tuple[int, ...]]
    Hx: np.ndarray
    Hz: np.ndarray
    Mx: np.ndarray
    Mz: np.ndarray
    n: int
    k: int
    orbit_reps: list[int]


def group_circ_mats(l: int, m: int) -> list[np.ndarray]:
    """Return all N = l * m shift matrices of the Abelian group Z_l x Z_m."""
    N = l * m
    mats: list[np.ndarray] = []
    for dx in range(l):
        for dy in range(m):
            M = np.zeros((N, N), dtype=np.uint8)
            for x in range(l):
                for y in range(m):
                    u = x * m + y
                    v = ((x + dx) % l) * m + ((y + dy) % m)
                    M[v, u] = 1
            mats.append(M)
    return mats


def build_4d_koszul_matrices(N: int, mats: list[np.ndarray]):
    """
    Construct the exact 4D Koszul chain complex K(A0, A1, A2, A3):
      C4 (N) --d4--> C3 (4N) --d3--> C2 (6N) --d2--> C1 (4N) --d1--> C0 (N)
      Mx = d1 (N x 4N), Hx = d2 (4N x 6N), Hz = d3^T (4N x 6N), Mz = d4^T (N x 4N)
    """
    A0, A1, A2, A3 = mats
    Z = np.zeros((N, N), dtype=np.uint8)

    Mx = np.hstack([A0, A1, A2, A3])
    Hx = np.block([
        [A1, A2, A3, Z,  Z,  Z ],
        [A0, Z,  Z,  A2, A3, Z ],
        [Z,  A0, Z,  A1, Z,  A3],
        [Z,  Z,  A0, Z,  A1, A2],
    ])
    d3 = np.block([
        [A2, A3, Z,  Z ],
        [A1, Z,  A3, Z ],
        [Z,  A1, A2, Z ],
        [A0, Z,  Z,  A3],
        [Z,  A0, Z,  A2],
        [Z,  Z,  A0, A1],
    ])
    Hz = d3.T.copy()
    Mz = np.hstack([A3.T, A2.T, A1.T, A0.T])

    assert np.all(((Hx @ Hz.T) & 1) == 0), "Koszul CSS orthogonality failed!"
    assert np.all(((Mx @ Hx) & 1) == 0), "Koszul X metacheck identity failed!"
    assert np.all(((Mz @ Hz) & 1) == 0), "Koszul Z metacheck identity failed!"
    return Hx, Hz, Mx, Mz


def build_4d_koszul(name: str, group_name: str, l: int, m: int, polys: list[tuple[int, ...]]) -> Koszul4DCode:
    N = l * m
    S = group_circ_mats(l, m)
    mats = []
    for pe in polys:
        M = np.zeros((N, N), dtype=np.uint8)
        for e in pe:
            M ^= S[e]
        mats.append(M)
    Hx, Hz, Mx, Mz = build_4d_koszul_matrices(N, mats)
    n = 6 * N
    k = n - rank_mod2(Hx) - rank_mod2(Hz)
    return Koszul4DCode(
        name=name,
        group_name=group_name,
        l=l,
        m=m,
        N=N,
        polys=list(polys),
        Hx=Hx,
        Hz=Hz,
        Mx=Mx,
        Mz=Mz,
        n=n,
        k=k,
        orbit_reps=[p * N for p in range(6)],
    )


def build_4d_koszul_216_12_12() -> Koszul4DCode:
    """4D-Koszul [[216, 12, d]], d in [8,12] over Z_36: 4-cycles = 0, w_chk in {7, 8} (avg 7.50), meta_rk = 34/36."""
    return build_4d_koszul(
        name="4D-Koszul [[216,12,d]], d in [8,12]",
        group_name="Z_36",
        l=36,
        m=1,
        polys=[(0, 34, 29), (0, 10, 14), (0, 27), (0, 15)],
    )


def build_4d_koszul_180_12_10() -> Koszul4DCode:
    """4D-Koszul [[180, 12, d]], d in [8,10] over Z_30: 4-cycles = 0, w_chk in {7, 8} (avg 7.50), meta_rk = 28/30."""
    return build_4d_koszul(
        name="4D-Koszul [[180,12,d]], d in [8,10]",
        group_name="Z_30",
        l=30,
        m=1,
        polys=[(0, 16, 5), (0, 7, 8), (0, 18), (0, 3)],
    )


def build_4d_koszul_144_12_8() -> Koszul4DCode:
    """Crown-jewel 4D-Koszul [[144, 12, 8]] over Z_24: 4-cycles = 0, w_chk in {7, 8} (avg 7.50)."""
    return build_4d_koszul(
        name="4D-Koszul [[144,12,8]]",
        group_name="Z_24",
        l=24,
        m=1,
        polys=[(0, 16, 2), (0, 19, 23), (0, 3), (0, 15)],
    )


def build_4d_koszul_126_12_7() -> Koszul4DCode:
    """4D-Koszul [[126, 12, 7]] over Z_21: 4-cycles = 0, w_chk in {7, 8} (avg 7.50)."""
    return build_4d_koszul(
        name="4D-Koszul [[126,12,7]]",
        group_name="Z_21",
        l=21,
        m=1,
        polys=[(0, 19, 11), (0, 1, 17), (0, 15), (0, 18)],
    )


def build_4d_koszul_90_12_8() -> Koszul4DCode:
    """4D-Koszul [[90, 12, 8]] over Z_15: w_chk in {8, 9} (avg 8.25), k d^2 / n = 8.53."""
    return build_4d_koszul(
        name="4D-Koszul [[90,12,8]]",
        group_name="Z_15",
        l=15,
        m=1,
        polys=[(0, 13, 14), (0, 8, 10), (0, 4, 11), (0, 12)],
    )


def build_4d_koszul_108_12_8() -> Koszul4DCode:
    """4D-Koszul [[108, 12, 8]] over Z_3 x Z_6: w_chk in {8, 9} (avg 8.25)."""
    return build_4d_koszul(
        name="4D-Koszul [[108,12,8]]",
        group_name="Z_3 x Z_6",
        l=3,
        m=6,
        polys=[(0, 12, 14), (0, 5, 14), (0, 2, 9), (0, 11)],
    )


# -----------------------------------------------------------------------------
# 2. 4D Cubical Weight-6 Single-Shot Baselines (Microsoft Hadamard & Cyclic)
# -----------------------------------------------------------------------------
@dataclass
class Cubical4DCode:
    name: str
    N: int
    step_fns: list[Callable[[int], int]]
    inv_step_fns: list[Callable[[int], int]]
    Hx: np.ndarray
    Hz: np.ndarray
    Mx: np.ndarray
    Mz: np.ndarray
    n: int
    k: int
    orbit_reps: list[int]


def _build_4d_cubical(name: str, N: int, step_fns: list, inv_step_fns: list) -> Cubical4DCode:
    n_q = 6 * N
    m_c = 4 * N
    Hx = np.zeros((m_c, n_q), dtype=np.uint8)
    Hz = np.zeros((m_c, n_q), dtype=np.uint8)
    Mx = np.zeros((N, m_c), dtype=np.uint8)
    Mz = np.zeros((N, m_c), dtype=np.uint8)

    for a in range(4):
        others = [x for x in range(4) if x != a]
        for u in range(N):
            row = a * N + u
            for b in others:
                pi = PLANE_IDX[(a, b) if a < b else (b, a)]
                Hx[row, pi * N + u] ^= 1
                Hx[row, pi * N + inv_step_fns[b](u)] ^= 1
            Mx[u, row] ^= 1
            Mx[step_fns[a](u), row] ^= 1

    for d in range(4):
        others = [x for x in range(4) if x != d]
        for u in range(N):
            row = d * N + u
            for a in others:
                rem = tuple(sorted(x for x in range(4) if x != d and x != a))
                pi = PLANE_IDX[rem]
                Hz[row, pi * N + u] ^= 1
                Hz[row, pi * N + step_fns[a](u)] ^= 1
            Mz[u, row] ^= 1
            Mz[inv_step_fns[d](u), row] ^= 1

    assert np.all(((Hx @ Hz.T) & 1) == 0)
    assert np.all(((Mx @ Hx) & 1) == 0)
    assert np.all(((Mz @ Hz) & 1) == 0)
    k = n_q - rank_mod2(Hx) - rank_mod2(Hz)
    return Cubical4DCode(
        name=name,
        N=N,
        step_fns=step_fns,
        inv_step_fns=inv_step_fns,
        Hx=Hx,
        Hz=Hz,
        Mx=Mx,
        Mz=Mz,
        n=n_q,
        k=k,
        orbit_reps=[p * N for p in range(6)],
    )


def build_ms_4d_hadamard_96_6_8() -> Cubical4DCode:
    """
    Microsoft Quantum (Aasen, Hastings, Kliuchnikov, Svore et al., arXiv:2506.15130)
    & Lin-Lim-Kovalev-Pryadko 4D Hadamard Lattice [[96, 6, 8]]: Z^4 / Lambda_H (|G| = 16).
    """
    H4 = np.array(
        [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]],
        dtype=np.int64,
    )
    e_imgs = [tuple((np.eye(4, dtype=np.int64)[d] @ H4) % 4) for d in range(4)]
    cosets: dict[tuple[int, ...], int] = {(0, 0, 0, 0): 0}
    queue = [(0, 0, 0, 0)]
    while queue:
        cur = queue.pop(0)
        for st in e_imgs:
            nxt = tuple((cur[i] + st[i]) % 4 for i in range(4))
            if nxt not in cosets:
                cosets[nxt] = len(cosets)
                queue.append(nxt)
    assert len(cosets) == 16
    idx_to_coset = {idx: c for c, idx in cosets.items()}
    fwd_tbls, bwd_tbls = [], []
    for d in range(4):
        st = e_imgs[d]
        fwd_tbls.append([cosets[tuple((idx_to_coset[u][i] + st[i]) % 4 for i in range(4))] for u in range(16)])
        bwd_tbls.append([cosets[tuple((idx_to_coset[u][i] - st[i]) % 4 for i in range(4))] for u in range(16)])
    step_fns = [lambda u, tbl=tbl: tbl[u] for tbl in fwd_tbls]
    inv_fns = [lambda u, tbl=tbl: tbl[u] for tbl in bwd_tbls]
    return _build_4d_cubical("MS 4D-Hadamard [[96,6,8]]", 16, step_fns, inv_fns)


def build_4d_cyclic_66_6_6() -> Cubical4DCode:
    """4D Cyclic Quotient [[66, 6, 6]] over Z_11, shifts (1, 2, 3, 4)."""
    shifts = (1, 2, 3, 4)
    return _build_4d_cubical(
        "4D-Cyclic [[66,6,6]]",
        11,
        [lambda u, s=s: (u + s) % 11 for s in shifts],
        [lambda u, s=s: (u - s) % 11 for s in shifts],
    )


def build_4d_cyclic_90_6_7() -> Cubical4DCode:
    """4D Cyclic Quotient [[90, 6, 7]] over Z_15, shifts (1, 2, 4, 7)."""
    shifts = (1, 2, 4, 7)
    return _build_4d_cubical(
        "4D-Cyclic [[90,6,7]]",
        15,
        [lambda u, s=s: (u + s) % 15 for s in shifts],
        [lambda u, s=s: (u - s) % 15 for s in shifts],
    )


# -----------------------------------------------------------------------------
# 3. IBM Bivariate Bicycle Baselines (Bravyi et al., Nature 2024)
# -----------------------------------------------------------------------------
@dataclass
class BivariateBicycleCode:
    name: str
    l: int
    m: int
    N: int
    a_terms: list[tuple[int, int]]  # (dx, dy) for A = A1 + A2 + A3
    b_terms: list[tuple[int, int]]  # (dx, dy) for B = B1 + B2 + B3
    Hx: np.ndarray
    Hz: np.ndarray
    n: int
    k: int
    orbit_reps: list[int]


def _build_bb(name: str, l: int, m: int, a_terms: list[tuple[int, int]], b_terms: list[tuple[int, int]]) -> BivariateBicycleCode:
    N = l * m
    def sh(dx: int, dy: int) -> np.ndarray:
        M = np.zeros((N, N), dtype=np.uint8)
        for x in range(l):
            for y in range(m):
                u = x * m + y
                v = ((x + dx) % l) * m + ((y + dy) % m)
                M[u, v] = 1  # A[u, u + shift] = 1
        return M

    A = np.zeros((N, N), dtype=np.uint8)
    for dx, dy in a_terms:
        A ^= sh(dx, dy)
    B = np.zeros((N, N), dtype=np.uint8)
    for dx, dy in b_terms:
        B ^= sh(dx, dy)

    Hx = np.hstack([A, B])
    Hz = np.hstack([B.T, A.T])
    assert np.all(((Hx @ Hz.T) & 1) == 0), "BB CSS orthogonality failed!"
    n = 2 * N
    k = n - rank_mod2(Hx) - rank_mod2(Hz)
    return BivariateBicycleCode(
        name=name,
        l=l,
        m=m,
        N=N,
        a_terms=list(a_terms),
        b_terms=list(b_terms),
        Hx=Hx,
        Hz=Hz,
        n=n,
        k=k,
        orbit_reps=[0, N],
    )


def build_ibm_gross_144_12_12() -> BivariateBicycleCode:
    """
    IBM Gross Code [[144, 12, 12]] (Bravyi et al., Nature 2024):
      Z_12 x Z_6, A = x^3 + y + y^2, B = y^3 + x + x^2.
      Same n = 144 and k = 12 as 4D-Koszul [[144, 12, 8]], using bivariate bicycle checks.
    """
    return _build_bb(
        name="IBM Gross [[144,12,12]]",
        l=12,
        m=6,
        a_terms=[(3, 0), (0, 1), (0, 2)],
        b_terms=[(0, 3), (1, 0), (2, 0)],
    )


def build_ibm_bb_72_12_6() -> BivariateBicycleCode:
    """
    IBM Bivariate Bicycle [[72, 12, 6]] (Bravyi et al., Nature 2024):
      Z_6 x Z_6, A = x^3 + y + y^2, B = y^3 + x + x^2.
    """
    return _build_bb(
        name="IBM BB [[72,12,6]]",
        l=6,
        m=6,
        a_terms=[(3, 0), (0, 1), (0, 2)],
        b_terms=[(0, 3), (1, 0), (2, 0)],
    )
