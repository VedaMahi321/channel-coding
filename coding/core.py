"""Channel coding from first principles: Hamming(7,4), a rate-1/2 convolutional code
with hard and soft Viterbi decoding, and a regular LDPC code with sum-product decoding.
BPSK mapping: bit 0 -> +1, bit 1 -> -1. Channel LLR = 2 y / sigma^2."""
import numpy as np
from math import comb, erfc, sqrt

def qfunc(x):
    return 0.5 * erfc(x / sqrt(2.0))

# ---------------- Hamming (7,4) ----------------
G_H = np.array([[1,0,0,0,1,1,0],
                [0,1,0,0,1,0,1],
                [0,0,1,0,0,1,1],
                [0,0,0,1,1,1,1]], dtype=np.uint8)
H_H = np.array([[1,1,0,1,1,0,0],
                [1,0,1,1,0,1,0],
                [0,1,1,1,0,0,1]], dtype=np.uint8)

def hamming_encode(u):
    return (u.reshape(-1, 4) @ G_H % 2).astype(np.uint8).ravel()

def hamming_decode(r):
    r = r.reshape(-1, 7).copy()
    s = r @ H_H.T % 2
    cols = {tuple(H_H[:, j]): j for j in range(7)}
    for i, syn in enumerate(s):
        if syn.any():
            r[i, cols[tuple(syn)]] ^= 1
    return r[:, :4].ravel()

def hamming_block_error_exact(p):
    """Block decodes correctly iff at most one of 7 bits flipped (perfect code)."""
    return 1 - (1 - p) ** 7 - 7 * p * (1 - p) ** 6

# ---------------- Convolutional code (7,5)_8, K = 3 ----------------
GEN = (0b111, 0b101)
NSTATE = 4

def _parity(x):
    return bin(x).count("1") & 1

def conv_encode(u):
    """Feed-forward encoder, terminated with K-1 = 2 zero tail bits."""
    s, out = 0, []
    for b in list(u) + [0, 0]:
        reg = (b << 2) | s
        out += [_parity(reg & GEN[0]), _parity(reg & GEN[1])]
        s = reg >> 1
    return np.array(out, dtype=np.uint8)

def _trellis():
    nxt = np.zeros((NSTATE, 2), int); outb = np.zeros((NSTATE, 2, 2), int)
    for s in range(NSTATE):
        for b in range(2):
            reg = (b << 2) | s
            nxt[s, b] = reg >> 1
            outb[s, b] = [_parity(reg & GEN[0]), _parity(reg & GEN[1])]
    return nxt, outb

NXT, OUTB = _trellis()

def viterbi(metric_in, soft):
    """metric_in: received bits (hard) or BPSK samples (soft), length 2*(L+2).
    Hard: Hamming distance. Soft: correlation (maximum likelihood in AWGN)."""
    T = len(metric_in) // 2
    r = np.asarray(metric_in, float).reshape(T, 2)
    INF = 1e18
    pm = np.full(NSTATE, INF); pm[0] = 0.0
    prev = np.zeros((T, NSTATE), int); inb = np.zeros((T, NSTATE), int)
    sym = 1 - 2 * OUTB                       # BPSK image of the branch bits
    for t in range(T):
        new = np.full(NSTATE, INF)
        for s in range(NSTATE):
            if pm[s] >= INF: continue
            for b in range(2):
                if soft:
                    bm = -np.dot(r[t], sym[s, b])          # minimise -correlation
                else:
                    bm = np.sum(r[t] != OUTB[s, b])
                n = NXT[s, b]; m = pm[s] + bm
                if m < new[n]:
                    new[n] = m; prev[t, n] = s; inb[t, n] = b
        pm = new
    s, bits = 0, []                          # terminated: end in state 0
    for t in range(T - 1, -1, -1):
        bits.append(inb[t, s]); s = prev[t, s]
    return np.array(bits[::-1][:-2], dtype=np.uint8)

def conv_weight_spectrum(dmax=14):
    """Bit-weighted distance spectrum B_d by enumerating paths that leave and re-merge
    with the zero state (transfer-function coefficients, generated numerically)."""
    B = np.zeros(dmax + 1)
    stack = [(NXT[0, 1], int(OUTB[0, 1].sum()), 1)]
    while stack:
        s, d, w = stack.pop()
        if d > dmax: continue
        if s == 0:
            B[d] += w; continue
        for b in range(2):
            stack.append((NXT[s, b], d + int(OUTB[s, b].sum()), w + b))
    return B

def conv_union_bound_soft(ebn0_db, dmax=14):
    """P_b <= sum_d B_d Q(sqrt(2 d R Eb/N0)), R = 1/2."""
    B = conv_weight_spectrum(dmax); g = 10 ** (ebn0_db / 10)
    return sum(B[d] * qfunc(sqrt(2 * d * 0.5 * g)) for d in range(len(B)) if B[d])

# ---------------- Regular LDPC (Gallager construction) ----------------
def gallager_H(n, wc, wr, rng):
    """(wc, wr)-regular parity-check matrix: wc stacked bands, each a column permutation
    of a block-diagonal band of ones of width wr. Rows that are linearly dependent are fine."""
    m0 = n // wr
    band = np.zeros((m0, n), np.uint8)
    for i in range(m0):
        band[i, i * wr:(i + 1) * wr] = 1
    return np.vstack([band] + [band[:, rng.permutation(n)] for _ in range(wc - 1)])

def gf2_nullspace(H):
    """Basis of {c : H c = 0 mod 2} by Gaussian elimination over GF(2); rows of the result
    span the code. Used to draw random codewords for the simulation."""
    A = H.copy() % 2; m, n = A.shape; piv = []; r = 0
    for c in range(n):
        p = np.nonzero(A[r:, c])[0]
        if p.size == 0: continue
        p = p[0] + r; A[[r, p]] = A[[p, r]]
        for i in range(m):
            if i != r and A[i, c]: A[i] ^= A[r]
        piv.append(c); r += 1
        if r == m: break
    free = [c for c in range(n) if c not in piv]
    basis = []
    for f in free:
        v = np.zeros(n, np.uint8); v[f] = 1
        for i, c in enumerate(piv):
            v[c] = A[i, f]
        basis.append(v)
    return np.array(basis, np.uint8)

def ldpc_decode(H, llr, iters=50):
    """Sum-product (belief propagation), flooding schedule, vectorised over the edges.
    Check update: E_ij = 2 atanh( prod_{j' != j} tanh(M_ij' / 2) ), done as a product of
    signs and a sum of log-magnitudes so the leave-one-out step is a division-free subtraction."""
    r, c = np.nonzero(H)
    m, n = H.shape
    M = llr[c].astype(float)
    hard = (llr < 0).astype(np.uint8)
    for _ in range(iters):
        t = np.tanh(np.clip(M, -40, 40) / 2)
        neg = (t < 0).astype(int)
        mag = np.log(np.maximum(np.abs(t), 1e-300))
        rowneg = np.zeros(m, int); np.add.at(rowneg, r, neg)
        rowmag = np.zeros(m); np.add.at(rowmag, r, mag)
        sign = 1 - 2 * ((rowneg[r] - neg) % 2)
        prod = sign * np.exp(rowmag[r] - mag)
        E = 2 * np.arctanh(np.clip(prod, -1 + 1e-12, 1 - 1e-12))
        tot = llr.astype(float).copy(); np.add.at(tot, c, E)
        hard = (tot < 0).astype(np.uint8)
        if not (H @ hard % 2).any():
            break
        M = tot[c] - E
    return hard

def bpsk_awgn_ber(ebn0_db):
    return qfunc(sqrt(2 * 10 ** (ebn0_db / 10)))

def shannon_bpsk_limit_rate_half():
    """Minimum Eb/N0 (dB) for reliable rate-1/2 transmission with BPSK input,
    from the BI-AWGN capacity computed by numerical integration."""
    from scipy.integrate import quad
    from scipy.optimize import brentq
    def cap(es_n0):
        s2 = 1 / (2 * es_n0)
        f = lambda y: (np.exp(-(y - 1) ** 2 / (2 * s2)) / np.sqrt(2 * np.pi * s2)) * (np.logaddexp(0.0, -2 * y / s2) / np.log(2))
        sd = np.sqrt(s2)
        return 1 - quad(f, 1 - 12 * sd, 1 + 12 * sd, limit=200)[0]
    es = brentq(lambda e: cap(e) - 0.5, 0.05, 5)
    return 10 * np.log10(es / 0.5)
