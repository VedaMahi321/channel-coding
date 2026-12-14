import itertools
import numpy as np
import pytest
from coding.core import (G_H, H_H, hamming_encode, hamming_decode, hamming_block_error_exact,
                         conv_encode, viterbi, conv_weight_spectrum, conv_union_bound_soft,
                         gallager_H, gf2_nullspace, ldpc_decode, bpsk_awgn_ber,
                         shannon_bpsk_limit_rate_half)


def awgn(c, ebn0_db, rate, rng):
    sig = np.sqrt(1 / (2 * rate * 10 ** (ebn0_db / 10)))
    return (1 - 2 * c.astype(float)) + sig * rng.standard_normal(c.size), sig


def test_hamming_corrects_every_single_error():
    assert not (G_H @ H_H.T % 2).any()
    for u in itertools.product([0, 1], repeat=4):
        u = np.array(u, np.uint8); c = hamming_encode(u)
        for j in range(7):
            r = c.copy(); r[j] ^= 1
            assert np.array_equal(hamming_decode(r), u)


def test_hamming_block_error_matches_exact_formula():
    rng = np.random.default_rng(0); p = 0.05; nb = 40000
    u = rng.integers(0, 2, 4 * nb, dtype=np.uint8); c = hamming_encode(u)
    r = c ^ (rng.random(c.size) < p).astype(np.uint8)
    bler = np.mean((hamming_decode(r) != u).reshape(-1, 4).any(1))
    assert abs(bler - hamming_block_error_exact(p)) < 4 * np.sqrt(bler / nb)


def test_convolutional_distance_spectrum_matches_transfer_function():
    # (7,5) code: T(D,N) = D^5 N / (1 - 2 D N)  =>  B_d = (d - 4) 2^(d - 5), d >= 5
    B = conv_weight_spectrum(14)
    assert B[:5].sum() == 0
    for d in range(5, 15):
        assert B[d] == (d - 4) * 2 ** (d - 5)


def test_viterbi_corrects_any_two_errors():
    rng = np.random.default_rng(1)
    for _ in range(200):
        u = rng.integers(0, 2, 40, dtype=np.uint8); c = conv_encode(u)
        r = c.copy(); r[rng.choice(c.size, 2, replace=False)] ^= 1
        assert np.array_equal(viterbi(r, soft=False), u)


def test_soft_viterbi_below_union_bound():
    rng = np.random.default_rng(2); e = 3.0; errs = nb = 0
    for _ in range(60):
        u = rng.integers(0, 2, 500, dtype=np.uint8)
        y, _ = awgn(conv_encode(u), e, 0.5, rng)
        errs += np.sum(viterbi(y, soft=True) != u); nb += 500
    ub = conv_union_bound_soft(e)
    assert 0.2 * ub < errs / nb < ub


def test_soft_decisions_beat_hard_decisions():
    rng = np.random.default_rng(3); e = 4.0; es = eh = nb = 0
    for _ in range(100):
        u = rng.integers(0, 2, 500, dtype=np.uint8)
        y, _ = awgn(conv_encode(u), e, 0.5, rng)
        es += np.sum(viterbi(y, soft=True) != u)
        eh += np.sum(viterbi((y < 0).astype(np.uint8), soft=False) != u); nb += 500
    assert eh > 5 * max(es, 1)


def test_ldpc_construction_and_noiseless_decoding():
    rng = np.random.default_rng(4); H = gallager_H(504, 3, 6, rng)
    assert (H.sum(0) == 3).all() and (H.sum(1) == 6).all()
    G = gf2_nullspace(H)
    assert not (H @ G.T % 2).any()
    c = (rng.integers(0, 2, G.shape[0]) @ G % 2).astype(np.uint8)
    assert np.array_equal(ldpc_decode(H, 8.0 * (1 - 2 * c.astype(float))), c)


def test_ldpc_waterfall():
    rng = np.random.default_rng(5); H = gallager_H(504, 3, 6, rng); G = gf2_nullspace(H)
    rate = G.shape[0] / H.shape[1]; e = 2.5; be = nb = 0
    for _ in range(150):
        c = (rng.integers(0, 2, G.shape[0]) @ G % 2).astype(np.uint8)
        y, sig = awgn(c, e, rate, rng)
        be += np.sum(ldpc_decode(H, 2 * y / sig ** 2) != c); nb += c.size
    assert be / nb < bpsk_awgn_ber(e) / 10


def test_shannon_limit_rate_half_bpsk():
    assert shannon_bpsk_limit_rate_half() == pytest.approx(0.187, abs=0.003)
