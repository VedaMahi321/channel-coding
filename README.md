# Channel coding

[![checks](https://github.com/VedaMahi321/channel-coding/actions/workflows/checks.yml/badge.svg)](https://github.com/VedaMahi321/channel-coding/actions/workflows/checks.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25416830.svg)](https://doi.org/10.5281/zenodo.25416830)

Three error-correcting codes built from their definitions, a block code, a convolutional code and an LDPC code,
each checked against a closed-form result. Every check is implemented twice, in Python
([coding/core.py](coding/core.py), [tests/test_coding.py](tests/test_coding.py)) and independently in base MATLAB
([matlab/check_coding.m](matlab/check_coding.m)).

BPSK mapping throughout: bit 0 to +1, bit 1 to -1, AWGN with Eb/N0 measured per information bit,
channel LLR = 2y / sigma^2.

## 1. Hamming (7,4)

Systematic generator G = [I | P] and parity-check H = [P^T | I], so G H^T = 0. A single error in position j gives the
syndrome s = H e = column j of H, and all seven columns are distinct and non-zero, so every single error is located and
corrected. The code is *perfect*: the 8 syndromes are exactly "no error" plus the 7 single errors. On a binary symmetric
channel with crossover p the block is decoded correctly if and only if at most one bit flips:

    P_block = 1 - (1-p)^7 - 7 p (1-p)^6

**Checked:** all 16 x 7 single-error patterns corrected; block error rate at p = 0.05 over 40 000 blocks matches the
exact value 0.0444 within its Monte Carlo error.

## 2. Convolutional code (7,5)_8, constraint length 3, rate 1/2

Encoder outputs u_t + u_{t-1} + u_{t-2} and u_t + u_{t-2}; the frame is terminated with two zero tail bits.
The state diagram, with D marking output weight and N input weight, gives the transfer function

    T(D, N) = D^5 N / (1 - 2 D N)

so the free distance is 5 and the bit-weighted spectrum is B_d = dT/dN at N = 1:

    B_d = (d - 4) 2^(d - 5),   d >= 5        (1, 4, 12, 32, 80, ...)

The soft-decision union bound for maximum-likelihood decoding is

    P_b <= sum_d B_d Q( sqrt(2 d R Eb/N0) ),   R = 1/2

The Viterbi decoder keeps one survivor per state; hard decisions use Hamming distance, soft decisions use the
correlation with the BPSK image of each branch (the ML metric in AWGN).

**Checked:** the spectrum found by enumerating trellis paths equals (d-4) 2^(d-5) for d = 5..14; any 2 errors in a
40-bit frame are corrected (d_free = 5); soft Viterbi at 3 dB lies between 0.2x and 1x the union bound (bound is
tight only at high SNR); at 4 dB hard decisions give over 5 times more bit errors than soft decisions, the familiar
~2 dB soft-decision gain.

## 3. LDPC code, (3,6)-regular, n = 504, sum-product decoding

Gallager construction: three stacked bands, each a column permutation of a block-diagonal band of ones, so every
column has weight 3 and every row weight 6 (design rate 1/2; two dependent rows make the true rate 254/504 = 0.504).
Codewords come from the GF(2) null space of H.

Belief propagation, flooding schedule:

    check to variable:   E_ij = 2 atanh( prod_{j' in N(i), j' != j} tanh(M_ij' / 2) )
    variable to check:   M_ij = L_j + sum_{i' in N(j), i' != i} E_i'j
    decision:            c_j = 1 if L_j + sum_i E_ij < 0;  stop when H c = 0

The leave-one-out product is formed from a product of signs and a sum of log-magnitudes per check, so the whole
iteration is vectorised over the edges.

**Checked:** column and row weights exact, H G^T = 0, noiseless decoding exact; at Eb/N0 = 2.5 dB the coded BER over
150 frames is more than ten times below uncoded BPSK (in the runs here it was 0 to 8e-4 against 3e-2).

## 4. Where the Shannon limit is

For BPSK input the binary-input AWGN capacity is

    C = 1 - E_y[ log2(1 + exp(-2y / sigma^2)) ],   y ~ N(+1, sigma^2)

computed by numerical integration. Setting C = 1/2 gives the smallest Eb/N0 at which rate-1/2 transmission can be
reliable: **0.187 dB**. The n = 504 LDPC code reaches about 1e-3 at 2.5 dB; longer codes and irregular degree
distributions close most of the remaining gap, which is why 5G NR data channels use LDPC.

**Checked:** 0.187 dB reproduced to within 0.003 dB.

## Run

MATLAB (base MATLAB only, about a minute):

    cd matlab
    check_coding

Python:

    pip install numpy scipy pytest
    pytest -q

## References

- R. W. Hamming, "Error detecting and error correcting codes," *Bell Syst. Tech. J.*, 1950.
- A. J. Viterbi, "Error bounds for convolutional codes and an asymptotically optimum decoding algorithm," *IEEE Trans. IT*, 1967.
- R. G. Gallager, *Low-Density Parity-Check Codes*, MIT Press, 1963.
- S. Lin, D. J. Costello, *Error Control Coding*, 2nd ed., Pearson, 2004.
- T. Richardson, R. Urbanke, *Modern Coding Theory*, Cambridge University Press, 2008.

MIT licence.
