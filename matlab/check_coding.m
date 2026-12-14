function check_coding()
% Channel-coding checks in base MATLAB (no toolboxes): Hamming(7,4), the (7,5)
% convolutional code with hard and soft Viterbi, a (3,6)-regular LDPC code with
% sum-product decoding, and the Shannon limit for rate-1/2 BPSK.
rng(11);
qf = @(x) 0.5*erfc(x/sqrt(2));

%% 1. Hamming (7,4)
G = [1 0 0 0 1 1 0; 0 1 0 0 1 0 1; 0 0 1 0 0 1 1; 0 0 0 1 1 1 1];
H = [1 1 0 1 1 0 0; 1 0 1 1 0 1 0; 0 1 1 1 0 0 1];
assert(~any(mod(G*H',2),'all'));
for k = 0:15
    u = bitget(k,1:4); c = mod(u*G,2);
    for j = 1:7
        r = c; r(j) = 1-r(j);
        assert(isequal(ham_dec(r,H),u));
    end
end
p = 0.05; nb = 40000; U = randi([0 1],nb,4); C = mod(U*G,2);
R = xor(C, rand(nb,7) < p);
D = zeros(nb,4); for i = 1:nb, D(i,:) = ham_dec(R(i,:),H); end
bler = mean(any(D ~= U,2)); ex = 1-(1-p)^7-7*p*(1-p)^6;
fprintf('Hamming BLER %.4f, exact %.4f\n', bler, ex);
assert(abs(bler-ex) < 4*sqrt(bler/nb));

%% 2. Convolutional (7,5), K = 3
[nxt, outb] = trellis();
B = spectrum(nxt, outb, 14);
for d = 5:14, assert(B(d+1) == (d-4)*2^(d-5)); end
fprintf('Distance spectrum B_5..B_10: %s\n', mat2str(B(6:11)));
for t = 1:100
    u = randi([0 1],1,40); c = conv_enc(u); r = c;
    idx = randperm(numel(c),2); r(idx) = 1-r(idx);
    assert(isequal(viterbi(r, false, nxt, outb), u));
end
e = 3; [ber3, ~] = vit_ber(e, true, 60, nxt, outb);
ub = 0; g = 10^(e/10);
for d = 5:14, ub = ub + B(d+1)*qf(sqrt(2*d*0.5*g)); end
fprintf('Soft Viterbi 3 dB: BER %.2e, union bound %.2e\n', ber3, ub);
assert(ber3 < ub && ber3 > 0.2*ub);
[bs, ~] = vit_ber(4, true, 100, nxt, outb); [bh, ~] = vit_ber(4, false, 100, nxt, outb);
fprintf('4 dB: soft %.2e, hard %.2e\n', bs, bh);
assert(bh > 5*max(bs, 1/50000));

%% 3. LDPC (3,6)-regular, n = 504
Hl = gallager(504, 3, 6);
assert(all(sum(Hl,1) == 3) && all(sum(Hl,2) == 6));
Gl = gf2null(Hl); assert(~any(mod(Hl*Gl',2),'all'));
rate = size(Gl,1)/504; e = 2.5; be = 0; nbits = 0;
for f = 1:150
    c = mod(randi([0 1],1,size(Gl,1))*Gl,2);
    sig = sqrt(1/(2*rate*10^(e/10))); y = (1-2*c) + sig*randn(1,504);
    d = ldpc_dec(Hl, 2*y/sig^2, 50); be = be + sum(d ~= c); nbits = nbits + 504;
end
fprintf('LDPC rate %.3f at 2.5 dB: BER %.2e, uncoded %.2e\n', rate, be/nbits, qf(sqrt(2*10^(e/10))));
assert(be/nbits < qf(sqrt(2*10^(e/10)))/10);

%% 4. Shannon limit, rate 1/2 BPSK
lim = fzero(@(es) bpsk_cap(es) - 0.5, [0.1 3]);
fprintf('Shannon limit rate 1/2 BPSK: %.3f dB (known 0.187)\n', 10*log10(lim/0.5));
assert(abs(10*log10(lim/0.5) - 0.187) < 0.003);
fprintf('check_coding: all checks passed\n');
end

function u = ham_dec(r, H)
s = mod(r*H',2);
if any(s)
    j = find(all(H == s',1)); r(j) = 1-r(j);
end
u = r(1:4);
end

function [nxt, outb] = trellis()
nxt = zeros(4,2); outb = zeros(4,2,2);
for s = 0:3
    for b = 0:1
        reg = b*4 + s;
        nxt(s+1,b+1) = floor(reg/2);
        outb(s+1,b+1,:) = [mod(sum(bitget(bitand(reg,7),1:3)),2), mod(sum(bitget(bitand(reg,5),1:3)),2)];
    end
end
end

function c = conv_enc(u)
s = 0; c = zeros(1, 2*(numel(u)+2));
x = [u 0 0];
for t = 1:numel(x)
    reg = x(t)*4 + s;
    c(2*t-1) = mod(sum(bitget(bitand(reg,7),1:3)),2);
    c(2*t)   = mod(sum(bitget(bitand(reg,5),1:3)),2);
    s = floor(reg/2);
end
end

function B = spectrum(nxt, outb, dmax)
B = zeros(1, dmax+1);
stack = [nxt(1,2), sum(outb(1,2,:)), 1];
while ~isempty(stack)
    top = stack(end,:); stack(end,:) = [];
    s = top(1); d = top(2); w = top(3);
    if d > dmax, continue; end
    if s == 0, B(d+1) = B(d+1) + w; continue; end
    for b = 0:1
        stack(end+1,:) = [nxt(s+1,b+1), d + sum(outb(s+1,b+1,:)), w + b]; %#ok<AGROW>
    end
end
end

function u = viterbi(r, soft, nxt, outb)
T = numel(r)/2; r = reshape(r, 2, T)';
pm = inf(1,4); pm(1) = 0; prev = zeros(T,4); inb = zeros(T,4);
for t = 1:T
    nw = inf(1,4);
    for s = 1:4
        if isinf(pm(s)), continue; end
        for b = 1:2
            o = squeeze(outb(s,b,:))';
            if soft, bm = -sum(r(t,:).*(1-2*o)); else, bm = sum(r(t,:) ~= o); end
            n = nxt(s,b)+1; m = pm(s) + bm;
            if m < nw(n), nw(n) = m; prev(t,n) = s; inb(t,n) = b-1; end
        end
    end
    pm = nw;
end
s = 1; bits = zeros(1,T);
for t = T:-1:1, bits(t) = inb(t,s); s = prev(t,s); end
u = bits(1:end-2);
end

function [ber, errs] = vit_ber(e, soft, frames, nxt, outb)
errs = 0; L = 500;
for f = 1:frames
    u = randi([0 1],1,L); c = conv_enc(u);
    sig = sqrt(1/(2*0.5*10^(e/10))); y = (1-2*c) + sig*randn(size(c));
    if soft, d = viterbi(y, true, nxt, outb); else, d = viterbi(double(y < 0), false, nxt, outb); end
    errs = errs + sum(d ~= u);
end
ber = errs/(frames*L);
end

function H = gallager(n, wc, wr)
m0 = n/wr; band = zeros(m0, n);
for i = 1:m0, band(i, (i-1)*wr+1:i*wr) = 1; end
H = band;
for k = 2:wc, H = [H; band(:, randperm(n))]; end %#ok<AGROW>
end

function N = gf2null(H)
A = mod(H,2); [m, n] = size(A); piv = []; r = 1;
for c = 1:n
    p = find(A(r:end,c), 1);
    if isempty(p), continue; end
    p = p + r - 1; A([r p],:) = A([p r],:);
    rows = find(A(:,c)); rows(rows == r) = [];
    A(rows,:) = mod(A(rows,:) + A(r,:), 2);
    piv(end+1) = c; r = r + 1; %#ok<AGROW>
    if r > m, break; end
end
free = setdiff(1:n, piv); N = zeros(numel(free), n);
for k = 1:numel(free)
    v = zeros(1,n); v(free(k)) = 1;
    for i = 1:numel(piv), v(piv(i)) = A(i, free(k)); end
    N(k,:) = v;
end
end

function hard = ldpc_dec(H, llr, iters)
[r, c] = find(H); m = size(H,1);
M = llr(c)'; hard = double(llr < 0);
for it = 1:iters
    t = tanh(max(min(M,40),-40)/2);
    neg = double(t < 0); mag = log(max(abs(t),1e-300));
    rowneg = accumarray(r, neg, [m 1]); rowmag = accumarray(r, mag, [m 1]);
    sgn = 1 - 2*mod(rowneg(r) - neg, 2);
    E = 2*atanh(max(min(sgn.*exp(rowmag(r) - mag), 1-1e-12), -1+1e-12));
    tot = llr(:) + accumarray(c, E, [numel(llr) 1]);
    hard = double(tot' < 0);
    if ~any(mod(H*hard',2)), break; end
    M = tot(c) - E;
end
end

function C = bpsk_cap(es)
s2 = 1/(2*es); sd = sqrt(s2);
f = @(y) exp(-(y-1).^2/(2*s2))/sqrt(2*pi*s2) .* (max(0,-2*y/s2) + log1p(exp(-abs(2*y/s2))))/log(2);
C = 1 - integral(f, 1-12*sd, 1+12*sd);
end
