"""Stage FT, item 4 (numerical evidence only; nothing here is proved): mixtures of coherent states squeezed along the unstable direction v.

Each component is a squeezed coherent state with Wigner function N(x, Sigma_s), Sigma_s = diag(s_v^2, s_w^2) in the (v, w) axes, s_v = sigma/q, s_w = sigma q
(q = 1: coherent states; s_v s_w = sigma^2 = hbar/2, so every component is a pure state and the Wigner function of the mixture is nonnegative).
With weights f (the localized-ripple density of paper O):  W = f * N(Sigma_s),  varrho = W * N_{sigma^2} = f * N(Sigma),  Sigma = diag(a_v, a_w),
a_v = sigma^2 (1 + q^-2),  a_w = sigma^2 (1 + q^2): the ripple along v is blurred at the width sqrt(a_v), which tends to sigma (not sqrt2 sigma) as q grows.

Computed: the strain-deficit ratio Gamma/(sigma J) of varrho (the leading term of g_Q; by Theorem 45 of paper N, g_Q <= (1 + delta_Q) Gamma/(sigma J) for
every density operator, with delta_Q of a few per cent at these informations).  Method: Gaussian algebra for the blurred ripple, the phase average over
theta = k'.y (error exp(-k'^2 T/4)), and two-dimensional Gauss-Hermite quadrature of the slow integrands (mpmath, 30 digits).
   f = N_{S0}(x) [1 + exp(-z^2/(2 r^2)) cos(k.x)],  S0 = L0^2 I;   varrho = N_{S1}(y) [1 + eps(y) cos(k'.y)],
   S1 = S0 + Sigma,  S2 = M^-1 + Sigma (M^-1 = diag(a, L0^2), 1/a = 1/L0^2 + 1/r^2),  k' = S2^-1 M^-1 k,  D = S2^-1 - S1^-1,
   eps(y) = sqrt(a/L0^2) sqrt(det S1/det S2) exp(-k.C k/2) exp(-y.D y/2),  C = M^-1 - M^-1 S2^-1 M^-1.
   E[(e.s)^2 psi] = int N_{S1} psi [(e.S1^-1 y)^2 + (e.D y)^2 eps^2 c~(eps) + (e.k')^2 S1(eps)],   c~ = ((1-eps^2)^(-1/2) - 1)/eps^2,  S1(eps) = 1 - sqrt(1-eps^2).
The wave vector k is chosen so that k' = (k_b/sqrt2)(1, 1) exactly (ripple along v after the blur).
Check: q = 1 reproduces Gamma/(sigma J) of ft_state.py (one-dimensional integrals) for the same f.
usage: python3 ft2_squeezed.py [--quick] [--out DIR]"""
import os, sys, json
import numpy as np
from mpmath import mp, mpf, sqrt, exp, log, sin, pi, matrix, nstr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ft_state as S

QUICK = 'quick' in sys.argv or '--quick' in sys.argv
OUT = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else os.path.join(HERE, 'out')
os.makedirs(OUT, exist_ok=True)
mp.dps = 30
NGH = 32
_x, _w = np.polynomial.hermite_e.hermegauss(NGH)
GHX = [mpf(float(v)) for v in _x]; GHW = [mpf(float(v)) / sqrt(2 * pi) for v in _w]


def inv2(A):
    d = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    return matrix([[A[1, 1] / d, -A[0, 1] / d], [-A[1, 0] / d, A[0, 0] / d]]), d


def chol2(A):
    l11 = sqrt(A[0, 0]); l21 = A[1, 0] / l11; l22 = sqrt(A[1, 1] - l21 * l21)
    return l11, l21, l22


def gauss_int(Sg, F):
    """int N_{Sg}(y) F(z, p) dy by tensor Gauss-Hermite in the Cholesky frame"""
    l11, l21, l22 = chol2(Sg)
    tot = mpf(0)
    for xi, wi in zip(GHX, GHW):
        z = l11 * xi
        for xj, wj in zip(GHX, GHW):
            tot += wi * wj * F(z, l21 * xi + l22 * xj)
    return tot


def ratio(sig, q, L0, r, kb):
    """Gamma/(sigma J), J, Gamma for the squeeze q, envelope L0, band parameter r of f and blurred wave number k_b (k' = k_b e_v)"""
    sig, q, L0, r, kb = (mpf(x) for x in (sig, q, L0, r, kb))
    av, aw = sig ** 2 * (1 + q ** -2), sig ** 2 * (1 + q ** 2)
    Sg = matrix([[(av + aw) / 2, (av - aw) / 2], [(av - aw) / 2, (av + aw) / 2]])
    a = 1 / (1 / L0 ** 2 + 1 / r ** 2)
    Mi = matrix([[a, 0], [0, L0 ** 2]])
    S1 = matrix([[L0 ** 2, 0], [0, L0 ** 2]]) + Sg
    S2 = Mi + Sg
    S1i, d1 = inv2(S1); S2i, d2 = inv2(S2)
    D = S2i - S1i
    kp_ = matrix([kb / sqrt(2), kb / sqrt(2)])                    # k' (after the blur)
    k = inv2(Mi)[0] * (S2 * kp_)                                   # k = M S2 k'
    Cm = Mi - Mi * S2i * Mi
    kCk = (k.T * Cm * k)[0]
    eps0 = sqrt(a / L0 ** 2) * sqrt(d1 / d2) * exp(-kCk / 2)
    assert eps0 < 1
    Sr, _ = inv2(S1i + 2 * D)                                      # N_{S1} eps^2 = eps0^2 sqrt(det Sr/det S1) N_{Sr}
    pref = eps0 ** 2 * sqrt((Sr[0, 0] * Sr[1, 1] - Sr[0, 1] ** 2) / d1)
    ev = (1 / sqrt(mpf(2)), 1 / sqrt(mpf(2))); ew = (1 / sqrt(mpf(2)), -1 / sqrt(mpf(2)))
    phi = lambda z: 2 * sin(z / 2) ** 2

    def eps2(z, p):
        return eps0 ** 2 * exp(-(D[0, 0] * z * z + 2 * D[0, 1] * z * p + D[1, 1] * p * p))

    def moment(e, psi):
        env = gauss_int(S1, lambda z, p: psi(z) * (e[0] * (S1i[0, 0] * z + S1i[0, 1] * p) + e[1] * (S1i[1, 0] * z + S1i[1, 1] * p)) ** 2)
        ek = e[0] * kp_[0] + e[1] * kp_[1]

        def rip(z, p):
            e2 = eps2(z, p); rt = sqrt(1 - e2)
            ct = 1 / (rt * (1 + rt))                               # c~(eps)
            s1 = 1 / (1 + rt)                                      # S1(eps)/eps^2
            eD = e[0] * (D[0, 0] * z + D[0, 1] * p) + e[1] * (D[1, 0] * z + D[1, 1] * p)
            return psi(z) * (eD ** 2 * ct + ek ** 2 * s1)          # the common factor eps^2 is in the Gaussian weight N_{Sr}
        return env + pref * gauss_int(Sr, rip)
    one = lambda z: mpf(1)
    A = sig ** 2 * moment(ew, one); B = sig ** 2 * moment(ev, one)
    Gam = sig ** 2 * (2 * moment(ew, lambda z: 1 - phi(z) / 4) + moment(ev, phi) / 2)
    J = A + B
    return dict(main=Gam / (sig * J), J=J, Gamma=Gam, eps0=eps0, Lam=kCk, phase=exp(-kb ** 2 * L0 ** 2 / 4))


def tuned(sig, q, kappa):
    """parameters from the design of paper O for the effective width tau_v = sqrt(a_v) along v, then a local search over (r, k_b)"""
    sig = mpf(sig); q = mpf(q)
    tauv = sig * sqrt(1 + q ** -2)
    d = S.design(tauv / sqrt(2), 1, kappa)                         # design(sigma', eta = 1) uses the classical width sqrt2 sigma' = tau_v
    L0, r0, kb0 = d['L0'], d['r'], d['k']
    best = (ratio(sig, q, L0, r0, kb0), r0, kb0)
    step = mpf('0.25')
    for _ in range(0 if QUICK else 3):
        improved = False
        for dr, dk in ((step, 0), (-step, 0), (0, step), (0, -step)):
            rr, kk = best[1] * exp(dr), best[2] * exp(dk)
            try:
                v = ratio(sig, q, L0, rr, kk)
            except AssertionError:
                continue
            if v['main'] < best[0]['main']:
                best = (v, rr, kk); improved = True
        if not improved:
            step /= 2
    return best, L0


rows, ok = [], True
# check against the one-dimensional evaluator at q = 1
for s in ('1e-6', '1e-8'):
    d = S.design(s, 1, mpf(1) / 2)
    one_d = S.gap(s, 1, d['L0'], d['r'], d['kz'], d['kp'], 1, q_exact=d['k'] / sqrt(2), main_only=True)['main']
    two_d = ratio(s, 1, d['L0'], d['r'], d['k'])['main']
    err = abs(two_d / one_d - 1)
    ok &= err < 1e-8
    print('check at q = 1, sigma = %s: Gamma/(sigma J) = %s (two-dimensional quadrature), %s (ft_state.py); relative difference %s' % (s, nstr(two_d, 12), nstr(one_d, 12), nstr(err, 2)))
print(' sigma    kappa  squeeze q | Gamma/(sigma J)   times sqrt(l) | ratio to q = 1 | J          eps0     Lam')
for s in (('1e-8',) if QUICK else ('1e-8', '1e-20')):
    mp.dps = max(30, int(3.2 * abs(mp.log10(mpf(s)))) + 30)          # S1, S2 mix scales L0^2 and sigma^2
    for kap in ((mpf(1) / 5,) if QUICK else (mpf(1) / 5, mpf(1) / 20)):
        base = None
        for q in ((1, 10) if QUICK else (1, 3, 10, 100)):
            (v, rr, kk), L0 = tuned(s, q, kap)
            base = base or v['main']
            l = log(1 / mpf(s))
            rows.append(dict(sigma=s, kappa=float(kap), q=q, main=float(v['main']), main_sqrtl=float(v['main'] * sqrt(l)), ratio=float(v['main'] / base), J=float(v['J']), eps0=float(v['eps0']), Lam=float(v['Lam'])))
            print(' %-8s %-6.3g %-9d | %.8f        %.4f        | %.4f         | %.3e  %.4f   %.3f' % (s, float(kap), q, v['main'], v['main'] * sqrt(l), v['main'] / base, v['J'], v['eps0'], v['Lam']))
            sys.stdout.flush()
best_ratio = min(r['ratio'] for r in rows)
print('smallest ratio to the coherent mixture: %.4f   (1/sqrt2 = 0.7071)' % best_ratio)
json.dump(rows, open(os.path.join(OUT, 'ft2_squeezed%s.json' % ('_quick' if QUICK else '')), 'w'), indent=1)
print('FT2 SQUEEZED: DONE' if ok else 'FT2 SQUEEZED: THE CHECK AT q = 1 FAILED')
sys.exit(0 if ok else 1)
