"""U9: the localized-ripple state and its exact quantities (high-precision evaluator, numerical evidence).

State (centred at a point of maximal strain z_k = 0):
    mu(z,p) = Z^-1 gamma_{L0^2}(z) gamma_{L0^2}(p) [1 + h exp(-z^2/(2 r^2)) cos(k_z z + k_p p)],   0 < h <= 1.
Blurred density (exact Gaussian integrals), T = L0^2 + sigma^2:
    rho(z,p) = Z^-1 gamma_T(z) gamma_T(p) [1 + eps(z) cos(q_z z + q_p p)],   eps(z) = eps0 exp(-z^2/(2 rho^2)),
    a = (L0^-2 + r^-2)^-1,  q_z = k_z a/(a+sigma^2),  q_p = k_p L0^2/T,  1/rho^2 = 1/(a+sigma^2) - 1/T,
    eps0 = h sqrt(a T/(L0^2 (a+sigma^2))) exp(-k_z^2 a sigma^2/(2(a+sigma^2)) - k_p^2 L0^2 sigma^2/(2T)).
After the integral over p every Fourier mode m != 0 of the phase theta = q_z z + q_p p carries the factor exp(-m^2 q_p^2 T/2);
dropping these modes (the phase average) is exact up to exp(-q_p^2 T/2), which is below 1e-1000 in all runs here.  With
    S1 = 1 - sqrt(1-eps^2),   Cc = eps'^2 (1/sqrt(1-eps^2) - 1)/eps^2,
the quantities of the paper are one-dimensional integrals against gamma_T(z):
    A/sigma^2 = 1/T + int [Cc/2 + (q_z-q_p)^2 S1/2],      B/sigma^2 = 1/T + int [Cc/2 + (q_z+q_p)^2 S1/2],
    E[phi st_z st_p]/sigma^2 = int phi q_z q_p S1,          Gamma = 2A + E[phi st_z st_p],
    N = E[s_p(Y) f0(X_z)] = int q_p Im(Ef) S1   (exact curvature term of Lemma 11; Ef = posterior mean of f0 under the complex tilt),
    sigma J g = 2A + N   (Lemma 11: the gap from the definition of R).
Potentials: V'(z) = sum_j d_j sin(j z), phi = 1 + sum_j j d_j cos(j z), f0(z) = z + V'(z)."""
from mpmath import mp, mpf, sqrt, exp, log, cos, sin, sinh, pi, quad, factorial, fac2

class _Q:
    """an exact rational that becomes an mpf at the working precision when it is used (constants must not be frozen at 15 digits)"""
    def __init__(s, a, b=1): s.a, s.b = a, b
    def v(s): return mpf(s.a) / s.b


_POTS = {
    'pendulum': dict(n=2, d={1: _Q(-1)}, c=_Q(1), phimax=_Q(2)),
    'flat': dict(n=4, d={1: _Q(-4, 3), 2: _Q(1, 6)}, c=_Q(4), phimax=_Q(8, 3)),
    'order6': dict(n=6, d={1: _Q(-3, 2), 2: _Q(3, 10), 3: _Q(-1, 30)}, c=_Q(36), phimax=_Q(16, 5)),
}


class _P(dict):
    def __getitem__(s, pot):
        e = _POTS[pot]
        return dict(n=e['n'], d={j: q.v() for j, q in e['d'].items()}, c=e['c'].v(), phimax=e['phimax'].v())


POTS = _P()


def phi(pot, z):
    return 1 + sum(j * dj * cos(j * z) for j, dj in POTS[pot]['d'].items())


def phi_stable(pot, z):
    """phi without cancellation near z = 0: phi = (8/3) sin^4(z/2) etc."""
    s = sin(z / 2)
    return {'pendulum': 2 * s ** 2, 'flat': mpf(8) / 3 * s ** 4, 'order6': mpf(16) / 5 * s ** 6}[pot]


def beta7(pot):
    """beta of Theorem 7: c_{n+2} (n-1)!!/(n! 2^{n/2})."""
    n = POTS[pot]['n']
    return POTS[pot]['c'] * fac2(n - 1) / (factorial(n) * mpf(2) ** (mpf(n) / 2))


def blurred(sig, L0, r, kz, kp, h):
    a = 1 / (1 / L0 ** 2 + 1 / r ** 2); T = L0 ** 2 + sig ** 2
    qz = kz * a / (a + sig ** 2); qp = kp * L0 ** 2 / T
    rho = 1 / sqrt(1 / (a + sig ** 2) - 1 / T)
    eps0 = h * sqrt(a * T / (L0 ** 2 * (a + sig ** 2))) * exp(-kz ** 2 * a * sig ** 2 / (2 * (a + sig ** 2)) - kp ** 2 * L0 ** 2 * sig ** 2 / (2 * T))
    return dict(a=a, T=T, qz=qz, qp=qp, rho=rho, eps0=eps0)


def quantities(pot, sig, L0, r, kz, kp, h, exact_g=True, q_exact=None):
    """A, B, J, Gamma, N0, E[phi st_z st_p], N and g (from the definition) of the state.
    q_exact: for the tilted state the blurred wave numbers are exactly q_z = q_p = k/sqrt2; pass this value when sigma is so small
    that the rounding of (1 + sigma^2/a) at the working precision would spoil q_z - q_p = 0."""
    b = blurred(sig, L0, r, kz, kp, h); T, qz, qp, rho, eps0, a = b['T'], b['qz'], b['qp'], b['rho'], b['eps0'], b['a']
    if q_exact is not None: qz = qp = q_exact
    gam = lambda z: exp(-z * z / (2 * T)) / sqrt(2 * pi * T)
    eps = lambda z: eps0 * exp(-z * z / (2 * rho ** 2))

    def parts(z):
        e = eps(z); rt = sqrt(1 - e * e)
        S1 = e * e / (1 + rt); Cc = (z * z / rho ** 4) * e * e / (rt * (1 + rt))
        return S1, Cc
    # the integrands are concentrated on |z| <~ rho; split the range there
    pts = [0, rho / 2, rho, 2 * rho, 4 * rho, 8 * rho, 16 * rho, 40 * rho]
    I = lambda f: 2 * quad(lambda z: gam(z) * f(z), pts) if True else None
    Ieven = lambda f: quad(lambda z: gam(z) * (f(z) + f(-z)), pts)
    iC = Ieven(lambda z: parts(z)[1]); iS = Ieven(lambda z: parts(z)[0])
    iphiS = Ieven(lambda z: phi_stable(pot, z) * parts(z)[0]); iphiC = Ieven(lambda z: phi_stable(pot, z) * parts(z)[1])
    # background averages of phi under gamma_T (closed form): E cos(jz) = exp(-j^2 T/2)
    Ephi = 1 + sum(j * dj * exp(-j * j * T / 2) for j, dj in POTS[pot]['d'].items())
    Ephiz2 = T + sum(j * dj * (T - j * j * T * T) * exp(-j * j * T / 2) for j, dj in POTS[pot]['d'].items())
    s2 = sig ** 2
    A = s2 * (1 / T + iC / 2 + (qz - qp) ** 2 * iS / 2)
    B = s2 * (1 / T + iC / 2 + (qz + qp) ** 2 * iS / 2)
    Ezp = s2 * qz * qp * iphiS                                   # E[phi st_z st_p]
    Ezz = s2 * (Ephiz2 / T ** 2 + iphiC + qz ** 2 * iphiS)       # E[phi st_z^2]
    Epp = s2 * (Ephi / T + qp ** 2 * iphiS)                      # E[phi st_p^2]
    N0 = (Ezz + Epp + 2 * Ezp) / 4
    J = A + B; Gam = 2 * A + Ezp
    out = dict(A=A, B=B, J=J, Gamma=Gam, N0=N0, Ezp=Ezp, ratio=Gam / (sig * J), **b)
    if exact_g:
        va = a * s2 / (a + s2); dl = kz * va
        d = POTS[pot]['d']

        def Efi(z):
            m = z * a / (a + s2)
            # Im of [c + sum d_j sin(j c) exp(-j^2 va/2)] at c = m + i dl
            return dl + sum(dj * cos(j * m) * sinh(j * dl) * exp(-j * j * va / 2) for j, dj in d.items())
        N = qp * Ieven(lambda z: Efi(z) * parts(z)[0])
        out.update(N=N, g=(2 * A + N) / (sig * J), rem=(2 * A + N - Gam) / Gam)
    return out


def tilted(sig, L0, r, k, tilt=True):
    a = 1 / (1 / L0 ** 2 + 1 / r ** 2)
    if tilt: return k / sqrt(2) * (1 + sig ** 2 / a), k / sqrt(2) * (1 + sig ** 2 / L0 ** 2)
    return k / sqrt(2), k / sqrt(2)


def gemini_params(pot, sig, L0, h=mpf(1) / 2, eLam_power=1, r_exp=None, r_scale=1):
    """Gemini's choice: e^Lambda = L0/r, r = (sigma^2/(c Lambda))^(1/(n+2)) (solved by iteration)."""
    n = POTS[pot]['n']; c = POTS[pot]['c']; ex = mpf(1) / (n + 2) if r_exp is None else r_exp
    Lam = mpf(3)
    for _ in range(200):
        r = r_scale * (sig ** 2 / (c * Lam)) ** ex
        Lam = eLam_power * log(L0 / r)
    return r, Lam


def best_params(pot, sig, L0, kappa=mpf(1), h=mpf(1)):
    """rho^(n+2) Lambda = 2 sigma^2 (1+kappa)/(n beta), e^Lambda = kappa h^2 L0/(8 sqrt2 rho); returns r, Lambda, rho (None if no solution)."""
    n = POTS[pot]['n']; be = beta7(pot); c0 = kappa * h * h * L0 / (8 * sqrt(2)); K = 2 * sig ** 2 * (1 + kappa) / (n * be)
    F = lambda rho: rho ** (n + 2) * log(c0 / rho)
    hi = c0 * exp(-mpf(1) / (n + 2))                       # F increases on (0, hi]
    if F(hi) < K: return None
    lo = hi
    while F(lo) > K: lo = lo / 2
    for _ in range(260):
        mid = (lo + hi) / 2
        if F(mid) > K: hi = mid
        else: lo = mid
    rho = (lo + hi) / 2; Lam = log(c0 / rho)
    T = L0 ** 2 + sig ** 2
    a = 1 / (1 / rho ** 2 + 1 / T) - sig ** 2
    r = 1 / sqrt(1 / a - 1 / L0 ** 2)
    return r, Lam, rho


def leading(pot, sig, rho, Lam, L0, h):
    """predicted leading terms: beta rho^n/(2 sigma) + sigma (1+kappa)/(2 Lambda rho^2), kappa = 8 sqrt2 rho e^Lambda/(h^2 L0)."""
    n = POTS[pot]['n']; kap = 8 * sqrt(2) * rho * exp(Lam) / (h * h * L0)
    return beta7(pot) * rho ** n / (2 * sig) + sig * (1 + kap) / (2 * Lam * rho ** 2), kap
