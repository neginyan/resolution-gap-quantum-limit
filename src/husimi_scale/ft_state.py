"""Stage FT: mixtures of coherent states whose P function is the localized-ripple state of paper O (stage U9), observed at
sigma^2 >= hbar/2 (eta = hbar/(2 sigma^2) in [0, 1]; eta = 1 is the Husimi scale, eta = 0 the classical observer).
High-precision evaluator of the gap from the gap formula (numerical evidence; mpmath).

P function (a probability density; z_k = 0 is the top of the pendulum, H = p^2/2 + cos z):
    f(z,p) = Z0^-1 gamma_{L0^2}(z) gamma_{L0^2}(p) [1 + h exp(-z^2/(2 r^2)) cos(k_z z + k_p p)],     Z0 = 1 + h sqrt(a/L0^2) exp(-k_z^2 a/2 - k_p^2 L0^2/2),
    rho^ = int f(z,p) |z,p><z,p| dz dp,   W = f * N_{hbar/2},   a = (L0^-2 + r^-2)^-1.
Coarse-grained density: varrho = W * N_{sigma^2} = f * N_{tau^2},  tau^2 = sigma^2 (1 + eta); closed form (u9_state.blurred at the width tau):
    varrho = Z0^-1 gamma_T(z) gamma_T(p) [1 + eps(z) cos(theta)],   theta = q_z z + q_p p,   eps(z) = eps0 exp(-z^2/(2 rho^2)),   T = L0^2 + tau^2.
Flux term: for one coherent state centred at x,  (sin z N_{hbar/2}(. - x)) * N_{sigma^2}(y) = N_{tau^2}(y - x) e^{-v/2} sin((1 - w) x_z + w y_z),
    w = eta/(1 + eta),  v = eta sigma^2/(1 + eta)   (the force at the conditional mean of the point; for eta = 1 the midpoint), hence with c = 1 - w,
    v_a = a tau^2/(a + tau^2),  kappa_1 = c k_z v_a,  c_a = c a/(a + tau^2):
    F = (sin z W) * N_{sigma^2} = Z0^-1 gamma_T gamma_T e^{-v/2} { e^{-c^2 L0^2 tau^2/(2T)} sin((w + c L0^2/T) z)
          + eps(z) e^{-c^2 v_a/2} [ cos(theta) cosh(kappa_1) sin((w + c_a) z) - sin(theta) sinh(kappa_1) cos((w + c_a) z) ] }.
Box score: sbar = [ln varrho(y + hbar/2 e_p) - ln varrho(y - hbar/2 e_p)]/hbar = -p/T + [ln(1 + eps cos(theta + delta)) - ln(1 + eps cos(theta - delta))]/hbar,
    delta = q_p hbar/2.
Gap formula (paper N, Eq. (14)):  sigma J g_Q = (3A + B)/2 - int sbar F dy.
The integral over p of a function of theta against gamma_T(p) p^j is its phase average up to exp(-q_p^2 T/2) (asserted negligible), and
    <[ln(1 + eps cos(theta + delta)) - ln(1 + eps cos(theta - delta))] sin(theta)> = -2 sin(delta) eps/(1 + sqrt(1 - eps^2)),   <... cos(theta)> = 0,
so, with S1 = 1 - sqrt(1 - eps^2) and Cc = eps'^2 ((1 - eps^2)^(-1/2) - 1)/eps^2 (as in u9_state.py),
    A/sigma^2 = 1/T + int gamma_T [Cc/2 + (q_z - q_p)^2 S1/2],     B/sigma^2 = 1/T + int gamma_T [Cc/2 + (q_z + q_p)^2 S1/2],
    Gamma = 2A + sigma^2 q_z q_p int gamma_T phi S1,     phi = 1 - cos z = 2 sin^2(z/2),
    int sbar F = Z0^-1 e^{-v/2 - c^2 v_a/2} sinh(kappa_1) (2 sin(delta)/hbar) int gamma_T S1 cos((w + c_a) z) dz,
    sigma J g_Q - Gamma = int gamma_T S1 [ sigma^2 q_z q_p cos z - Z0^-1 e^{-v/2 - c^2 v_a/2} sinh(kappa_1) (2 sin(delta)/hbar) cos((w + c_a) z) ] dz.
The point-score version (2 sin(delta)/hbar -> q_p) gives g_W; the difference is the Moyal correction."""
import os, sys
from mpmath import mp, mpf, sqrt, exp, log, cos, sin, sinh, pi, quad

HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (HERE, os.path.join(HERE, '..', 'in', 'U9_code', 'log_upper')):
    if os.path.exists(os.path.join(cand, 'u9_state.py')):
        sys.path.insert(0, cand); break
import u9_state as U


def gap(sig, eta, L0, r, kz, kp, h=1, q_exact=None, wrong=None, min_phase=60, main_only=False):
    """All quantities of the state at (sigma, eta), in the units of sigma.  wrong: None, or one of
       'endpoint' (force at the centre x of the coherent state: the classical flux at the width tau), 'nobox' (point score), 'noexp' (e^{-v/2} dropped)."""
    sig, eta, L0, r, kz, kp, h = (mpf(x) for x in (sig, eta, L0, r, kz, kp, h))
    s2 = sig ** 2
    tau = sig * sqrt(1 + eta)
    b = U.blurred(tau, L0, r, kz, kp, h)
    a, T, qz, qp, rho, eps0 = b['a'], b['T'], b['qz'], b['qp'], b['rho'], b['eps0']
    if q_exact is not None:
        qz = qp = mpf(q_exact)
    assert qp ** 2 * T / 2 > min_phase, 'the phase average is not exact enough here: exp(-q_p^2 T/2) = %s' % mp.nstr(exp(-qp ** 2 * T / 2), 3)
    Z0 = 1 + h * sqrt(a / L0 ** 2) * exp(-kz ** 2 * a / 2 - kp ** 2 * L0 ** 2 / 2)
    gam = lambda z: exp(-z * z / (2 * T)) / sqrt(2 * pi * T)

    def parts(z):
        e = eps0 * exp(-z * z / (2 * rho ** 2)); rt = sqrt(1 - e * e)
        return e * e / (1 + rt), (z * z / rho ** 4) * e * e / (rt * (1 + rt))
    pts = [0, rho / 2, rho, 2 * rho, 4 * rho, 8 * rho, 16 * rho, 40 * rho]
    Iev = lambda f: quad(lambda z: gam(z) * (f(z) + f(-z)), pts)
    iS = Iev(lambda z: parts(z)[0]); iC = Iev(lambda z: parts(z)[1])
    iphiS = Iev(lambda z: 2 * sin(z / 2) ** 2 * parts(z)[0])
    A = s2 * (1 / T + iC / 2 + (qz - qp) ** 2 * iS / 2)
    B = s2 * (1 / T + iC / 2 + (qz + qp) ** 2 * iS / 2)
    J = A + B
    Ezp = s2 * qz * qp * iphiS
    Gam = 2 * A + Ezp
    if main_only:
        return dict(A=A, B=B, J=J, Gamma=Gam, main=Gam / (sig * J))
    w = eta / (1 + eta); c = 1 - w; v = eta * s2 / (1 + eta)
    if wrong == 'endpoint':
        w, c, v = mpf(0), mpf(1), mpf(0)
    va = a * tau ** 2 / (a + tau ** 2); k1 = c * kz * va; ca = c * a / (a + tau ** 2)
    hbar = 2 * eta * s2; delta = qp * hbar / 2
    box = qp if eta == 0 else 2 * sin(delta) / hbar
    Ef = exp(-v / 2 - c * c * va / 2) / Z0
    if wrong == 'noexp':
        Ef = exp(-c * c * va / 2) / Z0
    amp = Ef * sinh(k1)
    if wrong == 'nobox':
        box = qp
    rem = Iev(lambda z: parts(z)[0] * (s2 * qz * qp * cos(z) - amp * box * cos((w + ca) * z)))
    remW = Iev(lambda z: parts(z)[0] * (s2 * qz * qp * cos(z) - amp * qp * cos((w + ca) * z)))
    sJg = Gam + rem
    return dict(A=A, B=B, J=J, Gamma=Gam, main=Gam / (sig * J), g=sJg / (sig * J), rem=rem / Gam, moyal=(rem - remW) / Gam, gW=(Gam + remW) / (sig * J),
                sJg=sJg, tau=tau, T=T, qz=qz, qp=qp, rho=rho, eps0=eps0, a=a, phase_err=exp(-qp ** 2 * T / 2), Z0m1=Z0 - 1,
                varz=L0 ** 2 + s2 * eta)


def design(sig, eta=1, kappa=mpf(1) / 2, theta=mpf(99) / 100, pot='pendulum'):
    """The state of paper O (u9_state.best_params) for the classical width tau = sigma sqrt(1 + eta): L0 = theta pi, band rho, wave numbers tilted so that
    both wave numbers of the coarse-grained density are k/sqrt2, k = sqrt(Lambda)/tau."""
    sig, eta, kappa = mpf(sig), mpf(eta), mpf(kappa)
    tau = sig * sqrt(1 + eta); L0 = mpf(theta) * pi
    r, Lam, rho = U.best_params(pot, tau, L0, kappa, mpf(1))
    k = sqrt(Lam) / tau
    kz, kp = U.tilted(tau, L0, r, k)
    return dict(L0=L0, r=r, kz=kz, kp=kp, Lam=Lam, rho=rho, k=k, tau=tau, kappa=kappa)


def gap_design(sig, eta=1, kappa=mpf(1) / 2, theta=mpf(99) / 100, wrong=None, main_only=False):
    d = design(sig, eta, kappa, theta)
    out = gap(sig, eta, d['L0'], d['r'], d['kz'], d['kp'], 1, q_exact=d['k'] / sqrt(2), wrong=wrong, main_only=main_only)
    out.update(Lam=d['Lam'], band=d['rho'], kappa=d['kappa'], L0=d['L0'], r=d['r'], kz=d['kz'], kp=d['kp'])
    return out


def classical_same_state(d, width):
    """the classical gap (eta = 0) of the same density f observed at the given width (no retuning of the state)"""
    return gap(width, 0, d['L0'], d['r'], d['kz'], d['kp'], 1)


if __name__ == '__main__':
    mp.dps = 60
    for s in ('1e-6', '1e-8'):
        # the classical evaluator of paper O against this one at eta = 0 (same state)
        d = design(s, 0)
        mine = gap(s, 0, d['L0'], d['r'], d['kz'], d['kp'], 1, q_exact=d['k'] / sqrt(2))
        u9 = U.quantities('pendulum', mpf(s), d['L0'], d['r'], d['kz'], d['kp'], mpf(1), q_exact=d['k'] / sqrt(2))
        print('sigma = %s, eta = 0: g (this file) = %s,  g (u9_state) = %s,  relative difference %s' % (s, mp.nstr(mine['g'], 12), mp.nstr(u9['g'], 12), mp.nstr(abs(mine['g'] / u9['g'] - 1), 3)))
        q = gap_design(s, 1)
        print('sigma = %s, eta = 1: g_Q = %s,  Gamma/(sigma J) = %s,  rem = %s,  Moyal/Gamma = %s' % (s, mp.nstr(q['g'], 10), mp.nstr(q['main'], 10), mp.nstr(q['rem'], 3), mp.nstr(q['moyal'], 3)))
