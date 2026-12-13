"""Stage FL: the radial tool.  Written from scratch; it does not import any code of stages FI, FJ, FK.

States that are diagonal in the Fock basis, rho = sum_n w_n |n><n|, possibly mixed with thermal states, are rotation invariant.
In the Bargmann plane (alpha, cut sigma^2 = hbar/2) the Husimi density is q(alpha) = f(s), s = |alpha|^2, with
    Fock |n>:      f = s^n e^{-s} / (pi n!)
    thermal nbar:  f = e^{-s/a} / (pi a),  a = nbar + 1.
With d = d/d alpha one has  d s = conj(alpha), and therefore (all exact):
    G = d ln q = conj(alpha) f'/f,      |G|^2 = s (f'/f)^2,
    B_20 = d^2 q = conj(alpha)^2 f'',   B_11 = q + d dbar q = f + f' + s f'',
    V = B_11/q - |G|^2 = 1 + f'/f + s f''/f - s (f'/f)^2,
    V - 1 = d dbar ln q.
Integrals:  int phi d^2alpha = int_0^inf phi 2 pi r dr  (r = sqrt s).  All integrands are written in r so that the 1/r
singularity of the score at a simple zero is integrable without a weight."""
import numpy as np
from math import lgamma, pi
from scipy import integrate, optimize


class RadState:
    def __init__(self, comps):
        """comps: list of (kind, param, weight): ('fock', n, w) or ('thermal', nbar, w).  Weights are normalized."""
        tot = sum(c[2] for c in comps)
        self.comps = [(k, p, w / tot) for k, p, w in comps]

    def lfs(self, s):
        """log f, u = f'/f, v = f''/f at s > 0 (arrays), by log-sum-exp over the components (no underflow)"""
        s = np.asarray(s, dtype=float)
        logs, us, vs = [], [], []
        for kind, p, w in self.comps:
            if w == 0:
                continue
            if kind == 'fock':
                n = int(p)
                lg = np.log(w) + (n * np.log(s) if n > 0 else 0.0) - s - lgamma(n + 1) - np.log(pi)
                u = n / s - 1.0
                v = u * u - n / s ** 2
            else:
                a = p + 1.0
                lg = np.log(w) - s / a - np.log(pi * a) + 0 * s
                u = -1.0 / a + 0 * s
                v = 1.0 / a ** 2 + 0 * s
            logs.append(lg); us.append(u); vs.append(v)
        L = np.array(logs); mx = L.max(axis=0)
        wt = np.exp(L - mx); tot = wt.sum(axis=0)
        logf = mx + np.log(tot)
        wt = wt / tot
        return logf, (wt * np.array(us)).sum(axis=0), (wt * np.array(vs)).sum(axis=0)

    def fs(self, s):
        """f, f', f'' at s > 0"""
        lf, u, v = self.lfs(s)
        f = np.exp(lf)
        return f, f * u, f * v

    def zero_at_origin(self):
        """multiplicity of the common zero at the origin (0 if none) and |Psi_1(0)|^2"""
        if any(k == 'thermal' and w > 0 for k, p, w in self.comps):
            return 0, 0.0
        ns = [int(p) for k, p, w in self.comps if w > 0]
        m = min(ns)
        w1 = sum(w for k, p, w in self.comps if k == 'fock' and int(p) == 1)
        return m, (w1 / pi if m == 1 else 0.0)

    def scale(self):
        """a length scale (in r) beyond which nothing happens"""
        r = 1.0
        for kind, p, w in self.comps:
            r = max(r, np.sqrt(p + 1.0) * (8.0 if kind == 'thermal' else 1.0) + (9.0 if kind == 'fock' else 0.0))
        return r

    def kinks(self):
        """radii where f' = 0 (|G| has a kink there) inside the range"""
        R = self.scale()
        rr = np.concatenate([np.geomspace(1e-6, 1.0, 400), np.linspace(1.0, R, 4000)])
        lf, u, v = self.lfs(rr ** 2)
        sg = np.sign(u)
        out = []
        for i in np.nonzero(sg[:-1] * sg[1:] < 0)[0]:
            g = lambda r: self.lfs(np.array([r * r]))[1][0]
            try:
                out.append(optimize.brentq(g, rr[i], rr[i + 1], xtol=1e-14))
            except ValueError:
                pass
        return out

    def integ(self, func, extra_points=(), r0=0.0):
        """int func(s, f, u, v) d^2 alpha  (u = f'/f, v = f''/f), by quad in r on pieces split at kinks and natural scales"""
        R = self.scale()
        pts = sorted(set([r0] + [p for p in list(self.kinks()) + list(extra_points) if r0 < p < R] + [R]))
        mids = []
        for a, b in zip(pts[:-1], pts[1:]):
            mids += list(np.linspace(a, b, 5))
        pts = sorted(set(mids))

        def integrand(r):
            s = np.array([r * r])
            lf, u, v = self.lfs(s)
            return float(func(s, np.exp(lf), u, v)[0]) * 2 * pi * r
        tot = 0.0
        for a, b in zip(pts[:-1], pts[1:]):
            v, e = integrate.quad(integrand, a, b, limit=400, epsabs=1e-15, epsrel=1e-12)
            tot += v
        return tot

    # ---- the quantities --------------------------------------------------------------------------------------
    @staticmethod
    def _Vm1(s, u, v):
        return u + s * v - s * u * u                      # V - 1 = d dbar ln q

    def quantities(self):
        W = self._Vm1
        Q = {}
        I = self.integ
        Q['mass'] = I(lambda s, f, u, v: f)
        Q['J'] = I(lambda s, f, u, v: f * s * u * u)
        Q['EG3'] = I(lambda s, f, u, v: f * s ** 1.5 * np.abs(u) ** 3)
        Q['E1mVG'] = I(lambda s, f, u, v: -f * W(s, u, v) * np.sqrt(s) * np.abs(u))
        Q['R3'] = I(lambda s, f, u, v: f * s ** 1.5 * np.abs(u) * v)                 # Re E[(conj G^2/|G|) B_20/q]
        Q['R2'] = I(lambda s, f, u, v: f * s ** 2 * u * u * v)                       # Re E[conj G^2 B_20/q]
        Q['X2'] = I(lambda s, f, u, v: f * s ** 2 * v * v)                           # ||B_20/q||^2
        Q['XV'] = I(lambda s, f, u, v: f * W(s, u, v) ** 2)
        Q['T1'] = I(lambda s, f, u, v: f * (1 + u + s * v) * W(s, u, v) ** 2)          # int |Psi_1|^2 (V-1)^2
        Q['EVG2'] = I(lambda s, f, u, v: f * (1 + W(s, u, v)) * s * u * u)
        Q['EV2'] = I(lambda s, f, u, v: f * (1 + W(s, u, v)) ** 2)
        Q['EV'] = I(lambda s, f, u, v: f * (1 + W(s, u, v)))
        Q['VB11'] = I(lambda s, f, u, v: f * (1 + W(s, u, v)) * (1 + u + s * v))
        m, p1 = self.zero_at_origin()
        Q['zero_mult'] = m
        Q['Z1_atom'] = pi * p1          # pi |Psi_1(0)|^2 at a simple common zero
        return Q


def fock_thermal_truncated(nbar, N):
    """thermal state truncated to the Fock levels 0..N (renormalized)"""
    x = nbar / (nbar + 1.0)
    return RadState([('fock', n, x ** n) for n in range(N + 1)])


def fast_JXT(st, npts=6000, rmin=1e-7):
    """J, X_V, T_1 by composite Simpson in u = ln r on [ln rmin, ln R] (vectorized; integrands are smooth in u; the part r < rmin
    contributes O(rmin^2) or less for every state of this tool)"""
    R = st.scale()
    u = np.linspace(np.log(rmin), np.log(R), npts + 1)
    r = np.exp(u); s = r * r
    lf, uu, vv = st.lfs(s)
    f = np.exp(lf)
    W = uu + s * vv - s * uu * uu
    jac = 2 * pi * r * r                                  # d^2 alpha = 2 pi r dr = 2 pi r^2 du
    w = np.ones(npts + 1); w[1:-1:2] = 4; w[2:-1:2] = 2
    h = (u[-1] - u[0]) / npts / 3
    I = lambda g: float(np.sum(w * g * jac) * h)
    return I(f * s * uu * uu), I(f * W * W), I(f * (1 + uu + s * vv) * W * W)


def ratios4(st, s):
    """log f and r_k = f^(k)/f for k = 1..4 (log-sum-exp over the components)"""
    from math import comb as C
    logs, R = [], []
    for kind, p, w in st.comps:
        if w == 0:
            continue
        if kind == 'fock':
            n = int(p)
            lg = np.log(w) + (n * np.log(s) if n > 0 else 0.0) - s - lgamma(n + 1) - np.log(pi)
            rk = []
            for k in range(1, 5):
                tot = 0.0
                for i in range(0, min(k, n) + 1):
                    tot = tot + C(k, i) * (-1) ** (k - i) * (factorial_ratio(n, i)) * s ** (-i)
                rk.append(tot)
        else:
            a = p + 1.0
            lg = np.log(w) - s / a - np.log(pi * a) + 0 * s
            rk = [(-1.0 / a) ** k + 0 * s for k in range(1, 5)]
        logs.append(lg); R.append(rk)
    L = np.array(logs); mx = L.max(axis=0)
    wt = np.exp(L - mx); tot = wt.sum(axis=0); wt = wt / tot
    R = np.array(R)                                   # [comp, k, points]
    return mx + np.log(tot), [(wt * R[:, k]).sum(axis=0) for k in range(4)]


def factorial_ratio(n, i):
    out = 1.0
    for t in range(i):
        out *= (n - t)
    return out


def atoms(st):
    """pi m |Psi_j(0)|^2 = m j! w_j at a common zero of multiplicity m at the origin (j = 0, 1, 2)"""
    if any(k == 'thermal' and w > 0 for k, p, w in st.comps):
        return [0.0, 0.0, 0.0]
    ws = {}
    for k, p, w in st.comps:
        ws[int(p)] = ws.get(int(p), 0.0) + w
    m = min(n for n in ws if ws[n] > 0)
    if m == 0:
        return [0.0, 0.0, 0.0]
    from math import factorial
    return [m * factorial(j) * ws.get(j, 0.0) for j in range(3)]


def fast_all(st, npts=20000, rmin=1e-12):
    """J, X_V, T_1, L_0, L_1, L_2 (with atom terms), and the norms int B_11, int B_22 (= 1, 2), by Simpson in ln r"""
    R = st.scale()
    u = np.linspace(np.log(rmin), np.log(R), npts + 1)
    r = np.exp(u); s = r * r
    lf, (r1, r2, r3, r4) = ratios4(st, s)
    f = np.exp(lf)
    W = r1 + s * r2 - s * r1 * r1
    b11 = 1 + r1 + s * r2
    b22 = 2 * r2 + 4 * s * r3 + s * s * r4 + 4 * (r1 + s * r2) + 2
    jac = 2 * pi * r * r
    w = np.ones(npts + 1); w[1:-1:2] = 4; w[2:-1:2] = 2
    h = (u[-1] - u[0]) / npts / 3
    I = lambda g: float(np.sum(w * g * jac) * h)
    at = atoms(st)
    out = dict(J=I(f * s * r1 * r1), XV=I(f * W * W), T1=I(f * b11 * W * W), L0=I(f * np.abs(W)) + at[0],
               L1=I(f * b11 * np.abs(W)) + at[1], L2=I(f * b22 * np.abs(W)) + at[2], n1=I(f * b11), n2=I(f * b22), mass=I(f))
    return out
