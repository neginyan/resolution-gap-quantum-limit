"""Stage FR: helpers for the two-shift expansion (strengthening A).  Uses the grid tool flgrid.py and fnlib.py (unchanged copies).

Base scale: c = sigma_c = sqrt(eta) sigma (c^2 = hbar/2), t = c/2, theta = 1/eta in [1, 2], t1 = theta t = sigma^2/(2c).
alpha = (z + ip)/(2c).  The coarse-grained density W * N_{sigma^2} is the Husimi density q' of the channel image rho' at the scale c:
in alpha units it is W * (Gaussian of variance theta/4 per coordinate).

Two independent pipelines:
  Wigner side ("direct"):   W on the grid from closed forms (Laguerre), q' = W * g_theta and X' = (sin z W) * g_theta by FFT convolution.
  Bargmann side ("rewritten"): Landau amplitudes Psi_j of each pure component from the Fock coefficients (exact polynomial algebra),
        B_jl = sum_i w_i Psi^i_j conj(Psi^i_l), and B'_jl = B_jl * g_{theta - 1} (the channel), then the Landau sum of the expansion.
"""
import numpy as np
from math import factorial, sqrt, pi
from scipy import integrate
import flgrid
from flgrid import Box
import fnlib


class Mix:
    """a mixture sum_i w_i |psi_i><psi_i| with |psi_i> = sum_n c^i_n |n>"""

    def __init__(self, ws, cs, name=''):
        ws = np.asarray(ws, float); self.ws = ws / ws.sum()
        self.cs = [np.asarray(c, complex) / np.linalg.norm(c) for c in cs]
        self.name = name


def coh(beta, N=36):
    return np.array([np.exp(-abs(beta) ** 2 / 2) * beta ** n / sqrt(factorial(n)) for n in range(N + 1)])


def fock(n, N=None):
    c = np.zeros((N or n) + 1, complex); c[n] = 1
    return c


def dfock(n, beta, N=40):
    """D(beta)|n> in the Fock basis, by the matrix exponential of beta a^+ - conj(beta) a truncated at N + 20"""
    from scipy.linalg import expm
    M = N + 20
    a = np.diag(np.sqrt(np.arange(1, M + 1)), 1)
    D = expm(beta * a.conj().T - np.conj(beta) * a)
    return D[:N + 1, n]


def thermal(nbar, N=40):
    lam = nbar / (1 + nbar)
    ws = [(1 - lam) * lam ** n for n in range(N + 1)]
    return Mix(ws, [fock(n) for n in range(N + 1)], 'thermal(%.2f)' % nbar)


def join(parts, name=''):
    """parts: list of (weight, Mix)"""
    ws, cs = [], []
    for w, m in parts:
        ws += list(w * m.ws); cs += m.cs
    return Mix(ws, cs, name)


def wigner(bx, mix):
    W = np.zeros(bx.al.shape)
    for w, c in zip(mix.ws, mix.cs):
        if len(np.nonzero(c)[0]) == 1:
            n = int(np.nonzero(c)[0][0])
            W = W + w * flgrid.W_fock(bx, n)
        else:
            W = W + w * flgrid.W_fockmat(bx, c)
    return W


def landau_exact(bx, c, jmax):
    """Psi_j = e^{-|a|^2/2} (d/da - conj(a))^j f(a) / sqrt(pi),  f = sum conj(c_n) a^n/sqrt(n!)  (exact polynomial derivatives)"""
    a = bx.al; ab = np.conj(a)
    co = np.array([np.conj(cn) / sqrt(factorial(n)) for n, cn in enumerate(c)])        # ascending
    ders = []
    p = np.polynomial.polynomial.Polynomial(co)
    for k in range(jmax + 1):
        ders.append(p(a) if p.degree() >= 0 else np.zeros(a.shape, complex))
        p = p.deriv() if p.degree() >= 1 else np.polynomial.polynomial.Polynomial([0.0])
    e = np.exp(-np.abs(a) ** 2 / 2) / sqrt(pi)
    out = []
    from math import comb
    for j in range(jmax + 1):
        out.append(e * sum(comb(j, k) * (-ab) ** (j - k) * ders[k] for k in range(j + 1)))
    return out


def Bjl_exact(bx, mix, nmax, theta=1.0):
    """B'_jl for j + l <= nmax of the channel image (blur of variance (theta - 1)/4 per coordinate)"""
    B = {}
    for w, c in zip(mix.ws, mix.cs):
        P = landau_exact(bx, c, nmax)
        for j in range(nmax + 1):
            for l in range(nmax + 1 - j):
                B[(j, l)] = B.get((j, l), 0) + w * P[j] * np.conj(P[l])
    if theta > 1:
        m = np.exp(-0.125 * (theta - 1) * bx.K2)
        for k in B:
            B[k] = bx.apply(B[k], m, real=False)
    return B


_x, _w = np.polynomial.legendre.leggauss(40)
_GLX, _GLW = (_x + 1) / 2, _w / 2


def Kcoef(j, l, t, theta, E0=None):
    """K_jl = E0 t^{n+1} int_0^1 [e^{-t^2 tau^2} P^theta_jl(tau) - 2 theta^n] d tau,  P^theta = (theta+tau)^j (theta-tau)^l + (theta-tau)^j (theta+tau)^l"""
    n = j + l
    E0 = np.exp(-t * t * theta * (2 - theta)) if E0 is None else E0
    u = _GLX; w = _GLW                         # Gauss-Legendre, 40 nodes on [0, 1] (the integrand is entire)
    f = np.exp(-t * t * u * u) * ((theta + u) ** j * (theta - u) ** l + (theta - u) ** j * (theta + u) ** l) - 2 * theta ** n
    return E0 * t ** (n + 1) * float(np.sum(w * f))


class Two:
    """a state observed at eta = 1/theta, in base units (scale c)"""

    def __init__(self, bx, mix, c, theta, nmax=10):
        self.bx, self.c, self.theta, self.nmax = bx, c, theta, nmax
        self.t = c / 2; self.t1 = theta * c / 2
        I = self.I = lambda f: float(np.real(np.sum(f)) * bx.dA)
        # ---- Wigner side
        W = wigner(bx, mix); self.W = W / I(W)
        g = np.exp(-0.125 * theta * bx.K2)
        self.q = bx.apply(self.W, g)
        self.z = 2 * c * bx.X
        self.Xdir = bx.apply(np.sin(self.z) * self.W, g)
        thr = 1e-12 * self.q.max()
        self.ok = self.q > thr
        qs = np.where(self.ok, self.q, 1.0)
        self.G = np.where(self.ok, bx.d(self.q) / qs, 0)
        self.sz, self.sp = self.G.real, -self.G.imag
        sv = (self.sz + self.sp) / sqrt(2); sw = (self.sz - self.sp) / sqrt(2)
        q = np.where(self.ok, self.q, 0)
        self.A = I(q * sw ** 2); self.Bv = I(q * sv ** 2); self.J = self.A + self.Bv
        phi0 = 1 - np.cos(self.z)
        self.Gamma = 2 * I(q * sw ** 2 * (1 - phi0 / 4)) + 0.5 * I(q * sv ** 2 * phi0)
        self.Sp = I(q * np.sin(self.z) ** 2 * self.sp ** 2)
        self.C1 = I(q * np.cos(self.z) * self.sz * self.sp)
        qp = bx.shiftY(self.q, self.t); qm = bx.shiftY(self.q, -self.t)
        okk = self.ok & (qp > thr) & (qm > thr)
        self.sbar = np.where(okk, (np.log(np.maximum(qp, thr)) - np.log(np.maximum(qm, thr))) / (2 * c * c), 0.0)
        self.flux_dir = I(self.sp / c * self.Xdir) / theta
        self.moy_dir = I(np.where(okk, self.sbar - self.sp / c, 0) * self.Xdir) / theta
        self.Gdir = (3 * self.A + self.Bv) / 2 - self.flux_dir - self.moy_dir                 # = eta sigma J_sigma g_Q
        # ---- Bargmann side
        self.B = Bjl_exact(bx, mix, nmax, theta)
        self.qB = self.B[(0, 0)].real
        self.GB = np.where(self.ok, self.B[(1, 0)] / qs, 0)

    def Xsum(self, u=0.0, nmax=None, variant='right'):
        """E0 e^{-u^2} Im[e^{iz} sum i^{j-l} (u + t1)^j (u - t1)^l B_jl/(j! l!)]   (and deliberately wrong variants)"""
        nmax = self.nmax if nmax is None else nmax
        t, t1, th = self.t, self.t1, self.theta
        E0 = np.exp(-t * t * th * (2 - th))
        ph = np.exp(1j * self.z)
        ii = 1j
        if variant == 'swap':
            t1 = t                                    # the magnetic shift taken as t (= t_2) instead of t_1
        if variant == 'phase':
            ph = np.exp(1j * self.z) * np.exp(-2j * (t1 - t) * self.bx.X)   # the phases do not cancel: a leftover e^{-2i(t1 - t) Re alpha}
        if variant == 'sign':
            ii = -1j
        if variant == 'E0':
            E0 = np.exp(-t * t)
        s = 0
        for (j, l), B in self.B.items():
            if j + l <= nmax:
                s = s + ii ** (j - l) * (u + t1) ** j * (u - t1) ** l * B / (factorial(j) * factorial(l))
        return E0 * np.exp(-u * u) * np.imag(ph * s)

    def series(self, nmax=None, variant='right'):
        """flux_n and Moy_n (multiplied by eta, i.e. the terms of eta int sbar F dy) from the Landau sum"""
        nmax = self.nmax if nmax is None else nmax
        t, t1, th, c = self.t, self.t1, self.theta, self.c
        eta = 1 / th
        E0 = np.exp(-t * t * th * (2 - th))
        ez = np.exp(1j * self.z); ImG = self.GB.imag
        out = []
        for n in range(nmax + 1):
            fl = 0.0; mo = 0.0
            for j in range(n + 1):
                l = n - j
                m = self.I(ImG * np.imag(1j ** n * ez * self.B[(j, l)])) / (factorial(j) * factorial(l))
                if variant == 'right':
                    fl += -(eta / c) * E0 * t1 ** n * m
                    mo += -(eta / c ** 2) * Kcoef(j, l, t, th) * m
                elif variant == 'swap':               # t1 <-> t exchanged
                    fl += -(eta / c) * E0 * t ** n * m
                    mo += -(eta / c ** 2) * Kcoef(j, l, t1, 1 / th, E0) * m
                elif variant == 'notheta':            # the eta = 1 coefficients kept
                    fl += -(1 / c) * np.exp(-t * t) * t ** n * m
                    mo += -(1 / c ** 2) * Kcoef(j, l, t, 1.0) * m
                elif variant == 'E0':
                    fl += -(eta / c) * np.exp(-t * t) * t1 ** n * m
                    mo += -(eta / c ** 2) * Kcoef(j, l, t, th, np.exp(-t * t)) * m
            out.append((fl, mo))
        return out

    def coeffs(self):
        """delta_1, c_A, c_B (exact, by quadrature)"""
        t, th, c = self.t, self.theta, self.c
        eta = 1 / th
        E0 = np.exp(-t * t * th * (2 - th))
        d1 = 1 - E0 * integrate.quad(lambda u: np.exp(-t * t * u * u), 0, 1)[0]
        cA = th * E0 * c / 4 + eta * Kcoef(2, 0, t, th) / c ** 2
        cB = th * E0 * c / 4 + eta * Kcoef(1, 1, t, th) / c ** 2
        return d1, cA, cB

    def AB(self):
        """script A = E[s_p sin z Re B_20/q], script B = E[s_p sin z B_11/q]   (Bargmann side)"""
        sp = -self.GB.imag
        return self.I(sp * np.sin(self.z) * self.B[(2, 0)].real), self.I(sp * np.sin(self.z) * self.B[(1, 1)].real)


# ---------------------------------------------------------------------------------------------- the generalized relative bound (floats)
def kbar(j, l, t1):
    """upper bound of eta k^theta_jl / theta^n:  kappa_jl + t1^2 int_0^1 s^2 P_jl ds  (kappa_jl: L1 norm of P_jl - 2 by quadrature)"""
    P = lambda u: (1 + u) ** j * (1 - u) ** l + (1 - u) ** j * (1 + u) ** l
    return integrate.quad(lambda u: abs(P(u) - 2), 0, 1, limit=200)[0] + t1 * t1 * integrate.quad(lambda u: u * u * P(u), 0, 1)[0]


_R4 = {}


def R4theta(c, theta, NMAX=14):
    key = (float(c), float(theta))
    if key not in _R4:
        u = fnlib.u_abs(c, NMAX)
        t1 = theta * c / 2
        tot = 0.0
        for n in range(4, NMAX + 1):
            U = sum(u[(j, n - j)] / (factorial(j) * factorial(n - j)) for j in range(n + 1))
            K = sum(kbar(j, n - j, t1) * u[(j, n - j)] / (factorial(j) * factorial(n - j)) for j in range(n + 1))
            tot += c ** (n - 3) * (theta ** (n - 1) * U / 2 ** n + theta ** n * K / 2 ** (n + 1))
        n0 = NMAX + 1
        tail = 2 * 8 * (4 * theta * c) ** n0 / c ** 3 / sqrt(factorial(n0))
        _R4[key] = tot + tail
    return _R4[key]


def rhs_theta(J, c, Sp, theta, zeta=None):
    """c Theta_theta(J) sqrt(S_p) + c^2 [(1/6 + theta/4) J + r_3^theta + R_4^theta]"""
    z = fnlib.psi(J) if zeta is None else zeta
    xV = z + 2 * J; x2 = min(2.0, z + 3 * J)
    y30 = sqrt(6 * J)
    y21 = c * sqrt(J * x2) + sqrt(xV * x2) + 2 * J
    y12 = c * (2 * sqrt(J) + sqrt(xV * J) + c * J) + 5 * J + z
    t1 = theta * c / 2
    U3 = y30 / 3 + (y21 + y12) / 2
    K3 = kbar(3, 0, t1) * y30 / 3 + kbar(2, 1, t1) * (y21 + y12) / 2
    r3 = theta ** 2 * U3 / 8 + theta ** 3 * K3 / 16
    Th = (theta / 4 + 1 / (12 * theta)) * sqrt(x2) + (theta / 4) * sqrt(xV)
    return c * Th * sqrt(Sp) + c * c * ((1 / 6 + theta / 4) * J + r3 + R4theta(c, theta))
