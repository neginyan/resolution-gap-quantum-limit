"""Stage FN: shared helpers, written from scratch (does not import any code of stage FM).
Uses the grid tool of stage FL (flgrid.py, unchanged copy) for the box, spectral derivatives and closed-form Wigner functions.

Conventions (re-derived in FN, report section 1):
  alpha = X + iY = (z + ip)/(2 sigma),  t = sigma/2,  d = (d_X - i d_Y)/2,  D = d dbar = Laplacian/4,  z = 2 sigma X.
  q = Husimi density per d^2 alpha,  G = d ln q,  s_z = Re G,  s_p = -Im G,  V = 1 + D ln q,  E[.] = int . q d^2alpha.
  B_jl = sum_k k! C(j,k) C(l,k) d^{j-k} dbar^{l-k} q   (checked in fn_verify.py part E0 on coherent states, exactly)
  Y_jl[w] = int w G B_jl d^2alpha.
  Gap formula (lemma 0):  sigma J g_Q = (3A + B)/2 - int sbar_p X,  X = (sin z W) * g,  sbar_p = [ln q(a + it) - ln q(a - it)]/(2 sigma^2).
"""
import numpy as np
from math import factorial, comb, pi, sqrt, log
from fractions import Fraction as Fr
from scipy import integrate, optimize

SQ2 = sqrt(2.0)


# ------------------------------------------------------------------------------------------------ series of theorem Z
def S_float(j, X):
    """S_j(X) = sum_n (-1)^n X^{j+n+1}/(n! (j+n+1)^2) = 4 I_j(R), X = R^2, as the integral (no cancellation):
       I_j(R) = int_0^R rho^{2j+1} e^{-rho^2} ln(R/rho) d rho"""
    R = sqrt(X)
    v = integrate.quad(lambda r: r ** (2 * j + 1) * np.exp(-r * r) * np.log(R / r), 0, R, limit=200, epsabs=0, epsrel=1e-13)[0]
    return 4 * v


def T_float(X):
    """X - S_0 - S_1 = sum_{j>=2} S_j/j!  =  4 int_0^R rho ln(R/rho) [1 - e^{-rho^2}(1 + rho^2)] d rho   (from sum_j rho^{2j}/j! = e^{rho^2})"""
    R = sqrt(X)
    f = lambda r: r * np.log(R / r) * (-np.expm1(-r * r) - r * r * np.exp(-r * r))
    return 4 * integrate.quad(f, 0, R, limit=200, epsabs=0, epsrel=1e-13)[0]


def psi_X(J, X):
    return (T_float(X) + J * S_float(0, X)) / S_float(1, X)


def psi(J):
    """inf_X psi_X(J, X), by golden section in ln X on a bracket around sqrt(18 J)"""
    x0 = log(min(sqrt(18 * J), 3.48))
    r = optimize.minimize_scalar(lambda lx: psi_X(J, np.exp(lx)), bounds=(x0 - 3, min(x0 + 3, log(9.0))), method='bounded', options=dict(xatol=1e-9))
    return min(r.fun, psi_X(J, np.exp(x0)))


# ------------------------------------------------------------------------------------------------ grid quantities
def Bjl(bx, q, jmax=3, extra=((2, 2),)):
    B = {}
    for j in range(jmax + 1):
        for l in range(jmax + 1 - j):
            B[(j, l)] = sum(factorial(k) * comb(j, k) * comb(l, k) * bx.dd(q, j - k, l - k) for k in range(min(j, l) + 1))
    for (j, l) in extra:
        B[(j, l)] = sum(factorial(k) * comb(j, k) * comb(l, k) * bx.dd(q, j - k, l - k) for k in range(min(j, l) + 1))
    return B


def kcoef(j, l, sg, signed=True):
    """K_jl / t^{n+1} (signed, without e^{-t^2}) or k_jl = int_0^1 |e^{-t^2 u^2} P_jl - 2| du"""
    t = sg / 2
    P = lambda u: (1 + u) ** j * (1 - u) ** l + (1 - u) ** j * (1 + u) ** l
    g = (lambda u: np.exp(-t * t * u * u) * P(u) - 2) if signed else (lambda u: abs(np.exp(-t * t * u * u) * P(u) - 2))
    return integrate.quad(g, 0, 1, limit=200, epsabs=1e-15, epsrel=1e-13)[0]


class State:
    """everything of the report for a state on a box (q > 0 assumed where used)"""

    def __init__(self, bx, W, sg, jmax=3, q=None):
        self.bx, self.sg = bx, sg
        I = lambda f: float(np.real(np.sum(f)) * bx.dA)
        self.I = I
        self.W = W / I(W)
        q = bx.husimi(self.W) if q is None else q
        self.q = q / I(q)
        thr = 1e-13 * self.q.max()
        self.ok = self.q > thr                        # outside: mass < 1e-13 of the peak per point; excluded (FL's convention)
        q = np.where(self.ok, self.q, thr)
        self.q = np.where(self.ok, self.q, 0.0)
        self.B = Bjl(bx, self.q, jmax)
        B = self.B
        msk = lambda f: np.where(self.ok, f, 0)
        for k in B:
            B[k] = msk(B[k])
        self.G = msk(B[(1, 0)] / q)
        G = self.G
        self.sz, self.sp = G.real, -G.imag
        self.sv = (self.sz + self.sp) / SQ2; self.sw = (self.sz - self.sp) / SQ2
        qq = self.q
        self.A = I(qq * self.sw ** 2); self.Bv = I(qq * self.sv ** 2); self.J = self.A + self.Bv
        self.V = msk(B[(1, 1)].real / q - np.abs(G) ** 2)
        self.XV = I(qq * (self.V - 1) ** 2)
        self.eV = I(qq * self.V * np.abs(G) ** 2)
        self.X2 = I(msk(np.abs(B[(2, 0)]) ** 2 / q))
        self.zeta = I(B[(1, 1)].real * self.V) - 1
        lq = np.log(q); lq = lq - lq.max()
        Dq = msk(bx.dd(self.q, 1, 1).real); D2q = msk(bx.dd(self.q, 2, 2).real)
        self.zeta_log = I((D2q + Dq) * lq)
        self.J_log = -I(Dq * lq)
        q = qq
        z = 2 * sg * bx.X
        self.z = z
        phi0 = 1 - np.cos(z)
        self.Gamma = 2 * I(q * self.sw ** 2 * (1 - phi0 / 4)) + 0.5 * I(q * self.sv ** 2 * phi0)
        self.N0 = 0.5 * I(q * self.sv ** 2 * phi0)
        self.Sp = I(q * np.sin(z) ** 2 * self.sp ** 2)
        self.Ecos = I(q * np.cos(z) * self.sz * self.sp)

    def Y(self, j, l, w):
        return complex(np.sum(w * self.G * self.B[(j, l)]) * self.bx.dA)

    def gap_parts(self):
        """direct quantities from W: flux = int s_p X,  kick = int (sbar_p - s_p) X,  val = sigma J g_Q"""
        bx, sg, q = self.bx, self.sg, self.q
        t = sg / 2
        X = bx.husimi(np.sin(self.z) * self.W)
        self.Xdir = X
        qp = bx.shiftY(q, t); qm = bx.shiftY(q, -t)
        thr = 1e-13 * q.max()
        okk = self.ok & (qp > thr) & (qm > thr)
        sbar = np.where(okk, (np.log(np.maximum(qp, thr)) - np.log(np.maximum(qm, thr))) / (2 * sg * sg), 0.0)
        sp = self.sp / sg
        flux = self.I(sp * X); kick = self.I(np.where(okk, sbar - sp, 0.0) * X)
        val = (3 * self.A + self.Bv) / 2 - flux - kick
        return dict(flux=flux, kick=kick, val=val)

    def series(self, nmax=3):
        """the n-th terms of the flux and of the kick, from the magnetic translation (FN's own derivation):
             X_n = e^{-t^2} Im[e^{iz} sum_{j+l=n} (it)^n B_jl/(j! l!)],          flux_n = -(1/sigma) int ImG X_n
             D_n = Im[e^{iz} i^n sum_{j+l=n} K_jl B_jl/(j! l!)],  K_jl = e^{-t^2} t^{n+1} int_0^1 (e^{-t^2 u^2} P_jl - 2) du,
             kick_n = -(1/sigma^2) int ImG D_n"""
        sg = self.sg; t = sg / 2; ez = np.exp(1j * self.z); ImG = self.G.imag
        out = []
        for n in range(nmax + 1):
            Xn = np.zeros(self.q.shape); Dn = np.zeros(self.q.shape)
            for j in range(n + 1):
                l = n - j
                Xn = Xn + np.exp(-t * t) * np.imag(ez * (1j * t) ** n * self.B[(j, l)]) / (factorial(j) * factorial(l))
                K = np.exp(-t * t) * t ** (n + 1) * kcoef(j, l, sg)
                Dn = Dn + np.imag(ez * (1j) ** n * K * self.B[(j, l)]) / (factorial(j) * factorial(l))
            out.append(dict(Xn=Xn, Dn=Dn, flux=-self.I(ImG * Xn) / sg, kick=-self.I(ImG * Dn) / sg ** 2))
        return out

    def kick_direct_D(self, nq=12):
        """D(alpha) = int_0^t [X(alpha + iu) + X(alpha - iu) - 2 X(alpha)] du by Gauss-Legendre in u (X shifted spectrally)"""
        t = self.sg / 2
        xs, ws = np.polynomial.legendre.leggauss(nq)
        u = (xs + 1) * t / 2; w = ws * t / 2
        D = np.zeros(self.q.shape)
        for ui, wi in zip(u, w):
            D = D + wi * (self.bx.shiftY(self.Xdir, ui) + self.bx.shiftY(self.Xdir, -ui) - 2 * self.Xdir)
        return D


def shifted_box(Box, L, n, c):
    """a box centred at the complex point c (spectral operators do not depend on the origin)"""
    bx = Box(L, n)
    bx.X = bx.X + c.real; bx.Y = bx.Y + c.imag; bx.al = bx.al + c
    return bx


# ------------------------------------------------------------------------------------------------ constants (float, FN's own)
_ZB = {}


def zbar(j):
    """Z_j <= min_X (j!)^2 X / S_j(X)  (theorem Z)"""
    if j not in _ZB:
        f = lambda lx: factorial(j) ** 2 * np.exp(lx) / S_float(j, np.exp(lx))
        r = optimize.minimize_scalar(f, bounds=(log(0.5), log(8 * (j + 2))), method='bounded', options=dict(xatol=1e-10))
        _ZB[j] = r.fun
    return _ZB[j]


def u_abs(sg, NMAX=14, Z0=1.0):
    """FI's absolute bounds u_jl >= sup |Y_jl[c e^{+-iz}]| by the recursion of lemma 6 (re-implemented)"""
    Zb = [Z0] + [zbar(j) for j in range(1, NMAX + 1)]
    u = {}
    for j in range(NMAX + 1):
        u[(j, 0)] = sqrt(factorial(j)); u[(0, j)] = sqrt(factorial(j))
    for n in range(2, NMAX + 1):
        for l in range(1, n):
            j = n - l
            u[(j, l)] = sg * u[(j, l - 1)] + sqrt(factorial(j) * factorial(l - 1)) + sqrt(Zb[j] * Zb[l - 1]) + j * u[(j - 1, l - 1)]
    return u


_R4 = {}


def R4(sg, NMAX=14):
    """sum_{n>=4} sigma^{n-3} (U_n/2^n + K_n/2^{n+1}) with FI's u_jl and FN's k_jl (quadrature, near-exact), plus FI's tail bound"""
    key = float(sg)
    if key not in _R4:
        u = u_abs(sg, NMAX)
        tot = 0.0
        for n in range(4, NMAX + 1):
            U = sum(u[(j, n - j)] / (factorial(j) * factorial(n - j)) for j in range(n + 1))
            K = sum(kcoef(j, n - j, sg, signed=False) * u[(j, n - j)] / (factorial(j) * factorial(n - j)) for j in range(n + 1))
            tot += sg ** (n - 3) * (U / 2 ** n + K / 2 ** (n + 1))
        n0 = NMAX + 1
        tail = 2 * 8 * (4 * sg) ** n0 / sg ** 3 / sqrt(factorial(n0))
        _R4[key] = tot + tail
    return _R4[key]


def rel(J, sg, zeta=None):
    z = psi(J) if zeta is None else zeta
    xV = z + 2 * J; x2 = min(2.0, z + 3 * J)
    y30 = sqrt(6 * J)
    y21 = sg * sqrt(J * x2) + sqrt(xV * x2) + 2 * J
    y12 = sg * (2 * sqrt(J) + sqrt(xV * J) + sg * J) + 5 * J + z
    k30, k21 = kcoef(3, 0, sg, False), kcoef(2, 1, sg, False)
    U3 = y30 / 3 + (y21 + y12) / 2
    K3 = k30 * y30 / 3 + k21 * (y21 + y12) / 2
    return dict(zeta=z, xV=xV, x2=x2, y30=y30, y21=y21, y12=y12, U3=U3, K3=K3, r3=U3 / 8 + K3 / 16, Xi=sqrt(x2) / 3 + sqrt(xV) / 4)


def thmR_rhs(J, sg, Sp, zeta=None):
    r = rel(J, sg, zeta)
    return sg * r['Xi'] * sqrt(Sp) + sg * sg * (5 * J / 12 + r['r3'] + R4(sg))


def b_inside(J0, sg, var_z=pi ** 2):
    al = 1 / (2 * (var_z + sg * sg))
    r = rel(J0, sg)
    x = r['Xi'] / sqrt(al)
    rho = (5 * J0 / 12 + r['r3'] + R4(sg)) / al
    a = x / SQ2 + rho
    return (a + sqrt(a * a + 2 * x * x)) / 2


def q_gauss(bx, mean, cov):
    """Husimi density of the Gaussian state with Wigner mean and covariance cov (alpha units): covariance cov + I/4, closed form"""
    S = np.asarray(cov) + 0.25 * np.eye(2); Si = np.linalg.inv(S)
    dx = bx.X - mean.real; dy = bx.Y - mean.imag
    return np.exp(-0.5 * (Si[0, 0] * dx * dx + 2 * Si[0, 1] * dx * dy + Si[1, 1] * dy * dy)) / (2 * pi * sqrt(np.linalg.det(S)))


def mixed_q(bx, eps, mean, cov, Wc):
    """q of (1 - eps) Gaussian + eps component: Gaussian part in closed form, component by FFT clipped at 0 (round-off only)"""
    qc = bx.husimi(Wc); qc = np.maximum(qc / (np.sum(qc) * bx.dA), 0.0)
    return (1 - eps) * q_gauss(bx, mean, cov) + eps * qc
