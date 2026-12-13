"""Stage FL: the grid tool.  Written from scratch; it does not import any code of stages FI, FJ, FK.

Bargmann plane alpha = X + iY = (z + ip)/(2 sigma) at the cut sigma^2 = hbar/2.  Densities are per d^2 alpha.
 * Wigner functions are built from closed forms (coherent superpositions with all cross terms, displaced Fock states,
   Gaussians with any covariance, mixtures).  The cross term of |b><c| is
       W_{bc}(alpha) = (2/pi) exp( conj(alpha) b - alpha conj(b) - |c|^2/2 - |2 alpha - b|^2/2 + conj(c)(2 alpha - b) ),
   derived from W = (2/pi) <c| D(alpha) Parity D(alpha)^+ |b>.
 * The Husimi density is q = W * g with g = (2/pi) e^{-2|alpha|^2} (variance 1/4 per coordinate), by FFT.
 * The force term of the gap formula is X = (sin(2 sigma Re alpha) W) * g, also by FFT from W.
 * For pure states the Bargmann amplitude Psi = e^{-|alpha|^2/2} h(alpha)/sqrt(pi) (h holomorphic, h = conj of the Fock
   coefficients' generating function) is built from closed forms, and the Landau amplitudes Psi_j = (d - conj(alpha)/2)^j Psi
   are obtained by spectral differentiation (no closed forms)."""
import numpy as np
from math import factorial, lgamma

SQ2 = np.sqrt(2.0)


class Box:
    def __init__(self, L, n):
        self.L, self.n = L, n
        self.h = 2.0 * L / n; self.dA = self.h ** 2
        x = (np.arange(n) - n / 2 + 0.5) * self.h
        self.x = x
        self.X, self.Y = np.meshgrid(x, x, indexing='ij')
        self.al = self.X + 1j * self.Y
        k = 2 * np.pi * np.fft.fftfreq(n, self.h)
        self.KX, self.KY = np.meshgrid(k, k, indexing='ij')
        self.K2 = self.KX ** 2 + self.KY ** 2
        self.KV = (self.KX + self.KY) / SQ2; self.KW = (self.KX - self.KY) / SQ2

    def I(self, f):
        return float(np.real(np.sum(f)) * self.dA)

    def F(self, f):
        return np.fft.fft2(f)

    def iF(self, f):
        return np.fft.ifft2(f)

    def apply(self, f, mult, real=True):
        out = np.fft.ifft2(np.fft.fft2(f) * mult)
        return out.real if real else out

    # derivatives: d = (d_X - i d_Y)/2, dbar = (d_X + i d_Y)/2
    def d(self, f, real=False):
        return self.apply(f, 0.5 * (1j * self.KX + self.KY), real=False)

    def db(self, f):
        return self.apply(f, 0.5 * (1j * self.KX - self.KY), real=False)

    def dd(self, f, a, b):
        return self.apply(f, (0.5 * (1j * self.KX + self.KY)) ** a * (0.5 * (1j * self.KX - self.KY)) ** b, real=False)

    def dir(self, f, *ds):
        m = 1.0
        for e in ds:
            m = m * 1j * {'X': self.KX, 'Y': self.KY, 'v': self.KV, 'w': self.KW}[e]
        return self.apply(f, m)

    def gauss_blur(self, f, cov):
        """convolution with a centred Gaussian of covariance cov (2x2, alpha units, in (X, Y))"""
        c = np.asarray(cov)
        return self.apply(f, np.exp(-0.5 * (c[0, 0] * self.KX ** 2 + 2 * c[0, 1] * self.KX * self.KY + c[1, 1] * self.KY ** 2)))

    def blur_vw(self, f, mv, mw):
        """blur with variances mv sigma^2 along v and mw sigma^2 along w (alpha-plane variances mv/4, mw/4)"""
        return self.apply(f, np.exp(-0.125 * (mv * self.KV ** 2 + mw * self.KW ** 2)))

    def shiftY(self, f, t):
        """f(alpha + i t)"""
        return self.apply(f, np.exp(1j * self.KY * t))

    def husimi(self, W):
        return self.apply(W, np.exp(-0.125 * self.K2))


# ------------------------------------------------------------------------------------------------- Wigner functions
def W_cross(bx, b, c):
    a = bx.al
    e = np.conj(a) * b - a * np.conj(b) - abs(c) ** 2 / 2 - np.abs(2 * a - b) ** 2 / 2 + np.conj(c) * (2 * a - b)
    return (2 / np.pi) * np.exp(e)


def W_superpos(bx, cs, bs):
    """Wigner of the normalized state sum_k c_k |b_k>"""
    W = np.zeros(bx.al.shape, complex)
    norm = 0.0
    for ck, bk in zip(cs, bs):
        for cl, bl in zip(cs, bs):
            W += ck * np.conj(cl) * W_cross(bx, bk, bl)
            norm += (ck * np.conj(cl) * np.exp(-abs(bk) ** 2 / 2 - abs(bl) ** 2 / 2 + np.conj(bl) * bk)).real
    return W.real / norm


def W_fock(bx, n, beta=0.0):
    """displaced Fock state D(beta)|n>:  (2/pi)(-1)^n L_n(4|u|^2) e^{-2|u|^2}"""
    from scipy.special import eval_laguerre
    u2 = np.abs(bx.al - beta) ** 2
    return (2 / np.pi) * (-1) ** n * eval_laguerre(n, 4 * u2) * np.exp(-2 * u2)


def W_gauss(bx, mean, cov):
    d = np.stack([bx.X - mean.real, bx.Y - mean.imag])
    ci = np.linalg.inv(cov)
    e = ci[0, 0] * d[0] ** 2 + 2 * ci[0, 1] * d[0] * d[1] + ci[1, 1] * d[1] ** 2
    return np.exp(-0.5 * e) / (2 * np.pi * np.sqrt(np.linalg.det(cov)))


def cov_thermal(nbar):
    return np.eye(2) * (2 * nbar + 1) / 4


def cov_squeezed(r, theta=0.0, nbar=0.0):
    """squeezed (thermal) state: variances (2 nbar + 1) e^{-2r}/4 and e^{2r}/4 along the axes rotated by theta"""
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return R @ np.diag([np.exp(-2 * r), np.exp(2 * r)]) @ R.T * (2 * nbar + 1) / 4


# ------------------------------------------------------------------------------------------------- Bargmann amplitudes
def h_superpos(bx, cs, bs):
    """h for sum_k c_k |b_k> (coherent states):  h = sum conj(c_k) e^{conj(b_k) alpha - |b_k|^2/2}"""
    return sum(np.conj(c) * np.exp(np.conj(b) * bx.al - abs(b) ** 2 / 2) for c, b in zip(cs, bs))


def h_fock(bx, n, beta=0.0):
    """D(beta)|n>:  h = (alpha - beta)^n e^{conj(beta) alpha - |beta|^2/2} / sqrt(n!)"""
    return (bx.al - beta) ** n * np.exp(np.conj(beta) * bx.al - abs(beta) ** 2 / 2) / np.sqrt(factorial(n))


def h_poly(bx, zeros, gamma=0.0, b=0.0):
    """prod (alpha - a_k) e^{gamma alpha^2/2 + b alpha}, computed through logarithms"""
    lg = gamma * bx.al ** 2 / 2 + b * bx.al
    for a in zeros:
        lg = lg + np.log(bx.al - a + 1e-300)
    return np.exp(lg)


def Psi_from_h(bx, h):
    P = np.exp(-np.abs(bx.al) ** 2 / 2) * h / np.sqrt(np.pi)
    return P / np.sqrt(bx.I(np.abs(P) ** 2))


def landau(bx, Psi, J):
    """[Psi_0, ..., Psi_J],  Psi_{j+1} = d Psi_j - conj(alpha)/2 Psi_j  (spectral d)"""
    out = [Psi]
    for j in range(J):
        P = out[-1]
        out.append(bx.d(P) - np.conj(bx.al) / 2 * P)
    return out


# ------------------------------------------------------------------------------------------------- observables
class Obs:
    """everything the report uses, from a Husimi density q (and optionally the Wigner density W) on a box"""

    def __init__(self, bx, q, W=None, thr=1e-13):
        self.bx = bx
        self.q = q / bx.I(q)
        self.W = None if W is None else W / bx.I(W)
        self.ok = self.q > thr * self.q.max()
        qs = np.where(self.ok, self.q, 1.0)
        dq = bx.d(self.q)
        self.G = np.where(self.ok, dq / qs, 0)
        self.sz = self.G.real; self.sp = -self.G.imag
        self.sv = (self.sz + self.sp) / SQ2; self.sw = (self.sz - self.sp) / SQ2
        I = bx.I
        self.A = I(self.q * self.sw ** 2); self.B = I(self.q * self.sv ** 2); self.J = self.A + self.B
        lap = bx.dd(self.q, 1, 1).real
        self.Vm1 = np.where(self.ok, (lap * qs - np.abs(dq) ** 2) / qs ** 2, 0.0)        # V - 1 = d dbar ln q
        self.XV = I(self.q * self.Vm1 ** 2)
        self.X2 = I(np.where(self.ok, np.abs(bx.dd(self.q, 2, 0)) ** 2 / qs, 0))
        self.EVG2 = I(self.q * (1 + self.Vm1) * np.abs(self.G) ** 2)
        self.EG3 = I(self.q * np.abs(self.G) ** 3)

    def at_sigma(self, sg):
        """L's quantities at eye sigma (z = 2 sigma X)"""
        bx = self.bx; I = bx.I
        z = 2 * sg * bx.X
        phi0 = 1 - np.cos(z)
        Gam = 2 * I(self.q * self.sw ** 2 * (1 - phi0 / 4)) + 0.5 * I(self.q * self.sv ** 2 * phi0)
        Sp = I(self.q * np.sin(z) ** 2 * self.sp ** 2)
        return dict(z=z, phi0=phi0, Gamma=Gam, Sp=Sp)

    def gap(self, sg):
        """sigma J g_Q = (3A + B)/2 - int sbar_p X d^2alpha,  X = (sin z W) * g  (W needed)"""
        bx = self.bx
        t = sg / 2
        qp = bx.shiftY(self.q, t); qm = bx.shiftY(self.q, -t)
        ok = self.ok & (qp > 1e-13 * self.q.max()) & (qm > 1e-13 * self.q.max())
        sbar = np.where(ok, (np.log(np.where(ok, qp, 1)) - np.log(np.where(ok, qm, 1))) / (2 * sg * sg), 0)
        z = 2 * sg * bx.X
        Xf = bx.husimi(np.sin(z) * self.W)
        val = (3 * self.A + self.B) / 2 - bx.I(sbar * Xf)
        kick = -bx.I((sbar - self.sp / sg) * Xf)
        return val, kick, Xf

    def gap_classical(self, sg):
        """paper L's formula for the classical observer of the density W (only meaningful when W >= 0):
           sigma J g_L = 2A + E[s_p (f0(X_z) - f0(Y_z))],  f0(x) = x - sin x,  s_p = s~_p / sigma"""
        bx = self.bx
        z = 2 * sg * bx.X
        f0 = z - np.sin(z)
        N = bx.I(self.sp / sg * (bx.husimi(f0 * self.W) - f0 * self.q))
        return 2 * self.A + N


def W_fockmat(bx, c):
    """Wigner of the normalized vector sum_n c_n |n>:  W_{|m><n|} = (2/pi)(-1)^n sqrt(n!/m!) (2 conj(alpha))^{m-n} e^{-2|alpha|^2} L_n^{(m-n)}(4|alpha|^2)
       for m >= n (and the complex conjugate for m < n).  The orientation (conj(alpha), not alpha) was fixed by comparison with
       W_superpos for a coherent superposition truncated at 40 levels (agreement 3e-15)."""
    from scipy.special import eval_genlaguerre
    from math import sqrt
    c = np.asarray(c, complex); c = c / np.linalg.norm(c)
    a = bx.al; s4 = 4 * np.abs(a) ** 2; e2 = np.exp(-2 * np.abs(a) ** 2)
    W = np.zeros(a.shape, complex)
    for m in range(len(c)):
        for n in range(m + 1):
            if c[m] == 0 or c[n] == 0:
                continue
            base = (2 / np.pi) * (-1) ** n * sqrt(factorial(n) / factorial(m)) * (2 * np.conj(a)) ** (m - n) * e2 * eval_genlaguerre(n, m - n, s4)
            W += c[m] * np.conj(c[n]) * base
            if m != n:
                W += c[n] * np.conj(c[m]) * np.conj(base)
    return W.real


def h_fockvec(bx, c):
    """h for sum_n c_n |n>:  h = sum conj(c_n) alpha^n / sqrt(n!)"""
    from math import sqrt
    return sum(np.conj(cn) * bx.al ** n / sqrt(factorial(n)) for n, cn in enumerate(c))


def fock_coeffs_superpos(cs, bs, N):
    from math import sqrt
    c = np.array([sum(ck * np.exp(-abs(bk) ** 2 / 2) * bk ** n / sqrt(factorial(n)) for ck, bk in zip(cs, bs)) for n in range(N + 1)])
    return c / np.linalg.norm(c)
