"""Stage FJ: a small library written from scratch for the line-by-line check of stage FI.
It does NOT import any FI/FH code.  Everything is done on a midpoint grid in the Bargmann plane
alpha = (z + i p)/(2 sigma)  (cut: sigma^2 = hbar/2), with closed-form derivatives of
    h(alpha) = prod_k (alpha - a_k) * exp(gamma alpha^2/2 + b alpha).
Landau amplitudes  Psi_j = e^{-|alpha|^2/2} (d - conj(alpha))^j h / (sqrt(pi) ||h||)
                         = e^{-|alpha|^2/2} sum_k C(j,k) (-conj alpha)^{j-k} h^{(k)} / norm .
Mixed states: lists of (weight, Pure)."""
import numpy as np
from math import comb, factorial


class Pure:
    def __init__(self, roots=(), gamma=0.0, b=0.0):
        self.roots = np.array(roots, dtype=complex)
        self.gamma = complex(gamma); self.b = complex(b)
        self.P = np.poly(self.roots) if len(self.roots) else np.array([1.0 + 0j])
        self.norm = None

    def raw(self, al, J):
        """unnormalized amplitudes psi_0..psi_J at the points al (any shape)"""
        al = np.asarray(al, dtype=complex)
        K = J
        lin = self.gamma * al + self.b
        e = [np.ones_like(al), lin]
        for m in range(1, K):
            e.append(lin * e[m] + m * self.gamma * e[m - 1])          # E^{(m)} = E * e_m
        Pd = [np.polyval(np.polyder(self.P, i), al) if i <= len(self.P) - 1 else np.zeros_like(al) for i in range(K + 1)]
        hk = [sum(comb(k, i) * Pd[i] * e[k - i] for i in range(k + 1)) for k in range(K + 1)]   # h^{(k)} / E
        w = np.exp(self.gamma * al ** 2 / 2 + self.b * al - np.abs(al) ** 2 / 2)
        ac = np.conj(al)
        return [w * sum(comb(j, k) * (-ac) ** (j - k) * hk[k] for k in range(j + 1)) for j in range(J + 1)]

    def set_norm(self, grid):
        psi0 = self.raw(grid.al, 0)[0]
        self.norm = np.sqrt((np.abs(psi0) ** 2).sum() * grid.dA)

    def amps(self, al, J):
        return [x / self.norm for x in self.raw(al, J)]


class Super:
    """superposition  h = sum_i c_i h_i  of Pure pieces (the amplitudes Psi_j are linear in h)"""

    def __init__(self, parts):
        self.parts = [(complex(c), p) for c, p in parts]
        self.roots = np.array([], dtype=complex)          # zeros not known in closed form
        self.norm = None

    def raw(self, al, J):
        out = None
        for c, p in self.parts:
            r = p.raw(al, J)
            out = [c * x for x in r] if out is None else [o + c * x for o, x in zip(out, r)]
        return out

    set_norm = Pure.set_norm
    amps = Pure.amps


class Grid:
    def __init__(self, L, h):
        n = int(round(2 * L / h))
        x = (np.arange(n) - n / 2 + 0.5) * h
        self.x = x; self.h = h; self.n = n; self.dA = h * h
        self.X, self.Y = np.meshgrid(x, x, indexing='ij')
        self.al = self.X + 1j * self.Y

    def integ(self, f):
        return f.sum() * self.dA


class State:
    """mixture sum_i w_i |psi_i><psi_i| (pure state: one component)"""

    def __init__(self, comps, grid):
        tot = sum(w for w, _ in comps)
        self.comps = [(w / tot, p) for w, p in comps]
        self.grid = grid
        for _, p in self.comps:
            p.set_norm(grid)
        self.pure = len(self.comps) == 1

    def vec(self, al, J):
        """array [ncomp, J+1, ...] of sqrt(w_i) Psi^i_j"""
        return np.array([[np.sqrt(w) * a for a in p.amps(al, J)] for w, p in self.comps])

    def roots(self):
        return self.comps[0][1].roots if self.pure else np.array([], dtype=complex)


def Bjl(V, j, l):
    """B_{jl} = <Psi_l, Psi_j> = sum_i Psi^i_j conj(Psi^i_l)"""
    return (V[:, j] * np.conj(V[:, l])).sum(axis=0)


def fields(st, J, al=None):
    al = st.grid.al if al is None else al
    V = st.vec(al, J)
    q = Bjl(V, 0, 0).real
    pos = q > 1e-200 * q.max()                         # far out in the tails q underflows; there the score is set to 0
    G = np.where(pos, Bjl(V, 1, 0) / np.where(pos, q, 1.0), 0.0)
    return V, q, G


def lnplus_kernel_cell_const():
    """average of ln(1/r) over the unit square cell centred at 0 (for the log-singular kernel on a grid)"""
    from scipy import integrate
    val, _ = integrate.dblquad(lambda y, x: -0.5 * np.log(x * x + y * y), 0, 0.5, 0, 0.5)
    return 4 * val


def I_j(j, R):
    from scipy import integrate
    val, _ = integrate.quad(lambda r: r ** (2 * j + 1) * np.exp(-r * r) * np.log(R / r), 0, R, epsabs=1e-14, epsrel=1e-13)
    return val


def K_jl(j, l, t):
    from scipy import integrate
    P = lambda u: (1 + u) ** j * (1 - u) ** l + (1 - u) ** j * (1 + u) ** l
    val, _ = integrate.quad(lambda u: np.exp(-t * t * u * u) * P(u) - 2, 0, 1, epsabs=1e-13, epsrel=1e-12)
    return np.exp(-t * t) * t ** (j + l + 1) * val
