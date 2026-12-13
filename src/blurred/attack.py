"""attack.py -- stage FF: try to break the candidate bounds before proving them.

Objectives are the ratios themselves (left side / right side), maximized directly.
Families
  MIX   non-negative mixtures of K Gaussian states (each det C >= hbar^2/4): varrho and F = (sin z W) * N_sigma are
        evaluated in closed form on the grid (no need to resolve W), so one evaluation is fast.
  FOCK  density matrices rho = L L^+ / tr in the Fock basis of a squeezed, rotated, displaced frame (N <= 6; pure N <= 8).
  seeds every state of the FE families A-E (evaluated first; the best ones seed the searches).
Global search: differential evolution (seeded + random population), then a local polish (Powell).
"""
import numpy as np
from math import factorial
from scipy.optimize import differential_evolution, minimize
import qgap as Q
import families as F
import ffcore as C

KEYS = ('r_R', 'r_Rw', 'r_Tw', 'r_N', 'r_N_thm', 'r_h', 'r_G', 'r_N3', 'r_tot', 'r_out')


# --- MIX: mixtures of Gaussian states -------------------------------------------------------------------
class Mix:
    ZMAX, PMAX, CMAX = 2.5, 2.0, 1.0

    def __init__(self, hb, sig, K=3, pts=3.5, L=10.0):
        self.hb, self.sig, self.K = hb, sig, K
        n = int(np.ceil(2 * L / (sig / pts) / 16.0)) * 16
        self.g = Q.Grid(n, L, L)
        self.dim = 6 * K
        self.bounds = [(0.0, 1.0)] * self.dim

    def decode(self, u):
        u = np.clip(np.asarray(u, float).reshape(self.K, 6), 0, 1)
        hb = self.hb
        w = 1e-3 + u[:, 0]
        mu = np.stack([self.ZMAX * (2 * u[:, 1] - 1), self.PMAX * (2 * u[:, 2] - 1)], 1)
        cb = (hb / 2) * (self.CMAX / (hb / 2)) ** u[:, 3]
        cs = (hb ** 2 / (4 * cb)) * (cb ** 2 / (hb ** 2 / 4)) ** u[:, 4]
        ph = np.pi * u[:, 5]
        Cs = []
        for b, s_, p in zip(cb, cs, ph):
            R = np.array([[np.cos(p), -np.sin(p)], [np.sin(p), np.cos(p)]])
            Cs.append(R @ np.diag([b, s_]) @ R.T)
        return w / w.sum(), mu, np.array(Cs)

    def encode(self, w, mu, Cs):
        """Inverse of decode (clipped) -- used to plant seeds."""
        hb = self.hb
        u = np.zeros((self.K, 6))
        w = np.asarray(w, float) / np.max(w)
        for k in range(self.K):
            ev, V = np.linalg.eigh(Cs[k])
            cb, cs = max(ev[1], hb / 2), ev[0]
            cs = max(cs, hb ** 2 / (4 * cb))
            u[k, 0] = np.clip(w[k] - 1e-3, 0, 1)
            u[k, 1] = (mu[k][0] / self.ZMAX + 1) / 2
            u[k, 2] = (mu[k][1] / self.PMAX + 1) / 2
            u[k, 3] = np.log(cb / (hb / 2)) / np.log(self.CMAX / (hb / 2))
            den = np.log(cb ** 2 / (hb ** 2 / 4))
            u[k, 4] = np.log(cs / (hb ** 2 / (4 * cb))) / den if den > 1e-12 else 0.0
            u[k, 5] = (np.arctan2(V[1, 1], V[0, 1]) % np.pi) / np.pi
        return np.clip(u, 0, 1).ravel()

    def fields(self, u, g=None):
        g = g or self.g
        w, mu, Cs = self.decode(u)
        sig = self.sig
        Y = np.stack([g.Z, g.P], -1)
        rho = np.zeros(g.Z.shape)
        Fs = np.zeros(g.Z.shape)
        I = np.eye(2)
        for wk, m, Ck in zip(w, mu, Cs):
            T = Ck + sig ** 2 * I
            Ti = np.linalg.inv(T)
            d = Y - m
            r = wk * np.exp(-0.5 * np.einsum('...i,ij,...j->...', d, Ti, d)) / (2 * np.pi * np.sqrt(np.linalg.det(T)))
            Gm = Ck @ Ti
            S = sig ** 2 * Ck @ Ti
            mz = m[0] + Gm[0, 0] * d[..., 0] + Gm[0, 1] * d[..., 1]
            rho += r
            Fs += r * np.sin(mz) * np.exp(-0.5 * S[0, 0])
        return g, rho, Fs

    def terms(self, u, full=True, fine=False):
        g = None
        if fine:
            n = int(np.ceil(2 * 12.0 / (self.sig / 5.5) / 16.0)) * 16
            g = Q.Grid(n, 12.0, 12.0)
        g, rho, Fs = self.fields(u, g)
        # the state must fit into the periodic box (a comb can run out of it and wrap around)
        edge = max(rho[0].max(), rho[-1].max(), rho[:, 0].max(), rho[:, -1].max()) / rho.max()
        # (the fields are not periodic: a jump at the edge spoils the spectral derivatives where varrho is tiny)
        if edge > (1e-12 if fine else 1e-10):
            raise ValueError('state does not fit into the box (edge %.1e)' % edge)
        return C.ff_from_fields(g, rho, Fs, self.sig, self.hb, full=full)

    def describe(self, u):
        w, mu, Cs = self.decode(u)
        out = []
        for wk, m, Ck in zip(w, mu, Cs):
            ev, V = np.linalg.eigh(Ck)
            out.append('w=%.3f centre=(%.2f,%.2f) var=(%.4f,%.4f) long axis=(%.2f,%.2f)' % (wk, m[0], m[1], ev[1], ev[0], V[0, 1], V[1, 1]))
        return out


# --- FOCK: density matrices in a squeezed, rotated, displaced Fock basis ---------------------------------
def wigner_rho_frame(Z, P, hb, rho, M, centre):
    Mi = np.linalg.inv(M)
    X = Mi[0, 0] * (Z - centre[0]) + Mi[0, 1] * (P - centre[1])
    Pp = Mi[1, 0] * (Z - centre[0]) + Mi[1, 1] * (P - centre[1])
    r2 = (X ** 2 + Pp ** 2) / hb
    zc = np.sqrt(2.0 / hb) * (X - 1j * Pp)
    ex = np.exp(-r2)
    W = np.zeros(Z.shape)
    N = rho.shape[0]
    for m in range(N):
        for n in range(m + 1):
            if abs(rho[m, n]) < 1e-14:
                continue
            Wmn = (-1) ** n * np.sqrt(factorial(n) / factorial(m)) * zc ** (m - n) * ex * Q._laguerre(n, m - n, 2 * r2)
            if m == n:
                W += rho[m, m].real * Wmn.real
            else:
                W += 2 * (rho[m, n] * Wmn).real
    return W / (np.pi * hb)


class Fock:
    def __init__(self, hb, sig, N=4, pure=False, pts=3.0, nsig=6.5, n_max=640):
        self.hb, self.sig, self.N, self.pure = hb, sig, N, pure
        self.nL = 2 * N if pure else N * N
        self.dim = 4 + self.nL
        self.bounds = [(-0.8, 1.6), (-np.pi / 2, np.pi / 2), (-1.0, 1.0), (-1.0, 1.0)] + [(-1.0, 1.0)] * self.nL
        self.grid_kw = dict(pts=pts, nsig=nsig, n_max=n_max)

    def rho_of(self, v):
        N = self.N
        if self.pure:
            c = v[:N] + 1j * v[N:]
            c = c / max(np.linalg.norm(c), 1e-12)
            return np.outer(c, np.conj(c))
        L = np.zeros((N, N), complex)
        idx = np.tril_indices(N)
        k = len(idx[0])
        L[idx] = v[:k]
        iu = np.tril_indices(N, -1)
        L[iu] += 1j * v[k:k + len(iu[0])]
        rho = L @ L.conj().T
        return rho / max(np.trace(rho).real, 1e-12)

    def state(self, u):
        u = np.asarray(u, float)
        r, th, cz, cp = u[:4]
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        M = R @ F.frame_vw(r)
        rho = self.rho_of(u[4:])
        N = self.N
        hb = self.hb
        cen = (cz, cp)
        Cf = np.eye(2) * hb / 2 * (2 * N - 1)
        fine = 2.0 * np.sqrt(hb / 2 / (2 * N - 1))
        return F.State('fock', lambda Z, P: wigner_rho_frame(Z, P, hb, rho, M, cen), M, [cen], Cf, fine, self.pure, None, 'B')

    def terms(self, u, full=True, fine=False):
        st = self.state(u)
        kw = dict(pts=5.5, nsig=9.0, zpts=3.5, n_max=1280) if fine else self.grid_kw
        g = F.auto_grid(st, self.hb, self.sig, **kw)
        W = st.W(g)
        O = Q.Observer(g, W, self.sig, self.hb)
        return C.ff_terms(O, full=full)

    def seed(self, coeffs=None, r=0.0, th=0.0, cen=(0.0, 0.0), rng=None):
        """Parameter vector of a pure state sum c_n |n> in the frame (r, th, cen)."""
        N = self.N
        c = np.zeros(N, complex)
        if coeffs is not None:
            c[:min(N, len(coeffs))] = np.asarray(coeffs, complex)[:N]
        if self.pure:
            v = np.concatenate([c.real, c.imag])
        else:
            L = np.zeros((N, N), complex)
            L[:, 0] = c
            L += 1e-3 * np.eye(N)
            idx = np.tril_indices(N)
            iu = np.tril_indices(N, -1)
            v = np.concatenate([L[idx].real, L[iu].imag])
        v = v / max(np.abs(v).max(), 1e-12)
        return np.concatenate([[r, th, cen[0], cen[1]], v])


# --- objective and search --------------------------------------------------------------------------------
class Objective:
    def __init__(self, fam, key, sign=+1.0, constraint=None):
        self.fam, self.key, self.sign, self.constraint = fam, key, sign, constraint
        self.best = (-np.inf, None)
        self.nev = 0
        self.full = False if key in ('r_R', 'r_Rw', 'r_Tw', 'r_H', 'J', 'J_over_max', 'r_out', 'r_tot', 'ratio') else ('noG' if key in ('r_h', 'r_h_nolog', 'r_N3') else True)

    def __call__(self, u):
        self.nev += 1
        try:
            t = self.fam.terms(u, full=self.full)
            val = self.sign * t[self.key]
            if self.constraint is not None:
                val -= self.constraint(t)
        except Exception:
            return 1e3
        if not np.isfinite(val):
            return 1e3
        if val > self.best[0]:
            self.best = (val, np.array(u, float))
        return -val


def search(fam, key, seeds=(), maxiter=40, popsize=12, seed=0, polish=300, constraint=None, sign=+1.0):
    rng = np.random.default_rng(seed)
    obj = Objective(fam, key, sign, constraint)
    lo = np.array([b[0] for b in fam.bounds]); hi = np.array([b[1] for b in fam.bounds])
    npop = max(popsize * fam.dim // 4, 24)
    pop = lo + (hi - lo) * rng.random((npop, fam.dim))
    for i, s_ in enumerate(seeds):
        if i < npop // 2:
            pop[i] = np.clip(s_, lo, hi)
    differential_evolution(obj, list(zip(lo, hi)), init=pop, maxiter=maxiter, tol=0, atol=0, polish=False, seed=seed,
                           mutation=(0.4, 0.9), recombination=0.8, updating='immediate')
    if polish and obj.best[1] is not None:
        minimize(obj, obj.best[1], method='Powell', bounds=list(zip(lo, hi)), options=dict(maxfev=polish, xtol=1e-4, ftol=1e-8))
    val, u = obj.best
    try:
        tf = fam.terms(u, full=True, fine=True)
    except ValueError:                       # fits the search box but not the stricter check of the fine grid
        tf = fam.terms(u, full=True, fine=False)
    return dict(key=key, value=float(val), fine=float(sign * tf[key]), u=u.tolist(), nev=obj.nev, terms={k: float(v) for k, v in tf.items() if np.isscalar(v)})


class Comb(Mix):
    """A comb of K equal Gaussian states on a line (an incoherent mixture): spacing d, direction, envelope, tooth shape.
    Classical ripples (papers F, L) are the states that need the logarithm in the chord inequality; a 3-part mixture
    cannot make them, so they get their own family."""

    def __init__(self, hb, sig, K=9, pts=3.5, L=10.0):
        Mix.__init__(self, hb, sig, K, pts, L)
        self.dim = 8
        self.bounds = [(0.0, 1.0)] * 8

    def decode(self, u):
        u = np.clip(np.asarray(u, float), 0, 1)
        hb, sig, K = self.hb, self.sig, self.K
        d = sig * 0.3 * (10.0) ** u[0]                      # spacing from 0.3 sigma to 3 sigma
        ang = np.pi * u[1]                                  # direction of the line
        env = 0.3 + 3.0 * u[2]                              # envelope width in units of K d / 4
        cb = (hb / 2) * (self.CMAX * 1.5 / (hb / 2)) ** u[3]
        cs = (hb ** 2 / (4 * cb)) * (cb ** 2 / (hb ** 2 / 4)) ** u[4]
        ph = np.pi * u[5]
        c0 = np.array([1.5 * (2 * u[6] - 1), 1.5 * (2 * u[7] - 1)])
        e = np.array([np.cos(ang), np.sin(ang)])
        js = np.arange(K) - (K - 1) / 2
        w = np.exp(-0.5 * (js / (env * K / 4)) ** 2)
        mu = c0[None, :] + js[:, None] * d * e[None, :]
        R = np.array([[np.cos(ph), -np.sin(ph)], [np.sin(ph), np.cos(ph)]])
        Ck = R @ np.diag([cb, cs]) @ R.T
        return w / w.sum(), mu, np.array([Ck] * K)

    def planted(self, d_over_st, K=None):
        """Teeth narrow along p (as narrow as Heisenberg allows for a z-width of 1), spaced d along p."""
        hb, sig = self.hb, self.sig
        st = np.sqrt(sig ** 2 - hb / 2)
        d = d_over_st * st
        u = np.zeros(8)
        u[0] = np.log10(d / (0.3 * sig))
        u[1] = 0.5                                           # along p
        u[2] = 1.0
        cb = self.CMAX * 1.5
        u[3] = 1.0
        u[4] = 0.0                                           # minimal uncertainty: cs = hbar^2/(4 cb)
        u[5] = 0.0                                           # long axis along z
        u[6] = u[7] = 0.5
        return u
