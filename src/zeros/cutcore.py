"""cutcore.py -- stage FH: the observer at and near the Heisenberg cut, computed pointwise from Bargmann functions.

Phase space (z, p), alpha = (z + i p)/sqrt(2 hbar).  A pure state is given by an entire function h(alpha) with
    Q(z, p) = N exp(-|alpha|^2) |h(alpha)|^2          (Husimi function, int Q dz dp = 1),
    h(alpha) = sum_t c_t P_t(alpha) exp(gamma_t alpha^2 / 2 + b_t alpha)   (polynomial P_t, |gamma_t| < 1).
(For psi = sum c_n |n>, h(alpha) = sum conj(c_n) alpha^n / sqrt(n!).)  Mixed states are weighted sums of pure ones.

At the cut (sigma^2 = hbar/2) the observer sees varrho = Q exactly.  Everything is computed from h, h', h'':
    ln Q = ln N - |alpha|^2 + 2 Re ln h,
    d_z ln Q = -z/hbar + 2 Re(k u),  d_p ln Q = -p/hbar - 2 k Im u,   u = h'/h,  k = 1/sqrt(2 hbar),
    d_zz ln Q = -1/hbar + 2 k^2 Re u',  d_pp ln Q = -1/hbar - 2 k^2 Re u',  d_zp ln Q = -2 k^2 Im u',  u' = h''/h - u^2.
The blurred quantum flux F = (sin z W) * N_{hbar/2} is, by a Fourier computation (report, Sec. 1),
    F(y) = N exp(-hbar/8) exp(-|alpha|^2) Im[ e^{i y_z / 2} h(alpha_+) conj(h(alpha_-)) ],
    alpha_+- = (y_z + i (y_p +- hbar/2)) / sqrt(2 hbar)            (Bargmann function at two points).
Below the cut (sigma^2 = hbar/2 + st2) everything is the Gaussian average over y + sqrt(st2) xi (Gauss-Hermite).

Integration: a uniform cell-centred grid times a smooth cut-off chi that vanishes near the zeros of h, plus polar
quadrature (log-graded radius) on discs around each zero for (1 - chi) f.  This integrates the r^-a singularities
of the cut accurately; `grid_only=True` gives the plain grid sum (to show convergence / divergence with the mesh).
"""
import numpy as np
from math import factorial, comb

SQ2 = np.sqrt(2.0)


# --------------------------------------------------------------------------------------------------
class Pure:
    """A pure state from Bargmann terms [(c, poly_coeffs_low_to_high, gamma, b), ...]."""

    def __init__(self, hbar, terms, name=''):
        self.hb, self.name = hbar, name
        self.k = 1.0 / np.sqrt(2 * hbar)
        self.terms = [(complex(t[0]), np.asarray(t[1], complex), complex(t[2]), complex(t[3]), complex(t[4]) if len(t) > 4 else 0j)
                      for t in terms]
        self.lnN = 0.0
        self.lnN = -np.log(self._mass())
        self.zeros = self._find_zeros()

    # h, h', h'' up to a common real scale e^m
    def h012(self, al):
        al = np.asarray(al, complex)
        ex = [g * al ** 2 / 2 + b * al for c, P, g, b, s0 in self.terms]
        m = np.max(np.stack([e.real for e in ex]), axis=0)
        h0 = np.zeros_like(al); h1 = np.zeros_like(al); h2 = np.zeros_like(al)
        for (c, P, g, b, s0), e in zip(self.terms, ex):
            E = c * np.exp(e - m)
            x = al - s0
            P0 = np.polyval(P[::-1], x)
            dP = np.polynomial.polynomial.polyder(P) if len(P) > 1 else np.zeros(1, complex)
            d2P = np.polynomial.polynomial.polyder(dP) if len(dP) > 1 else np.zeros(1, complex)
            P1 = np.polyval(dP[::-1], x); P2 = np.polyval(d2P[::-1], x)
            L = g * al + b
            h0 += E * P0
            h1 += E * (P1 + P0 * L)
            h2 += E * (P2 + 2 * P1 * L + P0 * (g + L ** 2))
        return m, h0, h1, h2

    def alpha(self, z, p):
        return (np.asarray(z) + 1j * np.asarray(p)) * self.k

    def lnQ(self, z, p):
        al = self.alpha(z, p)
        m, h0, _, _ = self.h012(al)
        return self.lnN - np.abs(al) ** 2 + 2 * m + np.log(np.abs(h0) ** 2 + 1e-300)

    def derivs(self, z, p):
        """ln Q, grad ln Q (z, p), Hessian of ln Q (zz, zp, pp)."""
        k = self.k
        al = self.alpha(z, p)
        m, h0, h1, h2 = self.h012(al)
        h0s = np.where(np.abs(h0) < 1e-280, 1e-280, h0)
        u = h1 / h0s
        up = h2 / h0s - u ** 2
        lnq = self.lnN - np.abs(al) ** 2 + 2 * m + np.log(np.abs(h0) ** 2 + 1e-300)
        sz = -np.real(z) / self.hb + 2 * k * u.real
        sp = -np.real(p) / self.hb - 2 * k * u.imag
        hzz = -1 / self.hb + 2 * k * k * up.real
        hpp = -1 / self.hb - 2 * k * k * up.real
        hzp = -2 * k * k * up.imag
        return lnq, sz, sp, hzz, hzp, hpp

    def F(self, z, p):
        """(sin z W) * N_{hbar/2} at (z, p)."""
        hb, k = self.hb, self.k
        al = self.alpha(z, p)
        ap = (z + 1j * (p + hb / 2)) * k
        am = (z + 1j * (p - hb / 2)) * k
        mp, hp, _, _ = self.h012(ap)
        mm, hm, _, _ = self.h012(am)
        return np.exp(self.lnN - hb / 8 - np.abs(al) ** 2 + mp + mm) * np.imag(np.exp(0.5j * z) * hp * np.conj(hm))

    def Fcos(self, z, p):
        hb, k = self.hb, self.k
        al = self.alpha(z, p)
        ap = (z + 1j * (p + hb / 2)) * k
        am = (z + 1j * (p - hb / 2)) * k
        mp, hp, _, _ = self.h012(ap)
        mm, hm, _, _ = self.h012(am)
        return np.exp(self.lnN - hb / 8 - np.abs(al) ** 2 + mp + mm) * np.real(np.exp(0.5j * z) * hp * np.conj(hm))

    # ---- support
    RSCAN = 7.0

    def box(self, n=241):
        """Box containing the Husimi mass (scan of a large square; Q is negligible below 1e-17 of its maximum)."""
        R = self.RSCAN
        for _ in range(3):
            z = np.linspace(-R, R, n); p = np.linspace(-R, R, n)
            Z, P = np.meshgrid(z, p, indexing='ij')
            q = self.lnQ(Z, P)
            keep = q > q.max() + np.log(1e-17)
            if not (keep[0, :].any() or keep[-1, :].any() or keep[:, 0].any() or keep[:, -1].any()):
                break
            R *= 1.6
        pad = 2 * (z[1] - z[0])
        return (Z[keep].min() - pad, Z[keep].max() + pad, P[keep].min() - pad, P[keep].max() + pad)

    def _mass(self):
        z0, z1, p0, p1 = self.box()
        n = 500
        z = np.linspace(z0, z1, n); p = np.linspace(p0, p1, n)
        Z, P = np.meshgrid(z, p, indexing='ij')
        return float(np.exp(self.lnQ(Z, P)).sum() * (z[1] - z[0]) * (p[1] - p[0]))

    def _find_zeros(self):
        """Zeros of h inside the region where Q carries mass (Newton from local minima of Q on a grid)."""
        z0, z1, p0, p1 = self.box()
        n = 300
        z = np.linspace(z0, z1, n); p = np.linspace(p0, p1, n)
        Z, P = np.meshgrid(z, p, indexing='ij')
        q = self.lnQ(Z, P)
        qmax = q.max()
        loc = np.ones_like(q, bool)
        for dz in (-1, 0, 1):
            for dp in (-1, 0, 1):
                if dz or dp:
                    loc &= q <= np.roll(np.roll(q, dz, 0), dp, 1)
        loc[[0, -1], :] = False; loc[:, [0, -1]] = False
        loc &= q < qmax + np.log(0.2)
        cand = self.alpha(Z[loc], P[loc])
        zs = []
        for a in cand:
            for _ in range(60):
                m, h0, h1, _ = self.h012(np.array([a]))
                if abs(h1[0]) == 0:
                    break
                step = h0[0] / h1[0]
                a = a - step
                if abs(step) < 1e-14:
                    break
            m, h0, h1, _ = self.h012(np.array([a]))
            if abs(h0[0]) < 1e-9 * max(1.0, abs(h1[0])):
                x = (a.real / self.k, a.imag / self.k)
                lq_near = self.lnQ(np.array([x[0] + 0.3 * np.sqrt(self.hb)]), np.array([x[1]]))[0]
                if lq_near > qmax + np.log(1e-15) and all(np.hypot(x[0] - y[0], x[1] - y[1]) > 1e-6 for y in zs):
                    zs.append(x)
        return zs

    def lapQ_at_zeros(self):
        """Laplacian of Q at each zero: 4 C0 with Q ~ C0 r^2;  C0 = N e^{-|a0|^2} |h'(a0)|^2 k^2."""
        out = []
        for x in self.zeros:
            a = self.alpha(x[0], x[1])
            m, h0, h1, _ = self.h012(np.array([a]))
            C0 = np.exp(self.lnN - abs(a) ** 2 + 2 * m) * abs(h1[0]) ** 2 * self.k ** 2
            out.append(4 * C0)
        return np.array(out)


class State:
    """Weighted mixture of pure states (weights sum to 1)."""

    def __init__(self, hbar, comps, name='', family=''):
        self.hb, self.name, self.family = hbar, name, family
        w = np.array([c[0] for c in comps], float)
        self.w = w / w.sum()
        self.pures = [c[1] for c in comps]
        self.zeros = self.pures[0].zeros if len(self.pures) == 1 else []

    def box(self):
        bs = [p.box() for p in self.pures]
        return (min(b[0] for b in bs), max(b[1] for b in bs), min(b[2] for b in bs), max(b[3] for b in bs))

    def lapQ_at_zeros(self):
        return self.pures[0].lapQ_at_zeros() if len(self.pures) == 1 else np.array([])

    # Q and its log-derivatives (the cut)
    def fields_Q(self, z, p):
        if len(self.pures) == 1:
            lnq, sz, sp, hzz, hzp, hpp = self.pures[0].derivs(z, p)
            return np.exp(lnq), sz, sp, hzz, hzp, hpp
        Ls = [pu.derivs(z, p) for pu in self.pures]
        lq = np.stack([np.log(wj) + L[0] for wj, L in zip(self.w, Ls)])
        mx = lq.max(0)
        pi = np.exp(lq - mx); Qs = pi.sum(0); pi /= Qs
        q = np.exp(mx) * Qs
        sz = sum(pi[j] * Ls[j][1] for j in range(len(Ls)))
        sp = sum(pi[j] * Ls[j][2] for j in range(len(Ls)))
        mzz = sum(pi[j] * (Ls[j][3] + Ls[j][1] ** 2) for j in range(len(Ls)))
        mzp = sum(pi[j] * (Ls[j][4] + Ls[j][1] * Ls[j][2]) for j in range(len(Ls)))
        mpp = sum(pi[j] * (Ls[j][5] + Ls[j][2] ** 2) for j in range(len(Ls)))
        return q, sz, sp, mzz - sz ** 2, mzp - sz * sp, mpp - sp ** 2

    def lnQ(self, z, p):
        if len(self.pures) == 1:
            return self.pures[0].lnQ(z, p)
        lq = np.stack([np.log(wj) + pu.lnQ(z, p) for wj, pu in zip(self.w, self.pures)])
        mx = lq.max(0)
        return mx + np.log(np.exp(lq - mx).sum(0))

    def F(self, z, p):
        return sum(wj * pu.F(z, p) for wj, pu in zip(self.w, self.pures))

    # varrho = Q * N(st2) and its log-derivatives (below the cut)
    def fields(self, z, p, st2=0.0, ngh=16):
        if st2 <= 0:
            return self.fields_Q(z, p)
        x, wx = np.polynomial.hermite_e.hermegauss(ngh)
        wx = wx / wx.sum()
        s = np.sqrt(st2)
        r = 0.0; rz = 0.0; rp = 0.0; rzz = 0.0; rzp = 0.0; rpp = 0.0
        for xi, wi in zip(x, wx):
            for xj, wj in zip(x, wx):
                q, sz, sp, hzz, hzp, hpp = self.fields_Q(z + s * xi, p + s * xj)
                ww = wi * wj * q
                r = r + ww; rz = rz + ww * sz; rp = rp + ww * sp
                rzz = rzz + ww * (hzz + sz * sz); rzp = rzp + ww * (hzp + sz * sp); rpp = rpp + ww * (hpp + sp * sp)
        r = np.maximum(r, 1e-300)
        sz, sp = rz / r, rp / r
        return r, sz, sp, rzz / r - sz ** 2, rzp / r - sz * sp, rpp / r - sp ** 2

    def F_blur(self, z, p, st2=0.0, ngh=16):
        if st2 <= 0:
            return self.F(z, p)
        x, wx = np.polynomial.hermite_e.hermegauss(ngh)
        wx = wx / wx.sum()
        s = np.sqrt(st2)
        return sum(wi * wj * self.F(z + s * xi, p + s * xj) for xi, wi in zip(x, wx) for xj, wj in zip(x, wx))

    def lnrho(self, z, p, st2=0.0, ngh=16):
        if st2 <= 0:
            return self.lnQ(z, p)
        return np.log(self.fields(z, p, st2, ngh)[0])


# --------------------------------------------------------------------------------------------------
def _chi(r, r1):
    """Smooth cut-off: 0 for r <= r1/2, 1 for r >= r1 (C^infinity)."""
    t = np.clip((r - r1 / 2) / (r1 / 2), 0.0, 1.0)
    f = lambda x: np.where(x > 0, np.exp(-1.0 / np.maximum(x, 1e-300)), 0.0)
    return f(t) / (f(t) + f(1 - t))


class Integrator:
    """int f(z, p) dz dp over the box, with polar refinement around the given points (zeros of Q)."""

    def __init__(self, box, zeros, h, r1=None, nr=80, nth=64, r_in=1e-9, grid_only=False, offset=0.37, excise=0.0):
        self.box, self.zeros, self.h = box, list(zeros), h
        z0, z1, p0, p1 = box
        nz = int(np.ceil((z1 - z0) / h)); npp = int(np.ceil((p1 - p0) / h))
        self.z = z0 + (np.arange(nz) + offset) * h
        self.p = p0 + (np.arange(npp) + offset) * h
        self.grid_only, self.excise = grid_only, excise
        if self.zeros and not grid_only:
            if r1 is None:
                d = [np.hypot(a[0] - b[0], a[1] - b[1]) for i, a in enumerate(self.zeros) for b in self.zeros[i + 1:]]
                r1 = min(0.45 * min(d), 8 * h) if d else 8 * h
            self.r1 = max(r1, 4 * h)
            # polar nodes: log-graded radius in (r_in, r1), Gauss-Legendre in t = ln r
            t, wt = np.polynomial.legendre.leggauss(nr)
            a, b = np.log(r_in), np.log(self.r1)
            self.rt = np.exp(0.5 * (b - a) * t + 0.5 * (b + a)); self.wr = 0.5 * (b - a) * wt * self.rt ** 2  # dr = r dt, area r dr
            self.th = 2 * np.pi * (np.arange(nth) + 0.5) / nth; self.wth = 2 * np.pi / nth
        else:
            self.r1 = None

    def chi(self, Z, P):
        c = np.ones_like(Z)
        if self.r1 is None:
            return c
        for a in self.zeros:
            c = c * _chi(np.hypot(Z - a[0], P - a[1]), self.r1)
        return c

    def mask_excise(self, Z, P):
        m = np.ones_like(Z, bool)
        for a in self.zeros:
            m &= np.hypot(Z - a[0], P - a[1]) > self.excise
        return m

    def __call__(self, fun, chunk=200):
        """fun(Z, P) -> dict of integrand arrays; returns dict of integrals."""
        out = {}
        for i0 in range(0, len(self.z), chunk):
            Z, P = np.meshgrid(self.z[i0:i0 + chunk], self.p, indexing='ij')
            vals = fun(Z, P)
            wgt = self.chi(Z, P) * self.h * self.h
            if self.excise > 0:
                wgt = wgt * self.mask_excise(Z, P)
            for key, v in vals.items():
                out[key] = out.get(key, 0.0) + float(np.sum(np.where(wgt > 0, v, 0.0) * wgt))
        if self.r1 is not None:
            for a in self.zeros:
                R, TH = np.meshgrid(self.rt, self.th, indexing='ij')
                if self.excise > 0:
                    keepr = self.rt > self.excise
                    R, TH = R[keepr], TH[keepr]
                    wr = np.meshgrid(self.wr[keepr], self.th, indexing='ij')[0]
                else:
                    wr = np.meshgrid(self.wr, self.th, indexing='ij')[0]
                Z = a[0] + R * np.cos(TH); P = a[1] + R * np.sin(TH)
                vals = fun(Z, P)
                wgt = (1 - self.chi(Z, P)) * wr * self.wth
                for key, v in vals.items():
                    out[key] = out.get(key, 0.0) + float(np.sum(v * wgt))
        return out


# --------------------------------------------------------------------------------------------------
PS = (1.0, 4 / 3, 1.5, 5 / 3, 1.75, 2.0)


def observe(st, h=None, st2=0.0, ps=PS, qs=(2.0, 7 / 3, 3.0, 3.5, 4.0), dynamic=True, grid_only=False, excise=0.0, ngh=16,
            r_in=1e-9, extra=None):
    """All static and dynamic quantities for state st at sigma^2 = hbar/2 + st2."""
    hb = st.hb
    sig2 = hb / 2 + st2
    sig = np.sqrt(sig2)
    if h is None:
        h = sig / 14
    box = st.box()
    zeros = st.zeros
    if len(zeros) > 1:
        dmin = min(np.hypot(a[0] - b[0], a[1] - b[1]) for i, a in enumerate(zeros) for b in zeros[i + 1:])
        h = min(h, 0.45 * dmin / 4.5)
    if st2 > 0 and r_in == 1e-9:
        r_in = 1e-3 * np.sqrt(st2)          # below the cut the integrands are smooth on the scale sigma~: start the polar grid there
    I = Integrator(box, zeros, h, grid_only=grid_only, excise=excise, r_in=r_in)

    def fun(Z, P):
        rho, sz, sp, hzz, hzp, hpp = st.fields(Z, P, st2, ngh)
        rho = np.maximum(rho, 0.0)
        tz, tp = sig * sz, sig * sp
        tv, tw = (tz + tp) / SQ2, (tz - tp) / SQ2
        Dp = sig2 * (hpp + 0.5 * sp ** 2)
        Wzz = sig2 * (hzz + sz ** 2)
        Htf = sig2 * np.sqrt(hzz ** 2 + 2 * hzp ** 2 + hpp ** 2)      # Frobenius norm of Htilde = -sigma^2 Hess ln rho
        lam = sig2 * (-0.5 * (hzz + hpp) + np.sqrt(0.25 * (hzz - hpp) ** 2 + hzp ** 2))
        sn, cs = np.sin(Z), np.cos(Z)
        phi0 = 1 - cs
        d = dict(mass=rho, A=rho * tw ** 2, B=rho * tv ** 2, Iz=rho * tz ** 2, Ip=rho * tp ** 2,
                 Sp=rho * sn ** 2 * tp ** 2, ms=rho * sn ** 2, A0=rho * tw ** 2 * (1 - 0.25 * phi0), N0=0.5 * rho * tv ** 2 * phi0,
                 lhsIT=sig * rho * cs * tp ** 2, rhsIT=2 * SQ2 * rho * sn * Dp * tw, E2=0.5 * sig * rho * tp * sn * Wzz,
                 Dp2=rho * Dp ** 2, sDp2=rho * sn ** 2 * Dp ** 2, Xi2=rho * Wzz ** 2,
                 lammax_pos=rho * np.maximum(lam - 1, 0.0))
        for p_ in ps:
            d['Dp_%g' % p_] = rho * np.abs(Dp) ** p_
            d['sDp_%g' % p_] = rho * np.abs(sn * Dp) ** p_
            d['Wzz_%g' % p_] = rho * np.abs(Wzz) ** p_
            d['Ht_%g' % p_] = rho * Htf ** p_
        for q_ in qs:
            d['tw_%g' % q_] = rho * np.abs(tw) ** q_
            d['tp_%g' % q_] = rho * np.abs(tp) ** q_
            d['t_%g' % q_] = rho * (tz ** 2 + tp ** 2) ** (q_ / 2)
        if dynamic and st2 <= 0:
            F = st.F(Z, P)
            lp = st.lnQ(Z, P + hb / 2); lm = st.lnQ(Z, P - hb / 2)
            sbar = (lp - lm) / hb
            d['sF'] = sp * F
            d['sbarF'] = sbar * F
            d['Nhat'] = np.abs(sbar - sp) * np.exp(0.5 * (lp + lm))         # two-point bound: |F| <= sqrt(Q+ Q-)
            d['Fabs'] = np.abs(F)
            d['F2rho'] = np.where(rho > 0, F ** 2 / np.maximum(rho, 1e-300), 0.0)
            for p_ in (1.2, 4 / 3, 1.5, 5 / 3, 1.75):
                d['Fr_%g' % p_] = np.where(rho > 0, np.abs(F) ** p_ / np.maximum(rho, 1e-300) ** (p_ - 1), 0.0)
            for q_ in (2.0, 3.0, 4.0, 6.0):
                d['dsb_%g' % q_] = rho * np.abs(sig * (sbar - sp)) ** q_
        if extra is not None:
            d.update(extra(Z, P, rho, sz, sp, hzz, hzp, hpp))
        return d

    R = I(fun)
    m = R['mass']
    out = {k: v / m for k, v in R.items()}
    out['mass'] = m
    out['sigma'], out['hbar'], out['st2'], out['h'] = sig, hb, st2, h
    J = out['A'] + out['B']
    out['J'] = J
    out['Gamma'] = 2 * out['A0'] + out['N0']
    if dynamic and st2 <= 0:
        sJgW = 1.5 * out['A'] + 0.5 * out['B'] - out['sF']
        sJgQ = 1.5 * out['A'] + 0.5 * out['B'] - out['sbarF']
        out['sJg_W'], out['sJg_Q'] = sJgW, sJgQ
        out['N_Moyal'] = sJgQ - sJgW
        out['Rprime'] = sJgW - out['Gamma'] - out['E2']
        out['g_Q'] = sJgQ / (sig * J)
        out['r_R0'] = abs(out['Rprime']) / (sig2 * np.sqrt(J))
        out['N_over_Gamma'] = abs(out['N_Moyal']) / out['Gamma']
        out['Nhat'] = R['Nhat'] / m
    out['nzeros'] = len(zeros)
    out['lapQ0'] = float(np.sum(st.lapQ_at_zeros())) if len(st.pures) == 1 else 0.0
    return out


# --------------------------------------------------------------------------------------------------
# state constructors
def fock_coeffs_to_poly(c):
    """psi = sum c_n |n>  ->  h(alpha) = sum conj(c_n) alpha^n / sqrt(n!)."""
    return [np.conj(cn) / np.sqrt(factorial(n)) for n, cn in enumerate(c)]


def term(c, P, gamma=0.0, a0=0.0):
    """Bargmann term of h0(alpha - a0) e^{conj(a0) alpha - |a0|^2/2} with h0 = c P(alpha) e^{gamma alpha^2/2}
    (the displaced version of h0; P given low to high and evaluated at alpha - a0)."""
    return (c * np.exp(gamma * a0 ** 2 / 2 - abs(a0) ** 2 / 2), np.asarray(P, complex), gamma, np.conj(a0) - gamma * a0, a0)


def pure(hb, terms, name='', family=''):
    return State(hb, [(1.0, Pure(hb, terms, name))], name, family)


def mixed(hb, wterms, name='', family=''):
    return State(hb, [(w, Pure(hb, t, name)) for w, t in wterms], name, family)


def alpha_of(hb, z, p):
    return (z + 1j * p) / np.sqrt(2 * hb)
