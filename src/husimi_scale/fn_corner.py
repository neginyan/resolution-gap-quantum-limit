"""Stage FN: the corner states with the gap computed directly, down to sigma = 1e-4 (stage FM went to 1e-3).  New engine.

State: rho = (1 - eps) rho_t + eps rho_c,  rho_t a Gaussian pedestal (Wigner mean mu, covariance C; as wide as (H2) allows),
rho_c a localized non-classical pure state.  The pedestal's contributions are computed in CLOSED FORM from the Gaussian
characteristic function (FM integrated them on a coarse grid):
   Husimi of the pedestal: N(mu, S), S = C + I/4;   s~ = (1/2) grad ln q = -(1/2) S^{-1}(x - mu)   (x = (X, Y), z = 2 sigma X)
   E[(x-mu)^T M (x-mu) cos(k.x)] = Re{[tr(M S) - k^T S M S k] e^{i k.mu - k^T S k/2}}
   int s_p X (pedestal alone) = (1/sigma) E_W[sin(k.x) s~_p(x)] = (1/sigma) a^T C k cos(k.mu) e^{-k^T C k/2},  k = (2 sigma, 0), s~_p = a.(x - mu)
   (sbar_p = s_p exactly for a Gaussian; (sin z W_t)*g = Im[e^{i k.mu - k^T C k/2} N(y; mu + i C k, C + I/4)])
The differences [F(state) - (1 - eps) F(pedestal)] are integrated on a local box around the component (they decay there).
Validation: against the full-grid engine of stage FL (flgrid.Obs) and against p-symmetric states (g_Q = 1/sigma exactly).
Reported: |sigma J g_Q/Gamma - 1| / sigma;  theorem R (psi form and own-zeta form);  the inside bracket b(J, sigma).
usage: python3 fn_corner.py out.json [--quick]"""
import sys, json, time, numpy as np
from math import pi, sqrt, log, cosh
from types import SimpleNamespace
from scipy import optimize
from flgrid import Box, Obs, W_gauss, W_fock, W_superpos, cov_squeezed
import fnlib as m

quick = '--quick' in sys.argv
outf = next((a for a in sys.argv[1:] if not a.startswith('--')), 'fn_corner.json')
t0 = time.time()
OK = True
rows = []
SQ2 = sqrt(2.0)
EV = np.array([1, -1]) / SQ2       # s~_v = (s_z + s_p)/sqrt2, s~_w = (s_z - s_p)/sqrt2 ; as vectors acting on (s_z, s_p)


class Ped:
    def __init__(self, mu, C):
        self.mu = np.array([mu.real, mu.imag]); self.muc = mu
        self.C = np.asarray(C, float); self.S = self.C + 0.25 * np.eye(2); self.Si = np.linalg.inv(self.S)

    def score_mat(self):
        """s~ = L (x - mu):  rows (s_z, s_p) = -(1/2) S^{-1}"""
        return -0.5 * self.Si

    def Eq(self, M, k):
        """E_q[(x-mu)^T M (x-mu) e^{i k.x}] for the pedestal's Husimi density"""
        S = self.S
        return (np.trace(M @ S) - k @ S @ M @ S @ k) * np.exp(1j * k @ self.mu - 0.5 * k @ S @ k)

    def closed(self, sg):
        Lm = self.score_mat()
        e = {'z': np.array([1.0, 0.0]), 'p': np.array([0.0, 1.0]), 'v': np.array([1.0, 1.0]) / SQ2, 'w': np.array([1.0, -1.0]) / SQ2}
        quad = lambda u: np.outer(Lm.T @ u, Lm.T @ u)                         # (u.s~)^2 = (x-mu)^T [L^T u u^T L] (x-mu)
        k0 = np.zeros(2); k1 = np.array([2 * sg, 0.0]); k2 = np.array([4 * sg, 0.0])
        A = self.Eq(quad(e['w']), k0).real; B = self.Eq(quad(e['v']), k0).real
        Ewc = self.Eq(quad(e['w']), k1).real; Evc = self.Eq(quad(e['v']), k1).real
        Gam = 1.5 * A + 0.5 * Ewc + 0.5 * B - 0.5 * Evc
        Epp = self.Eq(quad(e['p']), k0).real; Epp2 = self.Eq(quad(e['p']), k2).real
        Sp = 0.5 * Epp - 0.5 * Epp2
        a = Lm.T @ e['p']                                                     # s~_p = a.(x - mu)
        flux = (a @ self.C @ k1) * np.cos(k1 @ self.mu) * np.exp(-0.5 * k1 @ self.C @ k1) / sg
        return dict(A=A, B=B, J=A + B, Gamma=Gam, Sp=Sp, flux=flux)

    def fields(self, X, Y, sg):
        dx = X - self.mu[0]; dy = Y - self.mu[1]
        Si = self.Si
        lnq = -0.5 * (Si[0, 0] * dx * dx + 2 * Si[0, 1] * dx * dy + Si[1, 1] * dy * dy) - np.log(2 * pi * sqrt(np.linalg.det(self.S)))
        sz = -0.5 * (Si[0, 0] * dx + Si[0, 1] * dy); sp = -0.5 * (Si[0, 1] * dx + Si[1, 1] * dy)
        k = np.array([2 * sg, 0.0])
        Ck = self.C @ k
        mc0 = self.mu[0] + 1j * Ck[0]; mc1 = self.mu[1] + 1j * Ck[1]
        ex = X - mc0; ey = Y - mc1
        lnN = -0.5 * (Si[0, 0] * ex * ex + 2 * Si[0, 1] * ex * ey + Si[1, 1] * ey * ey) - np.log(2 * pi * sqrt(np.linalg.det(self.S)))
        Xt = np.imag(np.exp(1j * (k @ self.mu) - 0.5 * k @ self.C @ k + lnN))
        return lnq, sz, sp, Xt

    def lnq_at(self, X, Y):
        dx = X - self.mu[0]; dy = Y - self.mu[1]; Si = self.Si
        return -0.5 * (Si[0, 0] * dx * dx + 2 * Si[0, 1] * dx * dy + Si[1, 1] * dy * dy) - np.log(2 * pi * sqrt(np.linalg.det(self.S)))


def local_terms(q, sz, sp, z, I):
    sv = (sz + sp) / SQ2; sw = (sz - sp) / SQ2
    A = I(q * sw * sw); B = I(q * sv * sv)
    Gam = 1.5 * A + 0.5 * I(q * sw * sw * np.cos(z)) + 0.5 * B - 0.5 * I(q * sv * sv * np.cos(z))
    Sp = I(q * np.sin(z) ** 2 * sp * sp)
    return dict(A=A, B=B, Gamma=Gam, Sp=Sp)


def corner_state(ped, sg, eps, c0, Wfun, n=384, L=10.0, closed=None):
    """all quantities of (1 - eps) pedestal + eps component (component Wigner Wfun(box) centred at the box origin; placed at c0)"""
    t = sg / 2
    bx = Box(L, n)
    Xg = bx.X + c0.real; Yg = bx.Y + c0.imag
    z = 2 * sg * Xg
    Wc = Wfun(bx); Wc = Wc / (Wc.sum() * bx.dA)
    qc = np.maximum(bx.husimi(Wc), 0.0)
    edge = eps * max(qc[0].max(), qc[-1].max(), qc[:, 0].max(), qc[:, -1].max())
    lnqt, szt, spt, Xt = ped.fields(Xg, Yg, sg)
    qt = np.exp(lnqt)
    q = (1 - eps) * qt + eps * qc
    if not q.min() > 0:
        return None
    edge = edge / q.max()
    dq = (1 - eps) * qt * (szt - 1j * spt) + eps * bx.d(qc)              # d q = q G,  G = s_z - i s_p
    ok = q > 1e-13 * q.max()                                              # elsewhere the component is negligible: use the pedestal's score
    G = np.where(ok, dq / q, szt - 1j * spt)
    I = lambda f: float(np.sum(f) * bx.dA)
    cl = ped.closed(sg) if closed is None else closed
    full = local_terms(q, G.real, -G.imag, z, I); pl = local_terms(qt, szt, spt, z, I)
    out = {k: (1 - eps) * cl[k] + full[k] - (1 - eps) * pl[k] for k in ('A', 'B', 'Gamma', 'Sp')}
    out['J'] = out['A'] + out['B']
    # gap integral:  int sbar_p X,  X = (1-eps) X_t + eps X_c
    Xc = bx.husimi(np.sin(z) * Wc)
    Xf = (1 - eps) * Xt + eps * Xc
    lqp = np.log((1 - eps) * np.exp(ped.lnq_at(Xg, Yg + t)) + eps * np.maximum(bx.shiftY(qc, t), 0.0))
    lqm = np.log((1 - eps) * np.exp(ped.lnq_at(Xg, Yg - t)) + eps * np.maximum(bx.shiftY(qc, -t), 0.0))
    sbar = (lqp - lqm) / (2 * sg * sg)
    sbar_t = spt / sg                                                     # exact for a Gaussian
    gapint = (1 - eps) * cl['flux'] + I(sbar * Xf - (1 - eps) * sbar_t * Xt)
    out['val'] = (3 * out['A'] + out['B']) / 2 - gapint
    # zeta by the log formula (lemma A):  zeta = -... pedestal part: for a Gaussian Husimi zeta_t = int (D^2 q + D q) ln q
    Dc = bx.dd(qc, 1, 1).real; D2c = bx.dd(qc, 2, 2).real
    # D q_t and D^2 q_t for a Gaussian: D = Laplacian/4;  with g = grad ln q_t = -S^{-1}(x-mu):  D q_t = (|g|^2 - tr S^{-1})/4 q_t,
    # D^2 q_t = [ (|g|^2 - tr Si)^2 - 4 g^T Si g + 2 tr(Si^2) ] /16 q_t
    Si = ped.Si
    gx = 2 * szt; gy = 2 * spt
    g2 = gx * gx + gy * gy; tr = np.trace(Si)
    gSg = Si[0, 0] * gx * gx + 2 * Si[0, 1] * gx * gy + Si[1, 1] * gy * gy
    Dt = (g2 - tr) / 4 * qt; D2t = ((g2 - tr) ** 2 - 4 * gSg + 2 * np.trace(Si @ Si)) / 16 * qt
    lrel = np.log1p(eps * qc / ((1 - eps) * qt)); lq = np.log(q); lq0 = lq - lq.max()
    Jt = cl['J']
    zeta_t = -np.trace(Si) / 4          # Gaussian Husimi: V = 1 + D ln q = 1 - tr(S^{-1})/4 is constant and int B_11 = 1, so zeta_t = V - 1 = -J_t
    out['zeta'] = (1 - eps) * zeta_t + I((1 - eps) * (D2t + Dt) * lrel + eps * (D2c + Dc) * lq0)
    out['Jlog'] = (1 - eps) * Jt + I(-(1 - eps) * Dt * lrel - eps * Dc * lq0)
    out['edge'] = float(edge)
    return out


def sqfock(n, r, th):
    def f(bx):
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        M = R @ np.diag([np.exp(r), np.exp(-r)]) @ R.T
        xs = M[0, 0] * bx.X + M[0, 1] * bx.Y; ys = M[1, 0] * bx.X + M[1, 1] * bx.Y
        return W_fock(SimpleNamespace(al=xs + 1j * ys), n)
    return f


def cat(beta, ang=pi / 3, ph=pi / 2):
    b = beta * np.exp(1j * ang)
    return lambda bx: W_superpos(bx, [1, np.exp(1j * ph)], [b, -b])


def negativity(eps, ped, c0, Wfun):
    """min W / max W of the mixture on the local box (W_t in closed form)"""
    bx = Box(10.0, 256)
    Wc = Wfun(bx); Wc = Wc / (Wc.sum() * bx.dA)
    Xg = bx.X + c0.real; Yg = bx.Y + c0.imag
    Ci = np.linalg.inv(ped.C); dx = Xg - ped.mu[0]; dy = Yg - ped.mu[1]
    Wt = np.exp(-0.5 * (Ci[0, 0] * dx * dx + 2 * Ci[0, 1] * dx * dy + Ci[1, 1] * dy * dy)) / (2 * pi * sqrt(np.linalg.det(ped.C)))
    W = (1 - eps) * Wt + eps * Wc
    return float(W.min() / W.max())


# ================================================================================================ validation
print('C0  validation of the engine')
sg = 0.1
for r_sq, th, nb, eps, z0, lab, Wf in ((0.0, 0.0, 20.0, 0.05, 0.0, 'displaced |1> at z=0', sqfock(1, 0.0, 0.0)), (0.8, -pi / 4, 30.0, 0.1, pi / 2, 'cat on the side, pedestal long along v', cat(1.5)),
                                       (0.6, pi / 4, 15.0, 0.2, 2.5, 'squeezed |2> near the top', sqfock(2, 0.5, 0.3))):
    cov = cov_squeezed(r_sq, th, nb)
    mu = 0.8 * z0 / (2 * sg) + 0.6j                                   # the pedestal covers the component (the regime of the corner states)
    Lx = sqrt(30 * 2 * max(np.linalg.eigvalsh(cov + 0.25 * np.eye(2)))) + 7 + abs(mu.real)
    bx = Box(Lx, 2048 if Lx > 45 else 1024)
    c0 = z0 / (2 * sg) + 1.0j
    Wsh = Wf(SimpleNamespace(X=bx.X - c0.real, Y=bx.Y - c0.imag, al=bx.al - c0))
    Wsh = Wsh / (Wsh.sum() * bx.dA)
    Wt = W_gauss(bx, mu, cov)
    Wfull = (1 - eps) * Wt + eps * Wsh
    o = Obs(bx, bx.husimi(Wfull), Wfull)
    Lq = o.at_sigma(sg); val = o.gap(sg)[0]
    ref = dict(A=o.A, B=o.B, J=o.J, Gamma=Lq['Gamma'], Sp=Lq['Sp'], val=val)
    ped = Ped(mu, cov)
    loc = corner_state(ped, sg, eps, c0, Wf, n=512, L=10.0)
    dev = max(abs(loc[k] / ref[k] - 1) for k in ref)
    st = m.State(bx, Wfull, sg, q=(1 - eps) * m.q_gauss(bx, mu, cov) + eps * np.maximum(bx.husimi(Wsh), 0))
    dz = abs(loc['zeta'] - st.zeta_log) / loc['J']
    print('   sigma=0.1, %-40s: max rel. dev. of A, B, J, Gamma, S_p, sigma J g_Q vs the full-grid engine of FL: %.1e;  zeta (log formula) vs full grid: %.1e J;  J log formula: %.1e' % (
        lab, dev, dz, abs(loc['Jlog'] / loc['J'] - 1)), flush=True)
    OK &= dev < 3e-5 and dz < 1e-5 and loc['edge'] < 1e-12
for sg, frac in ((0.05, 0.5), (1e-3, 0.8), (1e-4, 0.8)):
    nb = (frac * pi ** 2 / sg ** 2 - 1) / 2
    ped = Ped(0j, cov_squeezed(0.0, 0.0, nb))
    loc = corner_state(ped, sg, 5.0 / (2 * nb), (pi / 2) / (2 * sg) + 0j, sqfock(1, 0.0, 0.0))
    print('   p-symmetric state (centred thermal(%.3g) + eps |1> on the z-axis), sigma = %g:  sigma g_Q = %.10f  (exact 1)' % (nb, sg, loc['val'] / loc['J']))
    OK &= abs(loc['val'] / loc['J'] - 1) < 1e-7

# ================================================================================================ the corner
print('C1  corner states: pedestal as wide as (H2) allows (squeezed along v or w, moving in p), component at the bottom, the side, near the top')
SIGS = (1e-2, 1e-3) if quick else (1e-2, 3e-3, 1e-3, 3e-4, 1e-4)
COMPS = [('cat beta=1.5', cat(1.5)), ('squeezed |2>', sqfock(2, 0.5, 0.3)), ('displaced |1>', sqfock(1, 0.0, 0.0))]
for sg in SIGS:
    l = log(1 / sg)
    for r_sq, th, frac in (((0.8, -pi / 4, 0.8),) if quick else ((0.8, -pi / 4, 0.8), (0.8, pi / 4, 0.8), (0.0, 0.0, 0.5))):
        nb = (frac * pi ** 2 / (sg ** 2 * cosh(2 * r_sq)) - 1) / 2
        cov = cov_squeezed(r_sq, th, nb)
        mu = 0.5j * sqrt(cov[1, 1])
        ped = Ped(mu, cov); cl = ped.closed(sg)
        for z0 in ((pi / 2,) if quick else (0.0, pi / 2, 2.7)):
            for cname, Wf in (COMPS[:1] if quick else COMPS):
                c0 = z0 / (2 * sg) + mu + 0.3j * sqrt(cov[1, 1])
                qt0 = float(np.exp(ped.lnq_at(c0.real, c0.imag)))
                for kap in ((3.0, 30.0) if quick else (1.0, 3.0, 30.0, 200.0)):
                    eps = kap * pi * qt0
                    if eps > 0.5:
                        continue
                    a = corner_state(ped, sg, eps, c0, Wf, n=256, closed=cl); b = corner_state(ped, sg, eps, c0, Wf, n=512, closed=cl)
                    if a is None or b is None or abs(a['val'] / a['Gamma'] - b['val'] / b['Gamma']) > 1e-3 * sg or b['edge'] > 1e-12:
                        print('      (%s z=%.2f kappa=%g: not resolved; discarded)' % (cname, z0, kap)); continue
                    J, Gam, val, Sp, zeta = b['J'], b['Gamma'], b['val'], b['Sp'], b['zeta']
                    neg = negativity(eps, ped, c0, Wf)
                    corner = neg < -1e-6 and Gam < 25 * sg * sg
                    RR = m.thmR_rhs(J, sg, Sp); RRz = m.thmR_rhs(J, sg, Sp, zeta=zeta)
                    bb = m.b_inside(J, sg)
                    gQ = val / (sg * J)
                    r = dict(sigma=sg, state='ped(r=%.1f th=%+.2f nbar=%.3g) + %.2e x %s at z=%.2f (kappa=%g)' % (r_sq, th, nb, eps, cname, z0, kap), J=J, Gamma_over_s2=Gam / sg ** 2,
                             Wmin_rel=neg, in_corner=bool(corner), gQ=gQ, dev_over_sigma=abs(val / Gam - 1) / sg, gQ_sqrt_l=gQ * sqrt(l + 3.45), zeta=zeta, zeta_over_psi=zeta / m.psi(J),
                             thmR=abs(val - Gam) / RR, thmRz=abs(val - Gam) / RRz, b=bb, inside=abs(val - Gam) / (bb * Gam), Jlog=abs(b['Jlog'] / J - 1))
                    rows.append(r)
                    OK &= r['thmR'] <= 1 and r['thmRz'] <= 1 and gQ > 0 and r['inside'] <= 1 and zeta <= m.psi(J) and r['Jlog'] < 1e-4
                    if not quick or kap == 3.0:
                        print('   sigma=%-6g %-13s z=%.2f kappa=%-5g eps=%.1e Wmin/max=%+.1e J=%.2e Gamma/s^2=%7.3f %s| |sJg/Gamma-1|/sigma=%.4f g sqrt(l+3.45)=%9.1f | R %.1e (own zeta %.1e) | b=%.3f |dev|/(b Gamma)=%.1e' % (
                            sg, cname, z0, kap, eps, neg, J, Gam / sg ** 2, 'CORNER ' if corner else '       ', r['dev_over_sigma'], r['gQ_sqrt_l'], r['thmR'], r['thmRz'], bb, r['inside']), flush=True)

# ================================================================================================ optimization inside the corner
print('C2  optimization inside the corner: maximize |sigma J g_Q/Gamma - 1|/sigma over the component (weight, position, cat size, angle, phase)')


def opt_state(p, ped, cl, sg, n):
    lk, z0, yo, beta, ang, ph = p
    if not (-1 <= lk <= 3 and 0.3 <= beta <= 3.0 and abs(yo) <= 2 and -0.5 <= z0 <= pi + 0.5):
        return None
    c0 = z0 / (2 * sg) + ped.muc + 1j * yo * sqrt(ped.C[1, 1])
    eps = 10 ** lk * pi * float(np.exp(ped.lnq_at(c0.real, c0.imag)))
    if eps > 0.3:
        return None
    o = corner_state(ped, sg, eps, c0, cat(beta, ang, ph), n=n, closed=cl)
    if o is None or o['edge'] > 1e-12 or not (o['Gamma'] < 25 * sg * sg):
        return None
    o['eps'] = eps; o['c0'] = c0
    return o


for sg in ((1e-3,) if quick else (1e-2, 1e-3, 1e-4)):
    l = log(1 / sg)
    for r_sq, th in (((0.8, -pi / 4),) if quick else ((0.8, -pi / 4), (0.8, pi / 4))):
        nb = (0.8 * pi ** 2 / (sg ** 2 * cosh(2 * r_sq)) - 1) / 2
        cov = cov_squeezed(r_sq, th, nb); ped = Ped(0.5j * sqrt(cov[1, 1]), cov); cl = ped.closed(sg)
        obj = lambda p: (lambda o: 1.0 if o is None else -abs(o['val'] / o['Gamma'] - 1) / sg)(opt_state(p, ped, cl, sg, 192))
        best = None
        for p0 in (([1.5, pi / 2, 0.3, 1.2, pi / 3, pi / 2],) if quick else ([1.5, pi / 2, 0.3, 1.2, pi / 3, pi / 2], [2.0, 1.2, -0.4, 1.5, 0.2, 0.0])):
            res = optimize.minimize(obj, np.array(p0), method='Nelder-Mead', options=dict(maxiter=20 if quick else 90, xatol=1e-3, fatol=1e-6))
            if best is None or res.fun < best.fun:
                best = res
        a = opt_state(best.x, ped, cl, sg, 256); b = opt_state(best.x, ped, cl, sg, 512)
        if a is None or b is None or abs(a['val'] / a['Gamma'] - b['val'] / b['Gamma']) > 1e-3 * sg:
            print('      (sigma=%g, r=%.1f th=%+.2f: optimum not resolved; discarded)' % (sg, r_sq, th)); continue
        J, Gam, val, Sp, zeta = b['J'], b['Gamma'], b['val'], b['Sp'], b['zeta']
        neg = negativity(b['eps'], ped, b['c0'], cat(*best.x[3:6]))
        RR = m.thmR_rhs(J, sg, Sp); RRz = m.thmR_rhs(J, sg, Sp, zeta=zeta); bb = m.b_inside(J, sg)
        r = dict(sigma=sg, state='OPT ped(r=%.1f th=%+.2f nbar=%.3g) + %.2e x cat(beta=%.2f, angle=%.2f, phase=%.2f) at z=%.2f' % (r_sq, th, nb, b['eps'], best.x[3], best.x[4], best.x[5], best.x[1]),
                 J=J, Gamma_over_s2=Gam / sg ** 2, Wmin_rel=neg, in_corner=bool(neg < -1e-6), gQ=val / (sg * J), dev_over_sigma=abs(val / Gam - 1) / sg, gQ_sqrt_l=val / (sg * J) * sqrt(l + 3.45),
                 zeta=zeta, zeta_over_psi=zeta / m.psi(J), thmR=abs(val - Gam) / RR, thmRz=abs(val - Gam) / RRz, b=bb, inside=abs(val - Gam) / (bb * Gam), Jlog=abs(b['Jlog'] / J - 1))
        rows.append(r)
        OK &= r['thmR'] <= 1 and r['thmRz'] <= 1 and r['inside'] <= 1
        print('   sigma=%g pedestal r=%.1f th=%+.2f: worst found |sJg/Gamma - 1| = %.3f sigma  [eps=%.1e, J=%.2e, Gamma/s^2=%.2f, W_min/max=%+.1e, cat beta=%.2f at z=%.2f];  R %.1e (own zeta %.1e);  b = %.3f' % (
            sg, r_sq, th, r['dev_over_sigma'], b['eps'], J, Gam / sg ** 2, neg, best.x[3], best.x[1], r['thmR'], r['thmRz'], bb), flush=True)

cor = [r for r in rows if r['in_corner']]
print('SUMMARY: %d states, %d in the corner (W < 0 somewhere and Gamma < 25 sigma^2)' % (len(rows), len(cor)))
for sg in SIGS:
    cs = [r for r in cor if r['sigma'] == sg]
    if cs:
        print('   sigma = %-7g %3d corner states, J in [%.1e, %.1e]:  max |sigma J g_Q/Gamma - 1|/sigma = %.4f;  min g_Q sqrt(l+3.45) = %.1f;  theorem R <= %.1e (own zeta %.1e);  b in [%.3f, %.3f], max |dev|/(b Gamma) = %.1e' % (
            sg, len(cs), min(r['J'] for r in cs), max(r['J'] for r in cs), max(r['dev_over_sigma'] for r in cs), min(r['gQ_sqrt_l'] for r in cs), max(r['thmR'] for r in cs), max(r['thmRz'] for r in cs),
            min(r['b'] for r in cs), max(r['b'] for r in cs), max(r['inside'] for r in cs)))
json.dump(rows, open(outf, 'w'), indent=0)
print('FN CORNER: %s   [%.0f s]' % ('theorem R and the inside bracket hold on every state; engine validated' if OK else 'CHECK FAILED', time.time() - t0))
sys.exit(0 if OK else 1)
