"""Stage FN: attack on theorem Z' (zeta = Z_1 - 1 <= psi(J)) and on conjecture H0' (zeta <= C J (1 + ln 1/J)), with families that
stage FM did not use (plan: PLAN_FN.md, written before computing).  New code; uses flgrid.py / flrad.py (stage FL) only.

 F1 lattice mixtures:  rho = average over a 2-d rectangular lattice of displaced copies of one pure state psi (a physical mixture;
    the periodic average is the limit of a wide envelope).  psi = squeezed coherent state, cat, squeezed Fock state, superposition
    of three coherent states, |0> + |N>.  q is periodized on a cell (exact folding of a well-resolved component), all averages are
    per cell.  Optimized over the lattice periods, the orientation and the parameters of psi, in bands of J.
 F2 radial, not thermal: uniform Fock bands n in [N1, N2] (flat disks and rings), Gaussian-in-n bands, with and without a thermal floor;
    an optimization of a piecewise-linear photon-number profile (8 knots on [0, N]).
 F3 deeply filled non-diagonal zeros of new components: thermal pedestal + eps x (random superposition of coherent states,
    squeezed Fock state |3>, a row of 6 coherent states), by the log formulas of lemma A on a local box (two grids).
Power checks: the false claims 'zeta <= 0.3 sqrt J', 'S_0 Z_0 + 2 S_1 Z_1 <= X' and 'zeta <= 0.5 J (1 + ln 1/J)' must break.
usage: python3 fn_attack.py out.json [--quick]"""
import sys, json, time, numpy as np
from math import pi, sqrt, log, factorial, lgamma, comb
from types import SimpleNamespace
from scipy import optimize
from flgrid import Box, W_superpos, W_fock
from flrad import RadState, ratios4, atoms
import fnlib as m

quick = '--quick' in sys.argv
outf = next((a for a in sys.argv[1:] if not a.startswith('--')), 'fn_attack.json')
rng = np.random.default_rng(20261212)
t0 = time.time()
OK = True
rows = []
XS = np.concatenate([np.geomspace(1e-5, 1.0, 11), [1.5, 2.0, 3.0, 3.48, 4.5, 6.0, 9.0]])
S0X = np.array([m.S_float(0, X) for X in XS]); S1X = np.array([m.S_float(1, X) for X in XS])
PSI = {}


def psi(J):
    key = round(log(J) * 3000)
    if key not in PSI:
        PSI[key] = m.psi(J)
    return PSI[key]


def lg(J):
    return J * (1 + log(1 / J))


def record(fam, lab, J, zeta, show=True):
    two = float(np.max((S0X * (1 - J) + S1X * (1 + zeta)) / XS))
    false2 = float(np.max((S0X * (1 - J) + 2 * S1X * (1 + zeta)) / XS))
    r = dict(family=fam, state=lab, J=J, zeta=zeta, ratio=zeta / psi(J), two=two, false2=false2, z_sqrt=zeta / sqrt(J), z_log=zeta / lg(J))
    rows.append(r)
    if show:
        print('   %-74s J=%.3e zeta=%+.4e zeta/psi=%+.4f Z\'=%.4f zeta/sqrtJ=%+.3f zeta/(J(1+ln1/J))=%+.3f' % (lab[:74], J, zeta, r['ratio'], two, r['z_sqrt'], r['z_log']), flush=True)
    return r


# ================================================================================================ F1 lattice mixtures
class Cell:
    """periodic rectangular cell pa x pb points, spacing h, spectral d and dbar"""

    def __init__(self, h, pa, pb):
        self.h, self.dA = h, h * h
        kx = 2 * pi * np.fft.fftfreq(pa, h); ky = 2 * pi * np.fft.fftfreq(pb, h)
        self.KX, self.KY = np.meshgrid(kx, ky, indexing='ij')
        self.mD = 0.5 * (1j * self.KX + self.KY); self.mDb = 0.5 * (1j * self.KX - self.KY)

    def dd(self, f, a, b):
        return np.fft.ifft2(np.fft.fft2(f) * self.mD ** a * self.mDb ** b)


def comp_W(bx, kind, p):
    """Wigner of the pure component (centred at the origin of the box)"""
    if kind == 'squeezed coherent':
        r, th = p
        return sqW(bx, 0, r, th)
    if kind == 'cat':
        beta, ang, ph = p
        b = beta * np.exp(1j * ang)
        return W_superpos(bx, [1, np.exp(1j * ph)], [b, -b])
    if kind == 'squeezed Fock':
        n, r, th = p
        return sqW(bx, int(n), r, th)
    if kind == 'three coherent':
        d, ph1, ph2 = p
        return W_superpos(bx, [1, np.exp(1j * ph1), np.exp(1j * ph2)], [d * np.exp(2j * pi * k / 3) for k in range(3)])
    if kind == '|0> + |N>':
        from flgrid import W_fockmat
        N, ph = p
        c = np.zeros(int(N) + 1, complex); c[0] = 1; c[int(N)] = np.exp(1j * ph)
        return W_fockmat(bx, c)


def sqW(bx, n, r, th):
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    M = R @ np.diag([np.exp(r), np.exp(-r)]) @ R.T
    xs = M[0, 0] * bx.X + M[0, 1] * bx.Y; ys = M[1, 0] * bx.X + M[1, 1] * bx.Y
    return W_fock(SimpleNamespace(al=xs + 1j * ys), n)


def lattice_state(kind, p, a, ratio, nbig=1024, pa=32):
    """J, zeta (direct and log formula) of the lattice mixture with periods a (X) and a*ratio (Y); ratio in {1, 2, 4, 1/2, 1/4}"""
    pb = int(round(pa * ratio))
    h = a / pa
    L = nbig * h / 2
    bx = Box(L, nbig)
    Wc = comp_W(bx, kind, p)
    qc = bx.husimi(Wc)
    edge = max(np.abs(qc[0, :]).max(), np.abs(qc[-1, :]).max(), np.abs(qc[:, 0]).max(), np.abs(qc[:, -1]).max()) / np.abs(qc).max()
    if edge > 1e-12:
        return None                                       # the component does not fit in the box
    qper = qc.reshape(nbig // pa, pa, nbig // pb, pb).sum(axis=(0, 2))
    cell = Cell(h, pa, pb)
    q = np.real(qper); q = q / (q.sum() * cell.dA)
    if q.min() <= 1e-12 * q.max():
        return None                                       # nearly empty space between the copies: not the regime of interest
    I = lambda f: float(np.real(np.sum(f)) * cell.dA)
    d = cell.dd(q, 1, 0); D = cell.dd(q, 1, 1).real; D2 = cell.dd(q, 2, 2).real
    G = d / q
    J = I(q * np.abs(G) ** 2)
    V = 1 + (D * q - np.abs(d) ** 2) / q ** 2
    B11 = q + D
    zeta = I(B11 * V) - 1
    lq = np.log(q)
    zlog = I((D2 + D) * lq); Jlog = -I(D * lq)
    return J, zeta, zlog, Jlog


KINDS = [('squeezed coherent', [1.5, 0.3], [(0.0, 3.0), (-pi, pi)]),
         ('cat', [1.5, 0.4, 0.0], [(0.3, 3.0), (-pi, pi), (-pi, pi)]),
         ('squeezed Fock', [2, 0.8, 0.2], None),
         ('three coherent', [1.3, 0.5, 1.0], [(0.3, 2.5), (-pi, pi), (-pi, pi)]),
         ('|0> + |N>', [4, 0.0], None)]

print('F1  lattice mixtures of displaced copies of one pure state (periodic cell, exact folding)')
print('   validation: lattice of coherent states (classical ripple, closed form J = sum over harmonics) and the two routes to zeta')
for a in (0.8, 1.2):
    out = lattice_state('squeezed coherent', [0.0, 0.0], a, 1.0)
    # closed form for small modulation is not exact; check the two routes to zeta and J
    print('      coherent lattice a = %.1f: J = %.6e (log formula %.6e), zeta = %+.6e (log formula %+.6e)' % (a, out[0], out[3], out[1], out[2]))
    OK &= abs(out[3] / out[0] - 1) < 1e-6 and abs(out[2] - out[1]) < 1e-5 * max(out[0], abs(out[1])) + 1e-15     # double precision at J ~ 1e-12
for kind, p0, bnds in KINDS:
    for a in ((0.9, 1.6) if quick else (0.6, 0.9, 1.3, 1.8, 2.6)):
        for ratio in ((1.0,) if quick else (1.0, 2.0, 0.5)):
            out = lattice_state(kind, p0, a, ratio)
            if out is None:
                continue
            J, zeta, zlog, Jlog = out
            if abs(zlog - zeta) > 1e-6 * max(J, 1e-12) or J < 1e-14:
                continue
            record('F1', 'lattice of %s %s, a=%.2f, ratio %.1f' % (kind, p0, a, ratio), J, zeta, show=(a in (0.9, 1.8) and ratio == 1.0))


def fullp(kind, pk):
    return ([3] + list(pk)) if kind == 'squeezed Fock' else (([6] + list(pk)) if kind == '|0> + |N>' else list(pk))


def at_J(kind, p, Jt, ratio, nbig, pa):
    """the lattice period a with J(a) = Jt (secant/bisection in ln a; J grows with a), and the state there"""
    lo, hi = log(0.25), log(4.0)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        o = lattice_state(kind, p, np.exp(mid), ratio, nbig, pa)
        if o is None:
            hi = mid; continue
        if o[0] > Jt:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-3:
            break
    a = np.exp(lo)
    o = lattice_state(kind, p, a, ratio, nbig, pa)
    if o is None or not (0.3 * Jt < o[0] <= Jt):
        return None
    return a, o


def lat_obj(x, kind, Jt, ratio):
    r = at_J(kind, fullp(kind, x), Jt, ratio, 256, 8)
    if r is None:
        return 10.0
    a, (J, zeta, zlog, Jlog) = r
    if abs(zlog - zeta) > 1e-5 * J:
        return 10.0
    return -zeta / psi(J)


print('   optimization at fixed J = J_t (lattice period set by bisection; at fixed J, maximizing zeta/psi and zeta/(J(1+ln1/J)) is the same)')
BANDS = (1e-2, 1e-4) if quick else (1e-1, 1e-2, 1e-3, 1e-4)
OPT = [('squeezed coherent', [1.2, 0.3]), ('cat', [1.5, 0.4, 0.3]), ('squeezed Fock', [0.8, 0.2]), ('three coherent', [1.3, 0.5, 1.0]), ('|0> + |N>', [0.5])]
for kind, x0k in (OPT[1:2] if quick else OPT):
    for Jt in BANDS:
        best = None
        for ratio in ((1.0,) if quick else (1.0, 2.0)):
            res = optimize.minimize(lat_obj, np.array(x0k), args=(kind, Jt, ratio), method='Nelder-Mead', options=dict(maxiter=20 if quick else 45, xatol=1e-2, fatol=1e-5))
            if best is None or res.fun < best[0].fun:
                best = (res, ratio)
        res, ratio = best
        p = fullp(kind, res.x)
        r1 = at_J(kind, p, Jt, ratio, 512, 16)
        if r1 is None:
            print('      (%s, J = %g: no state found; skipped)' % (kind, Jt)); continue
        a = r1[0]
        o1 = r1[1]; o2 = lattice_state(kind, p, a, ratio, 1024, 32)
        if o2 is None or abs(o1[1] - o2[1]) > 1e-6 * max(abs(o2[1]), o2[0]) or abs(o1[0] / o2[0] - 1) > 1e-6:
            print('      (%s, J = %g: optimum not resolved; discarded)' % (kind, Jt)); continue
        record('F1', 'OPT lattice of %s [%s], a=%.3f, ratio %.1f (J=%g)' % (kind, ','.join('%.2f' % v for v in p), a, ratio, Jt), o2[0], o2[1])
    print('      [%.0f s]' % (time.time() - t0), flush=True)


# ================================================================================================ F2 radial, not thermal
def rad(comps, npts=24000, rmin=1e-12):
    """FN's own radial engine for mixtures of Fock states and thermal states (components streamed one at a time; log-sum-exp).
       comps: list of ('fock', n, w) / ('thermal', nbar, w).  Returns J, zeta (direct, with the atom of a common zero at the origin),
       zeta by the log formula.  f = sum w_c f_c(s), s = |alpha|^2;  Fock: f_c = s^n e^{-s}/(pi n!),  (d/ds)^k f_c / f_c = sum_i C(k,i)(-1)^{k-i} n!/(n-i)! s^{-i}"""
    tot = sum(c[2] for c in comps)
    Rmax = 1.0
    for kind, p, w in comps:
        Rmax = max(Rmax, (sqrt(p + 1.0) * 8.0) if kind == 'thermal' else sqrt(p) + 9.0)
    u = np.linspace(np.log(rmin), np.log(Rmax), npts + 1)
    r = np.exp(u); s = r * r; ls = np.log(s)
    M = np.full(s.shape, -np.inf); Ssum = np.zeros(s.shape); Rk = [np.zeros(s.shape) for _ in range(4)]
    for kind, p, w in comps:
        if w <= 0:
            continue
        if kind == 'fock':
            n = int(p)
            L = np.log(w / tot) + n * ls - s - lgamma(n + 1) - log(pi)
            rk = []
            for k in range(1, 5):
                acc = 0.0
                for i in range(0, min(k, n) + 1):
                    ff = 1.0
                    for tt in range(i):
                        ff *= (n - tt)
                    acc = acc + comb(k, i) * (-1) ** (k - i) * ff * s ** (-i)
                rk.append(acc)
        else:
            aa = p + 1.0
            L = np.log(w / tot) - s / aa - log(pi * aa)
            rk = [(-1.0 / aa) ** k + 0 * s for k in range(1, 5)]
        Mn = np.maximum(M, L)
        sc = np.exp(M - Mn); sc[~np.isfinite(sc)] = 0.0
        e = np.exp(L - Mn)
        Ssum = Ssum * sc + e
        for k in range(4):
            Rk[k] = Rk[k] * sc + e * rk[k]
        M = Mn
    lf = M + np.log(Ssum)
    r1, r2, r3, r4 = [x / Ssum for x in Rk]
    f = np.exp(lf)
    Dq = r1 + s * r2; D2q = 2 * r2 + 4 * s * r3 + s * s * r4
    Vm1 = Dq - s * r1 * r1
    wS = np.ones(npts + 1); wS[1:-1:2] = 4; wS[2:-1:2] = 2
    hh = (u[-1] - u[0]) / npts / 3
    I = lambda g: float(np.sum(wS * g * 2 * pi * r * r) * hh)
    J = I(f * s * r1 * r1)
    zeta = I(f * (1 + Dq) * Vm1)
    if not any(k == 'thermal' and w > 0 for k, p, w in comps):              # atom of a common zero of multiplicity m at the origin
        mz = min(int(p) for k, p, w in comps if w > 0)
        if mz > 0:
            w1 = sum(w for k, p, w in comps if int(p) == 1) / tot
            zeta += mz * 1 * w1                                                # pi m |Psi_1(0)|^2 = m 1! w_1
    zlog = I(f * (D2q + Dq) * (lf - lf.max()))
    return J, zeta, zlog


print('F2  radial states that are not thermal (FN\'s own streaming radial engine)')
for comps, Jx, zx, lab in (([('thermal', 9.0, 1.0)], 0.1, -0.1, 'thermal(9)'), ([('fock', 1, 1.0)], 1.0, 0.0, '|1>'), ([('fock', 3, 1.0)], 1.0, -1.0, '|3> (triple zero: Psi_1(0) = 0)')):
    J, zeta, zlog = rad(comps)
    print('   check %-10s J = %.10f (exact %.1f)  zeta = %+.10f (exact %+.1f; log formula %+.10f)' % (lab, J, Jx, zeta, zx, zlog))
    OK &= abs(J - Jx) < 1e-8 and abs(zeta - zx) < 1e-8
NB = (100, 1000) if quick else (30, 100, 300, 1000, 2000)
for N in NB:
    for N1 in (0, N // 2, int(0.9 * N)):
        for floor in (0.0, 0.01):
            comps = [('fock', n, 1.0) for n in range(N1, N + 1)]
            if floor:
                comps.append(('thermal', 2.0 * N, floor * len(comps)))
            J, zeta, zlog = rad(comps)
            if abs(zlog - zeta) > 1e-6 * J:
                print('      (band [%d, %d]: log formula %.3e vs direct %.3e; discarded)' % (N1, N, zlog, zeta)); continue
            record('F2', 'uniform Fock band n in [%d, %d]%s' % (N1, N, ' + 1%% thermal floor' if floor else ''), J, zeta, show=(N1 == 0 and N in (100, 1000)))
    for frac in (0.1, 0.3):
        n0 = N; dlt = frac * N
        comps = [('fock', n, float(np.exp(-(n - n0) ** 2 / (2 * dlt * dlt)))) for n in range(max(0, int(n0 - 5 * dlt)), int(n0 + 5 * dlt) + 1)]
        J, zeta, zlog = rad(comps)
        record('F2', 'Gaussian-in-n band n0=%d, width %.0f' % (n0, dlt), J, zeta, show=False)

NK = 8


def prof_state(x, N):
    """photon-number profile: piecewise linear in n through 8 knots on [0, N], values exp(x)"""
    knots = np.linspace(0, N, NK)
    vals = np.exp(np.clip(x, -30, 30))
    ns = np.arange(0, N + 1)
    w = np.interp(ns, knots, vals)
    return [('fock', int(n), float(wi)) for n, wi in zip(ns, w) if wi > 1e-14 * w.max()]


def prof_obj(x, N, Jt, key):
    st = prof_state(x, N)
    J, zeta, zlog = rad(st, npts=3000, rmin=1e-8)
    if not (0 < J <= 1) or abs(zlog - zeta) > 1e-4 * J:
        return 10.0
    val = zeta / psi(J) if key == 'psi' else zeta / lg(J)
    return -val + 30 * max(0.0, log(J / Jt))


print('   optimization of the photon-number profile (8 knots on [0, N])')
for N, Jt in (((200, 1e-2),) if quick else ((60, 1e-1), (200, 1e-2), (600, 1e-3))):
    for key in ('psi', 'log'):
        best = None
        for trial in range(1 if quick else 3):
            x0 = rng.normal(0, 1.5, NK)
            res = optimize.minimize(prof_obj, x0, args=(N, Jt, key), method='Nelder-Mead', options=dict(maxiter=120 if quick else 500, xatol=1e-4, fatol=1e-9, adaptive=True))
            if best is None or res.fun < best.fun:
                best = res
        st = prof_state(best.x, N)
        J, zeta, zlog = rad(st)
        if abs(zlog - zeta) > 1e-6 * J:
            print('      (profile N=%d %s: not resolved; discarded)' % (N, key)); continue
        record('F2', 'OPT photon-number profile on [0, %d] (J<=%g, %s)' % (N, Jt, key), J, zeta)
print('      [%.0f s]' % (time.time() - t0), flush=True)


# ================================================================================================ F3 filled non-diagonal zeros
def filled(kind, p, nb, eps, n=512, L=11.0):
    """thermal(nbar) pedestal (centred at -off) + eps x component, J and zeta by the log formulas on a local box:
         J = (1-eps)/a + int[-(1-eps) D q_t ln(1 + eps q_c/((1-eps) q_t)) - eps D q_c ln q]
         zeta = -(1-eps)/a + int[(1-eps)(D^2 q_t + D q_t) ln(1 + ...) + eps (D^2 q_c + D q_c) ln q]
       (thermal: J_t = 1/a, zeta_t = -1/a, a = nbar + 1;  D f(s) = f' + s f'',  D q_t = (s/a^2 - 1/a) q_t,  D^2 q_t = (2/a^2 - 4s/a^3 + s^2/a^4) q_t)"""
    a = nb + 1.0
    bx = Box(L, n)
    off = 0.37 * sqrt(nb)
    s = np.abs(bx.al + off) ** 2
    qt = np.exp(-s / a) / (pi * a)
    Dt = (s / a ** 2 - 1 / a) * qt; D2t = (2 / a ** 2 - 4 * s / a ** 3 + s * s / a ** 4) * qt
    qc = np.maximum(bx.husimi(comp_W2(bx, kind, p)), 0.0); qc = qc / (qc.sum() * bx.dA)
    if max(qc[0].max(), qc[-1].max(), qc[:, 0].max(), qc[:, -1].max()) > 1e-13 * qc.max():
        return None
    Dc = bx.dd(qc, 1, 1).real; D2c = bx.dd(qc, 2, 2).real
    q = (1 - eps) * qt + eps * qc
    lrel = np.log1p(eps * qc / ((1 - eps) * qt)); lq = np.log(q); lq = lq - lq.max()
    I = lambda f: float(np.sum(f) * bx.dA)
    J = (1 - eps) / a + I(-(1 - eps) * Dt * lrel - eps * Dc * lq)
    zeta = -(1 - eps) / a + I((1 - eps) * (D2t + Dt) * lrel + eps * (D2c + Dc) * lq)
    return J, zeta


def comp_W2(bx, kind, p):
    if kind == 'random superposition':
        cs, bs = p
        return W_superpos(bx, cs, bs)
    if kind == 'squeezed |3>':
        return sqW(bx, 3, p[0], p[1])
    if kind == 'row of 6 coherent states':
        return W_superpos(bx, [(-1) ** k for k in range(6)], [p[0] * (k - 2.5) for k in range(6)])


print('F3  thermal pedestal + eps x (new components with zeros), log formulas on a local box')
print('   validation against the radial tool: thermal(nbar) + eps |1> (local box; component |1> = squeezed Fock with n = 1, r = 0)')
for nb, eps in ((1e2, 0.1), (1e6, 1e-3), (1e9, 1e-2)):
    bx = Box(11.0, 512)
    a = nb + 1.0
    # |1> centred at the box origin, pedestal offset: compare with the radial tool by the translation invariance of J and zeta? not invariant:
    # the radial tool needs both centred, so use off = 0 here
    s = np.abs(bx.al) ** 2
    qt = np.exp(-s / a) / (pi * a); Dt = (s / a ** 2 - 1 / a) * qt; D2t = (2 / a ** 2 - 4 * s / a ** 3 + s * s / a ** 4) * qt
    qc = np.maximum(bx.husimi(W_fock(bx, 1)), 0); qc = qc / (qc.sum() * bx.dA)
    Dc = bx.dd(qc, 1, 1).real; D2c = bx.dd(qc, 2, 2).real
    q = (1 - eps) * qt + eps * qc
    lrel = np.log1p(eps * qc / ((1 - eps) * qt)); lq = np.log(q); lq = lq - lq.max()
    I = lambda f: float(np.sum(f) * bx.dA)
    Jg = (1 - eps) / a + I(-(1 - eps) * Dt * lrel - eps * Dc * lq)
    zg = -(1 - eps) / a + I((1 - eps) * (D2t + Dt) * lrel + eps * (D2c + Dc) * lq)
    Jr, zr, _ = rad([('thermal', nb, 1 - eps), ('fock', 1, eps)])
    dev = max(abs(Jg / Jr - 1), abs(zg - zr) / Jr)
    print('      nbar=%g eps=%g: J %.8e (radial %.8e)  zeta %+.8e (radial %+.8e)  dev %.1e' % (nb, eps, Jg, Jr, zg, zr, dev))
    OK &= dev < 2e-3
for kind, p in (('random superposition', (list(rng.normal(size=5) + 1j * rng.normal(size=5)), list(rng.normal(0, 1.3, 5) + 1j * rng.normal(0, 1.3, 5)))),
                ('squeezed |3>', (0.7, 0.5)), ('row of 6 coherent states', (1.1,))):
    for nb in ((1e4, 1e8) if quick else (1e2, 1e4, 1e6, 1e8, 1e10)):
        for eps in ((1e-2,) if quick else (0.3, 1e-2, 1e-4)):
            o1 = filled(kind, p, nb, eps, n=256); o2 = filled(kind, p, nb, eps, n=512)
            if o1 is None or o2 is None or abs(o1[1] - o2[1]) > 3e-3 * max(abs(o2[1]), o2[0]) or abs(o1[0] / o2[0] - 1) > 3e-3:
                print('      (%s, nbar=%g, eps=%g: not resolved; discarded)' % (kind, nb, eps)); continue
            record('F3', 'thermal(%g) + %g x %s' % (nb, eps, kind), o2[0], o2[1], show=(eps == 1e-2))

# ================================================================================================ summary
print('SUMMARY  %d states' % len(rows))
for lo, hi in ((0.3, 1.0000001), (1e-2, 0.3), (1.4e-4, 1e-2), (1e-6, 1.4e-4), (0.0, 1e-6)):
    rs = [r for r in rows if lo < r['J'] <= hi]
    if rs:
        b = max(rs, key=lambda r: r['ratio']); c = max(rs, key=lambda r: r['z_log'])
        print('   %8.1e < J <= %-8.1e (%3d): max zeta/psi = %+.4f [%s];  max zeta/(J(1+ln1/J)) = %+.3f [%s];  max Z\' lhs/X = %.5f' % (
            lo, min(hi, 1), len(rs), b['ratio'], b['state'][:46], c['z_log'], c['state'][:46], max(r['two'] for r in rs)))
mx = max(r['ratio'] for r in rows); mx2 = max(r['two'] for r in rows)
print('   theorem Z\':  max zeta/psi(J) = %.4f,  max [S_0 Z_0 + S_1 Z_1]/X = %.5f   -> %s' % (mx, mx2, 'NOT BROKEN' if max(mx, mx2) <= 1 + 1e-9 else 'BROKEN'))
OK &= max(mx, mx2) <= 1 + 1e-9
cor = [r for r in rows if r['J'] < 1.4e-4]
if cor:
    print('   corner range J < 1.4e-4 (%d states):  max zeta/psi = %.4f;  max zeta/(J(1+ln1/J)) = %.3f' % (len(cor), max(r['ratio'] for r in cor), max(r['z_log'] for r in cor)))
print('   conjecture H0\':  max zeta/(J(1+ln 1/J)) over all states = %.3f   (FM: 1.28 overall, 1.13 for J < 1e-2)' % max(r['z_log'] for r in rows))
nf1 = sum(r['zeta'] > 0.3 * sqrt(r['J']) for r in rows); nf2 = sum(r['false2'] > 1 for r in rows); nf3 = sum(r['z_log'] > 0.5 for r in rows)
print('   power checks:  false "zeta <= 0.3 sqrt J" broken by %d states;  false "S_0 Z_0 + 2 S_1 Z_1 <= X" by %d;  false "zeta <= 0.5 J(1+ln1/J)" by %d' % (nf1, nf2, nf3))
OK &= nf1 > 0 and nf2 > 0 and nf3 > 0
json.dump(rows, open(outf, 'w'), indent=0)
print('FN ATTACK: %s   [%.0f s]' % ('theorem Z\' not broken; power checks detected' if OK else 'CHECK FAILED', time.time() - t0))
sys.exit(0 if OK else 1)
