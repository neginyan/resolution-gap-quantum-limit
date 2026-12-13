"""Stage FM, attack 1 (plan: PLAN_FM.md, written before computing): theorem Z' and the log formulas.

 I1   S_0(X)(1 - J) + S_1(X) Z_1 <= X for every X > 0      =>      zeta := Z_1 - 1 <= psi(J)  (~ 1.886 sqrt J)
 I2   log formulas (every state, zeros included):  J = - int (D q) ln q,   zeta = int (D^2 q + D q) ln q,   D = d dbar
      and, for q > 0:  X_V + E[V |G|^2] = zeta + 2J
Families:
  Z1 radial (exact, flrad.py):  thermal, thermal + eps|k> (filled zeros, depth down to 1e-12), deep limit (1-d)|k> + d thermal,
     truncated thermal, optimized Fock weights + thermal tail in bands of J.  Z_0, Z_1, Z_2 are computed: full theorem Z is checked too.
  Z2 ripples on a flat background (exact 1-d integrals): classical a = e^{-k^2/4}, W >= 0 limit a = e^{-k^2/8}, and the extreme
     quantum comb q = sum_n exp(-2 (X - n lambda)^2) (first harmonic 2 e^{-k^2/8}).
  Z3 pure states with several zeros (non-diagonal): log formula on the grid against the exact atom sum pi sum |Psi_1(a_k)|^2.
  Z4 non-diagonal deeply filled zeros: thermal(nbar) pedestal + eps x (non-radial pure state with zeros), eps*nbar up to 1e8, by the
     log formulas on a local box (validated against the radial tool for the component |1>), two grids.
Power checks: the false claims  'S_0 Z_0 + 2 S_1 Z_1 <= X',  'zeta <= 0.3 sqrt J',  'zeta <= 0.5 J (1 + ln 1/J)',  and the log formula
with the wrong coefficient (D^2 q + 2 D q) must all break.
usage: python3 fm_attack_Z.py out.json [--quick]"""
import sys, json, time, numpy as np
from math import pi, sqrt, log, factorial
from scipy import integrate, optimize
from flrad import RadState, ratios4, atoms, fock_thermal_truncated
from flgrid import Box, h_poly, h_superpos, h_fock, Psi_from_h
import fmlib as m

quick = '--quick' in sys.argv
outf = next((a for a in sys.argv[1:] if not a.startswith('--')), 'fm_attack_Z.json')
rng = np.random.default_rng(111226)
t0 = time.time()
OK = True
rows = []
XS = np.concatenate([np.geomspace(1e-4, 1.0, 9), [1.5, 2.0, 3.0, 3.48, 4.5, 6.0, 9.0]])
Sx = {j: np.array([m.S(j, X) for X in XS]) for j in (0, 1, 2)}
PSI = {}


def psi(J):
    key = round(log(J) * 4000)
    if key not in PSI:
        PSI[key] = m.psi(J)
    return PSI[key]


def record(fam, lab, J, zeta, Z2=None, show=True):
    Z1 = 1 + zeta
    two = float(np.max((Sx[0] * (1 - J) + Sx[1] * Z1) / XS))                          # theorem Z' (must be <= 1)
    three = None if Z2 is None else float(np.max((Sx[0] * (1 - J) + Sx[1] * Z1 + Sx[2] * Z2 / 4) / XS))
    false2 = float(np.max((Sx[0] * (1 - J) + 2 * Sx[1] * Z1) / XS))                   # power check (should exceed 1 somewhere)
    r = dict(family=fam, state=lab, J=J, zeta=zeta, Z2=Z2, ratio=zeta / psi(J), two=two, three=three, false2=false2,
             z_sqrt=zeta / sqrt(J), z_log=zeta / (J * (1 + log(1 / J))))
    rows.append(r)
    if show:
        print('   %-64s J=%.3e zeta=%+.4e  zeta/psi(J)=%+.4f  Z\' lhs/X<=%.4f%s  zeta/sqrtJ=%+.3f zeta/(J(1+ln1/J))=%+.3f' % (
            lab[:64], J, zeta, r['ratio'], two, '' if three is None else ' (3 terms %.4f)' % three, r['z_sqrt'], r['z_log']), flush=True)
    return r


# ================================================================================================ Z1 radial
def rad(st, npts=20000, rmin=1e-12):
    """J, zeta = Z_1 - 1, Z_2 and the log-formula values, by Simpson in ln r (atoms of common zeros included)"""
    R = st.scale()
    u = np.linspace(np.log(rmin), np.log(R), npts + 1)
    r = np.exp(u); s = r * r
    lf, (r1, r2, r3, r4) = ratios4(st, s)
    f = np.exp(lf)
    W = r1 + s * r2 - s * r1 * r1                                 # V - 1
    Dq = r1 + s * r2                                               # D q / q
    D2q = 2 * r2 + 4 * s * r3 + s * s * r4                         # D^2 q / q
    b11 = 1 + Dq; b22 = D2q + 4 * Dq + 2
    jac = 2 * pi * r * r
    w = np.ones(npts + 1); w[1:-1:2] = 4; w[2:-1:2] = 2
    h = (u[-1] - u[0]) / npts / 3
    I = lambda g: float(np.sum(w * g * jac) * h)
    at = atoms(st)
    lfc = lf - lf.max()
    return dict(J=I(f * s * r1 * r1), zeta=I(f * b11 * W) + at[1], Z2=I(f * b22 * (1 + W)) + at[2], Z0=I(f * (1 + W)) + at[0],
                Jlog=-I(f * Dq * lfc), zlog=I(f * (D2q + Dq) * lfc), zlog_false=I(f * (D2q + 2 * Dq) * lfc),
                XV=I(f * W * W), EVG2=I(f * (1 + W) * s * r1 * r1))


print('Z1  radial states (exact)')
print(' closed forms and the log formulas:')
worst_log = 0.0; false_dev = 1.0
for nb in (0.1, 1.0, 30.0, 1e3, 1e6, 1e9, 1e12):
    o = rad(RadState([('thermal', nb, 1)]))
    J = 1 / (nb + 1)
    dev = max(abs(o['J'] / J - 1), abs(o['zeta'] / (-J) - 1), abs(o['Jlog'] / J - 1), abs(o['zlog'] / (-J) - 1), abs(o['Z2'] / (2 * (1 - J)) - 1))
    worst_log = max(worst_log, dev)
    print('   thermal nbar=%-6g: J = %.6e, zeta = %.6e (= -J), Z_2 = %.6f (= 2(1-J)); log formulas J %.6e zeta %.6e   max rel. dev. %.1e' % (nb, o['J'], o['zeta'], o['Z2'], o['Jlog'], o['zlog'], dev))
    record('Z1', 'thermal nbar=%g' % nb, o['J'], o['zeta'], o['Z2'], show=False)
OK &= worst_log < 1e-6
for comps, lab in (([('fock', 1, 1)], '|1>'), ([('fock', 1, 0.5), ('fock', 3, 0.5)], '(|1><1| + |3><3|)/2'), ([('fock', 0, 0.3), ('fock', 2, 0.7)], '0.3|0><0| + 0.7|2><2|'),
                   ([('thermal', 50.0, 0.9), ('fock', 1, 0.1)], 'thermal(50) + 0.1|1>'), ([('thermal', 1e6, 1 - 1e-4), ('fock', 2, 1e-4)], 'thermal(1e6) + 1e-4|2>')):
    o = rad(RadState(comps))
    devJ = abs(o['Jlog'] - o['J']); devz = abs(o['zlog'] - o['zeta']); devf = abs(o['zlog_false'] - o['zeta'])
    has_atoms = not any(c[0] == 'thermal' for c in comps) and min(c[1] for c in comps) > 0
    ident = None if has_atoms else abs(o['XV'] + o['EVG2'] - o['zeta'] - 2 * o['J'])
    print('   %-26s J = %.8f (log formula %.8f)  zeta = %+.8f (log formula %+.8f; wrong coefficient: %+.6f)%s' % (
        lab, o['J'], o['Jlog'], o['zeta'], o['zlog'], o['zlog_false'], '' if ident is None else '   |X_V + E[V|G|^2] - zeta - 2J| = %.1e' % ident))
    OK &= devJ < 2e-7 * max(1, 1 / o['J'] * 0 + 1) and devz < 2e-7 and (ident is None or ident < 1e-8 * max(o['J'], 1e-3) + 1e-12)
    false_dev = min(false_dev, devf / max(o['J'], 1e-300))
    record('Z1', lab, o['J'], o['zeta'], o['Z2'], show=False)
print('   power check: the log formula with the wrong coefficient (D^2 q + 2 D q) is off by at least %.2f J  %s' % (false_dev, '(detected)' if false_dev > 0.5 else '(NOT detected)'))
OK &= false_dev > 0.5

print(' filled zeros: thermal(nbar) + eps|k>,   deep limit (1-d)|k> + d thermal(nbar),   truncated thermal')
NB = (1.0, 100.0, 1e6) if quick else (1.0, 10.0, 100.0, 1e4, 1e6, 1e9, 1e12)
EP = (0.3, 1e-2, 1e-5) if quick else (0.5, 0.1, 1e-2, 1e-4, 1e-6, 1e-9)
for nb in NB:
    for ep in EP:
        for k in ((1, 2) if quick else (1, 2, 3, 5)):
            o = rad(RadState([('thermal', nb, 1 - ep), ('fock', k, ep)]))
            record('Z1', 'thermal(%g) + %g|%d>' % (nb, ep, k), o['J'], o['zeta'], o['Z2'], show=(k == 1 and ep in (0.1, 1e-4, 0.3, 1e-5) and nb in (1.0, 1e6, 1e12)))
for k in (1, 2, 4):
    for d in ((1e-2, 1e-6) if quick else (0.3, 1e-1, 1e-2, 1e-4, 1e-6, 1e-9, 1e-12)):
        for nb in (0.0, 5.0, 1e3):
            o = rad(RadState([('fock', k, 1 - d), ('thermal', nb, d)]))
            record('Z1', '(1-%g)|%d> + %g thermal(%g)' % (d, k, d, nb), o['J'], o['zeta'], o['Z2'], show=(k == 1 and nb == 5.0 and d in (1e-2, 1e-6, 1e-12)))
for nb, N in ((2.0, 3), (2.0, 12), (20.0, 30), (200.0, 100)):
    o = rad(fock_thermal_truncated(nb, N))
    record('Z1', 'thermal(%g) truncated at N=%d' % (nb, N), o['J'], o['zeta'], o['Z2'])

print(' optimization of the Fock weights w_0..w_12 plus a thermal tail (maximize zeta/psi(J) with J <= J_t)')
NW = 13


def rad_state(p, nb):
    w = np.exp(p[:NW] - p[:NW].max()); w = w / w.sum()
    wt = 1 / (1 + np.exp(-p[NW]))
    return RadState([('thermal', nb, wt)] + [('fock', n, (1 - wt) * w[n]) for n in range(NW)])


def rad_obj(p, nb, Jt, key):
    o = rad(rad_state(p, nb), npts=3000, rmin=1e-9)
    J, z = o['J'], o['zeta']
    if not (0 < J <= 1.0000001):
        return 10.0
    val = z / psi(J) if key == 'psi' else z / (J * (1 + log(1 / J)))
    return -val + 50 * max(0.0, np.log(J / Jt))


for Jt in ((1.0, 1e-2, 1e-4) if quick else (1.0, 0.3, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)):
    nb = 10.0 / Jt if Jt < 1 else 3.0
    for key in ('psi', 'log'):
        best = None
        for trial in range(2 if quick else 5):
            p0 = np.concatenate([rng.normal(0, 2, NW), [rng.normal(2.0 if Jt < 1 else -2.0, 2)]])
            res = optimize.minimize(rad_obj, p0, args=(nb, Jt, key), method='Nelder-Mead', options=dict(maxiter=400 if quick else 3000, xatol=1e-4, fatol=1e-9, adaptive=True))
            if best is None or res.fun < best.fun:
                best = res
        st = rad_state(best.x, nb)
        o1 = rad(st, npts=20000); o2 = rad(st, npts=40000, rmin=1e-13)
        if abs(o1['zeta'] - o2['zeta']) > 1e-6 * max(abs(o2['zeta']), o2['J']) or o2['J'] > 1.0000001:
            print('      (J_t=%g, %s: optimum not resolved, discarded)' % (Jt, key)); continue
        record('Z1', 'optimized Fock weights + thermal(%g), J <= %g (objective %s)' % (nb, Jt, 'zeta/psi' if key == 'psi' else 'zeta/(J ln)'), o2['J'], o2['zeta'], o2['Z2'])
print('      [%.0f s]' % (time.time() - t0), flush=True)

# ================================================================================================ Z2 ripples
print('Z2  ripples on a flat background (exact one-dimensional integrals over a period; the wave number grows as J -> 0)')


def ripple(coef, k):
    """q = sum_m coef[m] cos(m k X) (coef[0] = 1):  D = (1/4) d_X^2;  J = mean(q'^2/(4q)),  zeta = mean((D^2 q + D q) ln q) = mean(B_11 (V-1)),  Z_2 = mean(B_22 V)"""
    ms = np.arange(len(coef)); c = np.asarray(coef, float)

    def parts(th):
        cs = np.cos(np.outer(np.atleast_1d(th), ms)); sn = np.sin(np.outer(np.atleast_1d(th), ms))
        q = cs @ c; q1 = -(sn @ (c * ms * k)); q2 = -(cs @ (c * (ms * k) ** 2)); q4 = cs @ (c * (ms * k) ** 4)
        return q, q1, q2, q4

    def mean(fun):
        return integrate.quad(lambda th: float(fun(*parts(th))[0]), 0, pi, limit=800, epsabs=1e-300, epsrel=1e-12, points=[pi])[0] / pi
    J = mean(lambda q, q1, q2, q4: q1 ** 2 / (4 * q))
    zeta = mean(lambda q, q1, q2, q4: (q + q2 / 4) * 0.25 * (q2 * q - q1 ** 2) / q ** 2)
    zlog = mean(lambda q, q1, q2, q4: (q4 / 16 + q2 / 4) * np.log(q))
    Z2 = mean(lambda q, q1, q2, q4: (q4 / 16 + q2 + 2 * q) * (1 + 0.25 * (q2 * q - q1 ** 2) / q ** 2))
    return J, zeta, zlog, Z2


for lab, fam in (('classical (P >= 0): a = e^{-k^2/4}', 'cl'), ('W >= 0 limit: a = e^{-k^2/8}', 'w'), ('extreme quantum comb (all harmonics 2 e^{-m^2 k^2/8})', 'comb')):
    print('   %s' % lab)
    for k in ((3.0, 4.0, 7.0) if quick else (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0)):
        if (fam == 'cl' and k > 8) or k > 11:
            continue                                  # amplitudes below 1e-7: the float integrals lose their digits
        if fam == 'comb':
            M = int(np.ceil(sqrt(8 * 40) / k)) + 2
            coef = [1.0] + [2 * np.exp(-(mm * k) ** 2 / 8) for mm in range(1, M + 1)]
        else:
            coef = [1.0, np.exp(-k * k / (4.0 if fam == 'cl' else 8.0))]
        J, zeta, zlog, Z2 = ripple(coef, k)
        if abs(zlog - zeta) > 1e-6 * max(abs(zeta), J):
            print('      (k=%g: log formula %.6e vs direct %.6e)' % (k, zlog, zeta)); OK = False
        record('Z2', '%s, k = %g' % (lab.split(':')[0].split('(')[0].strip(), k), J, zeta, Z2)

# ================================================================================================ Z3 pure states with zeros (grid, log formula vs atoms)
print('Z3  pure non-diagonal states with zeros: log formula on the grid vs the exact atom sum  zeta = pi sum |Psi_1(a_k)|^2 - 1')


def D_ops(bx, q):
    Dq = bx.dd(q, 1, 1).real
    return Dq, bx.dd(q, 2, 2).real


def pure_zeta_exact(zeros, gamma, b):
    """pi sum_k |Psi_1(a_k)|^2 - 1,  Psi_1(a) = e^{-|a|^2/2} h'(a)/(sqrt(pi) ||h||) at a zero;  the norm from a fine grid"""
    bx = Box(12.0, 768)
    h = h_poly(bx, zeros, gamma, b)
    P = np.exp(-np.abs(bx.al) ** 2 / 2) * h / sqrt(pi)
    nrm = bx.I(np.abs(P) ** 2)
    tot = 0.0
    for i, a in enumerate(zeros):
        hp = np.exp(gamma * a * a / 2 + b * a) * np.prod([a - c for j, c in enumerate(zeros) if j != i])
        tot += np.exp(-abs(a) ** 2) * abs(hp) ** 2 / nrm
    return tot - 1


def hexzeros(a, rings):
    pts = []
    for i in range(-rings, rings + 1):
        for j in range(-rings, rings + 1):
            z = a * (i + j * np.exp(1j * pi / 3))
            if abs(z) <= a * rings + 1e-9:
                pts.append(z + 0.137 + 0.071j)
    return pts


PURE = [('2 zeros, squeezed', [0.7 + 0.2j, -0.9 - 0.5j], 0.3, 0.2 + 0.1j), ('5 random zeros', list(rng.normal(0, 1.2, 5) + 1j * rng.normal(0, 1.2, 5)), 0.0, 0.0),
        ('hex patch a=1.9 (7 zeros)', hexzeros(1.9, 1), 0.0, 0.0), ('hex patch a=1.9 (19 zeros)', hexzeros(1.9, 2), 0.0, 0.0)]
for lab, zs, gam, b in PURE:
    ze = pure_zeta_exact(zs, gam, b)
    vals = []
    for n in (384, 768):
        bx = Box(12.0, n)
        P = Psi_from_h(bx, h_poly(bx, zs, gam, b)); q = np.abs(P) ** 2
        Dq, D2q = D_ops(bx, q); lq = np.log(np.maximum(q, 1e-300))
        vals.append((-bx.I(Dq * lq), bx.I((D2q + Dq) * lq)))
    print('   %-28s J: log formula %.6f / %.6f (exact 1);   zeta: log formula %.5f / %.5f, atoms %.5f' % (lab, vals[0][0], vals[1][0], vals[0][1], vals[1][1], ze))
    OK &= abs(vals[1][0] - 1) < 2e-3 and abs(vals[1][1] - ze) < 5e-3
    record('Z3', 'pure, ' + lab, 1.0, ze, show=False)
    print('      zeta/psi(1) = %.4f   (psi(1) = %.4f; the infinite hexagonal lattice has zeta = 2.770)' % (ze / psi(1.0), psi(1.0)))

# ================================================================================================ Z4 non-diagonal deeply filled zeros
print('Z4  thermal(nbar) pedestal + eps x (pure state with zeros), log formulas on a local box (two grids)')


def filled(bx, qc, nb, eps, off=0.0):
    """J and zeta of (1-eps) thermal(nbar, centred at -off) + eps q_c by the log formulas:
       J = (1-eps)/a + int [ -(1-eps) D q_t ln(q/((1-eps) q_t)) - eps D q_c ln q ],
       zeta = -(1-eps)/a + int [ (1-eps)(D^2 q_t + D q_t) ln(q/((1-eps) q_t)) + eps (D^2 q_c + D q_c) ln q ]"""
    a = nb + 1.0
    w = bx.al + off; sw = np.abs(w) ** 2
    qt = np.exp(-sw / a) / (pi * a)
    Dt = (sw / a ** 2 - 1 / a) * qt
    D2t = (2 / a ** 2 - 4 * sw / a ** 3 + sw ** 2 / a ** 4) * qt
    Dc, D2c = D_ops(bx, qc)
    q = (1 - eps) * qt + eps * qc
    lrel = np.log1p(eps * qc / ((1 - eps) * qt)); lq = np.log(q)
    lq0 = lq - lq.max()                        # int D q_c = int (D^2 q_c + D q_c) = 0: a constant may be subtracted
    J = (1 - eps) / a + bx.I(-(1 - eps) * Dt * lrel - eps * Dc * lq0)
    zeta = -(1 - eps) / a + bx.I((1 - eps) * (D2t + Dt) * lrel + eps * (D2c + Dc) * lq0)
    return J, zeta


print(' validation against the radial tool (component |1>):')
for nb, eps in ((1e2, 1e-1), (1e4, 1e-2), (1e6, 1e-3), (1e8, 1e-2), (1e10, 1e-4)):
    out = []
    for n in (256, 512):
        bx = Box(10.0, n)
        P = Psi_from_h(bx, h_fock(bx, 1)); out.append(filled(bx, np.abs(P) ** 2, nb, eps))
    o = rad(RadState([('thermal', nb, 1 - eps), ('fock', 1, eps)]))
    dev = max(abs(out[1][0] / o['J'] - 1), abs(out[1][1] - o['zeta']) / o['J'])
    print('   nbar=%g eps=%g (eps*nbar = %g):  J %.6e / %.6e (radial %.6e);  zeta %+.6e / %+.6e (radial %+.6e)   dev %.1e' % (
        nb, eps, eps * nb, out[0][0], out[1][0], o['J'], out[0][1], out[1][1], o['zeta'], dev))
    OK &= dev < 3e-3
print(' non-diagonal components:')
unres = 0
for lab, zs, gam, b in PURE:
    ze = pure_zeta_exact(zs, gam, b)
    for nb in ((1e4, 1e8) if quick else (1e2, 1e4, 1e6, 1e8, 1e10)):
        for eps in ((1e-2,) if quick else (0.3, 1e-2, 1e-4)):
            out = []
            for n in (256, 512):
                bx = Box(12.0, n)
                P = Psi_from_h(bx, h_poly(bx, zs, gam, b)); out.append(filled(bx, np.abs(P) ** 2, nb, eps, off=0.3 * sqrt(nb)))
            if abs(out[0][1] - out[1][1]) > 5e-3 * max(abs(out[1][1]), out[1][0]) or abs(out[0][0] / out[1][0] - 1) > 5e-3:
                unres += 1; continue
            J, zeta = out[1]
            record('Z4', 'thermal(%g) + %g x [%s]' % (nb, eps, lab), J, zeta, show=(eps == 1e-2 and nb in (1e4, 1e8)))
            if eps == 1e-2 and nb == 1e8:
                print('      deep limit: zeta/eps = %.4f   (pure component: zeta = %.4f);   J/eps = %.4f' % (zeta / eps, ze, J / eps))
print('   (%d states discarded by the two-grid guard)' % unres)

# ================================================================================================ summary
print('SUMMARY  %d states' % len(rows))
bands = [(0.3, 1.0000001), (1e-2, 0.3), (1e-4, 1e-2), (1e-6, 1e-4), (0.0, 1e-6)]
for lo, hi in bands:
    rs = [r for r in rows if lo < r['J'] <= hi]
    if rs:
        b = max(rs, key=lambda r: r['ratio'])
        print('   %8.0e < J <= %-8.0e (%3d states): max zeta/psi(J) = %+.4f  [%s];  max Z\' lhs/X = %.4f;  max zeta/(J(1+ln 1/J)) = %+.3f' % (
            lo, min(hi, 1), len(rs), b['ratio'], b['state'][:50], max(r['two'] for r in rs), max(r['z_log'] for r in rs)))
mx = max(r['ratio'] for r in rows); mx2 = max(r['two'] for r in rows); mx3 = max(r['three'] for r in rows if r['three'] is not None)
print('   theorem Z\':  max zeta/psi(J) = %.4f,  max [S_0 Z_0 + S_1 Z_1]/X = %.4f,  with the j = 2 term: %.4f   (all must be <= 1)  -> %s' % (mx, mx2, mx3, 'NOT BROKEN' if max(mx, mx2, mx3) <= 1 + 1e-9 else 'BROKEN'))
OK &= max(mx, mx2, mx3) <= 1 + 1e-9
nf2 = sum(r['false2'] > 1 for r in rows); nf3 = sum(r['zeta'] > 0.3 * sqrt(r['J']) for r in rows); nf4 = sum(r['zeta'] > 0.5 * r['J'] * (1 + log(1 / r['J'])) for r in rows)
print('   power checks:  false "S_0 Z_0 + 2 S_1 Z_1 <= X" broken by %d states;  false "zeta <= 0.3 sqrt J" by %d;  false "zeta <= 0.5 J(1 + ln 1/J)" by %d' % (nf2, nf3, nf4))
OK &= nf2 > 0 and nf3 > 0 and nf4 > 0
small = [r for r in rows if r['J'] < 1.4e-4]
if small:
    print('   in the range of the corner (J < 1.4e-4, %d states):  max zeta/psi(J) = %.4f,  max zeta/(J(1 + ln 1/J)) = %.3f  (the sqrt J form of theorem Z\' is not sharp there)' % (
        len(small), max(r['ratio'] for r in small), max(r['z_log'] for r in small)))
json.dump(rows, open(outf, 'w'), indent=0)
print('FM ATTACK Z: %s   [%.0f s]' % ('theorem Z\' not broken; log formulas confirmed; power checks detected' if OK else 'CHECK FAILED', time.time() - t0))
sys.exit(0 if OK else 1)
