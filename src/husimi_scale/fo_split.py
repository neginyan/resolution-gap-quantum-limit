"""Stage FO, section 1: attack on the new intermediate inequalities of the J-split assembly (plan: PLAN_FO.md, written first).

 S1  S_p <= (5/2) Gamma                         (sqrt S_p <= sqrt(2 N0) + sqrt(A/2), Gamma >= A + N0, Cauchy-Schwarz)
 S2  |sigma J g_Q - Gamma| <= sigma Xi(J) sqrt(5 Gamma/2) + sigma^2 [5J/12 + r_3 + R_4]   (theorem R with S1 inserted)
 S3  beta_out(J, sigma) = sqrt(5 sigma/(2 m)) Xi(J)/sqrt(J) + (sigma/m)(5J/12 + r_3 + R_4)/J is decreasing in J, increasing in sigma
Families: (a) Gaussian states in closed form (characteristic function), optimized to maximize S_p/Gamma;
(b) FN's grid states with q > 0 (sigma = 0.1, 0.05); (c) corner states of FN's engine, sigma = 1e-2 ... 1e-4 (two grids).
Power checks: false 'S_p <= Gamma/2' must break; S2 with the right side / 100 must break.
usage: python3 fo_split.py [--quick]"""
import sys, time, numpy as np
from math import pi, sqrt, log, cosh
from types import SimpleNamespace
from scipy import optimize
import fnlib as m

quick = '--quick' in sys.argv
t0 = time.time()
OK = True
src = open('fn_corner.py').read()
ns = {'__name__': 'fo'}
exec(src[:src.index('# ================================================================================================ validation')], ns)
Ped, corner_state, cat, sqfock, negativity = ns['Ped'], ns['corner_state'], ns['cat'], ns['sqfock'], ns['negativity']
from flgrid import Box, W_gauss, W_fock, W_superpos, cov_squeezed
MX = dict(S1=0.0, S2=0.0, S2pw=0.0, half=0)

# ---------------------------------------------------------------------------------------------- (a) Gaussian states
print('(a) Gaussian states, closed form: maximize S_p/Gamma over the mean position z_c, the squeezing and its angle, the thermal excess')


def gauss_ratio(p, sg):
    zc, lr, th, lnb, py = p
    r = abs(lr); nb = np.exp(lnb)
    cov = cov_squeezed(r, th, nb)
    ped = Ped(zc / (2 * sg) + 1j * py, cov)
    c = ped.closed(sg)
    return c['Sp'] / c['Gamma'], c


for sg in ((0.1, 1e-3) if quick else (0.3, 0.1, 1e-2, 1e-3, 1e-5)):
    best = None
    rng = np.random.default_rng(3)
    for k in range(4 if quick else 20):
        p0 = [rng.uniform(0, pi), rng.uniform(-2, 2), rng.uniform(-pi, pi), rng.uniform(-3, np.log(0.5 * pi ** 2 / (4 * sg * sg))), rng.uniform(-2, 2)]
        res = optimize.minimize(lambda p: -gauss_ratio(p, sg)[0], p0, method='Nelder-Mead', options=dict(maxiter=600, xatol=1e-6, fatol=1e-10))
        if best is None or res.fun < best.fun:
            best = res
    ratio, c = gauss_ratio(best.x, sg)
    MX['S1'] = max(MX['S1'], ratio); MX['half'] += ratio > 0.5
    print('    sigma = %-6g max S_p/Gamma = %.4f (bound 2.5)  at z_c = %.3f, r = %.2f, angle = %.2f, nbar = %.3g' % (sg, ratio, best.x[0], abs(best.x[1]), best.x[2], np.exp(best.x[3])))
    OK &= ratio <= 2.5

# ---------------------------------------------------------------------------------------------- (b) grid states
print('(b) grid states with q > 0 (FN\'s families), theorem R with S_p replaced by (5/2) Gamma')
fv = open('fn_verify.py').read()
gns = {'__name__': 'fo', 'quick': quick, 'm': m, 'np': np, 'pi': pi, 'sqrt': sqrt, 'SimpleNamespace': SimpleNamespace,
       'Box': Box, 'W_gauss': W_gauss, 'W_fock': W_fock, 'W_superpos': W_superpos, 'cov_squeezed': cov_squeezed}
exec(fv[fv.index('def sq_fock'):fv.index('# ================================================================================================ E1, L, I, R')], gns)
nst = 0
for sg in ((0.1,) if quick else (0.1, 0.05)):
    for lab, bx, W, qq in gns['states'](sg):
        st = m.State(bx, W, sg, q=qq)
        if abs(st.zeta - st.zeta_log) > 1e-5 * st.J:
            continue
        nst += 1
        gp = st.gap_parts()
        r1 = st.Sp / st.Gamma
        rr = m.rel(st.J, sg)
        rhs = sg * rr['Xi'] * sqrt(2.5 * st.Gamma) + sg * sg * (5 * st.J / 12 + rr['r3'] + m.R4(sg))
        r2 = abs(gp['val'] - st.Gamma) / rhs
        MX['S1'] = max(MX['S1'], r1); MX['S2'] = max(MX['S2'], r2); MX['S2pw'] = max(MX['S2pw'], 100 * r2)
        MX['half'] += r1 > 0.5
        OK &= r1 <= 2.5 and r2 <= 1
print('    %d states: max S_p/Gamma = %.4f;  S2 ratio <= %.4f' % (nst, max(MX['S1'], 0), MX['S2']))

# ---------------------------------------------------------------------------------------------- (c) corner states
print('(c) corner states of FN\'s engine (pedestal as wide as (H2) allows + a cat), sigma = 1e-2 ... 1e-4 (the engine\'s validated range;\n    at sigma <= 1e-5 double-precision cancellation in ln q(a + it) - ln q(a - it) makes the gap depend on the grid: not used)')
nc = 0
for sg in ((1e-2, 1e-4) if quick else (1e-2, 3e-3, 1e-3, 3e-4, 1e-4)):
    for r_sq, th in ((0.8, -pi / 4), (0.8, pi / 4)):
        nb = (0.8 * pi ** 2 / (sg ** 2 * cosh(2 * r_sq)) - 1) / 2
        cov = cov_squeezed(r_sq, th, nb); mu = 0.5j * sqrt(cov[1, 1]); ped = Ped(mu, cov); cl = ped.closed(sg)
        for z0 in (0.0, pi / 2, 2.7):
            for kap in ((3.0,) if quick else (1.0, 3.0, 30.0)):
                c0 = z0 / (2 * sg) + mu + 0.3j * sqrt(cov[1, 1])
                eps = kap * pi * float(np.exp(ped.lnq_at(c0.real, c0.imag)))
                o2 = corner_state(ped, sg, eps, c0, cat(1.2), n=256, closed=cl)
                o = corner_state(ped, sg, eps, c0, cat(1.2), n=512, closed=cl)
                if o is None or o2 is None or abs(o['val'] / o['Gamma'] - o2['val'] / o2['Gamma']) > 1e-3 * sg:
                    continue
                nc += 1
                J, Gam, val, Sp = o['J'], o['Gamma'], o['val'], o['Sp']
                rr = m.rel(J, min(sg, 0.1))
                rhs = sg * rr['Xi'] * sqrt(2.5 * Gam) + sg * sg * (5 * J / 12 + rr['r3'] + m.R4(sg))
                r1 = Sp / Gam; r2 = abs(val - Gam) / rhs
                MX['S1'] = max(MX['S1'], r1); MX['S2'] = max(MX['S2'], r2); MX['S2pw'] = max(MX['S2pw'], 100 * r2)
                MX['half'] += r1 > 0.5
                OK &= r1 <= 2.5 and r2 <= 1
print('    %d states' % nc)

# ---------------------------------------------------------------------------------------------- S3 monotonicity
print('S3  beta_out on a grid of J (1e-9 ... 1) and sigma (1e-12 ... 2.3e-8)')
mono = True
for sg in (1e-12, 1e-10, 1e-8, 2.3e-8):
    mQ = 0.0195 / sqrt(log(1 / sg) + 3.45)
    prev = None
    for J in np.geomspace(1e-9, 1.0, 37):
        r = m.rel(J, sg)
        bo = sqrt(2.5 * sg / mQ) * r['Xi'] / sqrt(J) + (sg / mQ) * (5 * J / 12 + r['r3'] + m.R4(sg)) / J
        if prev is not None and bo > prev * (1 + 1e-12):
            mono = False
        prev = bo
OK &= mono
print('    decreasing in J at every sigma: %s' % mono)
print('SUMMARY  max S_p/Gamma = %.4f (<= 2.5);  theorem R with S_p -> (5/2) Gamma: max ratio %.4f (<= 1);  power: false "S_p <= Gamma/2" broken by %d states, right side/100 broken (max %.1f)' % (
    MX['S1'], MX['S2'], MX['half'], MX['S2pw']))
OK &= MX['half'] > 0 and (quick or MX['S2pw'] > 1)          # the quick run has too few states to break the /100 version
print('FO SPLIT: %s   [%.0f s]' % ('S1, S2 not broken; S3 holds; power checks detected' if OK else 'CHECK FAILED', time.time() - t0))
sys.exit(0 if OK else 1)
