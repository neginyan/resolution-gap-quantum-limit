"""Stage FR, strengthening A, numerical checks of the two-shift expansion (written before the proof was attempted; see PLAN_FR.md A-3).

For a density operator rho, widths sigma^2 >= hbar/2, eta = hbar/(2 sigma^2) = 1/theta, c = sqrt(hbar/2), t = c/2, t1 = theta t:

 (E1) pointwise:  4 c^2 [(sin z W) * N_{sigma^2}](alpha + iu)  =  E0 e^{-u^2} Im[e^{iz} sum_{j,l} i^{j-l} (u+t1)^j (u-t1)^l B'_jl(alpha)/(j! l!)],
        E0 = e^{-t^2 theta (2 - theta)},  B'_jl = Landau-level amplitudes of the channel image rho'.
      left side: FFT convolution of the closed-form Wigner function; right side: exact polynomial algebra in the Fock basis.
 (E2) end to end:  eta sigma J_sigma g_Q  =  (3A+B)/2 - sum_n (flux_n + Moy_n)  and
                   = Gamma + delta_1 C_1 + c_A script-A + c_B script-B - sum_{n>=3}(flux_n + Moy_n)   (theta-dependent coefficients)
 (E3) power: four deliberately wrong versions must be detected (t1 <-> t, a leftover phase, the sign of i, E0 = e^{-t^2}, the eta = 1 coefficients)
 (E4) the generalized relative bound  |eta sigma J g_Q - Gamma| <= c Theta_theta(J) sqrt(S_p) + c^2[(1/6 + theta/4) J + r_3^theta + R_4^theta]
      on the same families and on random mixtures; and the same with the eta = 1 right side (is the theta-dependence needed?)
usage: python3 fr_expansion_check.py [--quick]"""
import sys, time
import numpy as np
from math import factorial
import frlib
from frlib import Mix, coh, fock, dfock, thermal, join, Two, Box, rhs_theta

QUICK = '--quick' in sys.argv
rng = np.random.default_rng(20261212)


def catv(b, sign, N=36):
    return coh(b, N) + sign * coh(-b, N)


def families():
    F = []
    F.append(Mix([1], [coh(0.7 + 0.3j)], 'coherent'))
    F.append(Mix([1], [fock(1)], 'number |1>'))
    F.append(Mix([1], [fock(2)], 'number |2>'))
    F.append(Mix([1], [fock(3)], 'number |3>'))
    F.append(Mix([1], [catv(1.2, +1)], 'even cat'))
    F.append(Mix([1], [catv(1.0j, -1)], 'odd cat (along p)'))
    F.append(thermal(0.5))
    F.append(join([(0.5, thermal(0.3)), (0.3, Mix([1], [fock(2)])), (0.2, Mix([1], [catv(1.1, +1)]))], 'thermal + |2> + cat'))
    F.append(join([(0.6, Mix([1], [coh(0.8)])), (0.4, Mix([1], [coh(-0.5 + 0.6j)]))], 'two coherent states (mixture)'))
    F.append(Mix([1], [dfock(1, 0.6 - 0.4j)], 'displaced |1>'))
    F.append(Mix([1], [fock(0, 5) + 0.8 * fock(2, 5) + 0.3j * fock(5, 5)], 'superposition |0>+|2>+|5>'))
    return F


def random_mix(k):
    ncomp = int(rng.integers(1, 4))
    cs = []
    for _ in range(ncomp):
        N = int(rng.integers(1, 7))
        v = rng.normal(size=N + 1) + 1j * rng.normal(size=N + 1)
        v = v * np.exp(-0.5 * np.arange(N + 1))
        if rng.random() < 0.5:
            v = dfock(int(rng.integers(0, 3)), complex(rng.normal(), rng.normal()) * 0.6)
        cs.append(v)
    return Mix(rng.random(ncomp) + 0.05, cs, 'random %d' % k)


ETAS = (0.5, 0.7, 0.9, 0.99, 1.0)
CS = (0.3,) if QUICK else (0.1, 0.3)
bx = Box(7.0, 192 if QUICK else 256)
NMAX = 12
T0 = time.time()
E2Z = {}
ok_all = True
print('Stage FR: checks of the two-shift expansion   (grid L = 7, n = %d; Landau sum to order %d)' % (bx.n, NMAX))
print('(E1)+(E2): maximal errors over the families, per eta')
print('  %-6s %-5s | %-12s %-12s | %-12s %-12s | %-11s %-11s %-11s %-11s %-11s' % (
    'eta', 'c', 'E1 (u=0)', 'E1 (u=+-t)', 'E2 series', 'E2 coeffs', 'W:swap', 'W:phase', 'W:sign', 'W:E0', 'W:eta=1'))
worst_ratio = {}; worst_ratio1 = {}
fams = families()
for c in CS:
    for eta in ETAS:
        th = 1 / eta
        e1 = e1u = e2 = e2c = e2z = 0.0
        wr = dict(swap=1e9, phase=1e9, sign=1e9, E0=1e9, notheta=1e9)
        for mix in fams:
            S = Two(bx, mix, c, th, NMAX)
            sc = np.abs(S.Xdir).max()
            # the two pipelines agree on the density itself
            assert np.abs(S.q - S.qB).max() < 1e-9 * S.q.max() + 1e-12, mix.name
            d0 = np.abs(S.Xdir - S.Xsum(0.0)).max() / sc
            e1 = max(e1, d0)
            for u in (S.t, -S.t, 0.37 * S.t):
                du = np.abs(bx.shiftY(S.Xdir, u) - S.Xsum(u)).max() / sc
                e1u = max(e1u, du)
            for v in ('swap', 'phase', 'sign', 'E0'):
                dv = max(np.abs(bx.shiftY(S.Xdir, u) - S.Xsum(u, variant=v)).max() / sc for u in (0.0, S.t))
                wr[v] = min(wr[v], dv)
            ser = S.series()
            Gser = (3 * S.A + S.Bv) / 2 - sum(f + m for f, m in ser)
            scale = max(abs(S.Gdir - S.Gamma), c * c * S.J)        # the size of the remainder (what the theorem controls)
            # pure states with zeros at eta = 1: the box average of the score has logarithmic singularities; looser accuracy there
            zero_free = mix.name in ('coherent', 'thermal(0.50)', 'thermal + |2> + cat', 'two coherent states (mixture)')
            if eta < 0.99 or zero_free:
                e2 = max(e2, abs(S.Gdir - Gser) / scale)
            else:
                e2z = max(e2z, abs(S.Gdir - Gser) / scale)
            d1, cA, cB = S.coeffs()
            sA, sB = S.AB()
            Gco = S.Gamma + d1 * S.C1 + cA * sA + cB * sB - sum(f + m for f, m in ser[3:])
            e2c = max(e2c, abs(Gser - Gco) / scale)
            if eta < 1 and abs(S.Gdir - S.Gamma) > 1e-3 * c * c * S.J:      # states whose remainder does not vanish by symmetry
                serw = S.series(variant='notheta')
                Gw = (3 * S.A + S.Bv) / 2 - sum(f + m for f, m in serw)
                wr['notheta'] = min(wr['notheta'], abs(S.Gdir - Gw) / scale)
            # (E4) on the families
            lhs = abs(S.Gdir - S.Gamma)
            r = lhs / rhs_theta(S.J, c, S.Sp, th)
            r1 = lhs / rhs_theta(S.J, c, S.Sp, 1.0)
            key = (c, eta)
            if r > worst_ratio.get(key, (0, ''))[0]:
                worst_ratio[key] = (r, mix.name)
            if r1 > worst_ratio1.get(key, (0, ''))[0]:
                worst_ratio1[key] = (r1, mix.name)
        print('  %-6g %-5g | %-12.2e %-12.2e | %-12.2e %-12.2e | %-11.2e %-11.2e %-11.2e %-11.2e %-11s' % (
            eta, c, e1, e1u, e2, e2c, wr['swap'], wr['phase'], wr['sign'], wr['E0'], ('%.2e' % wr['notheta']) if eta < 1 else '(same)'))
        E2Z[(c, eta)] = e2z
        ok_all &= e1 < 1e-8 and e1u < 1e-8 and e2 < 1e-6 and e2z < 5e-2 and e2c < 1e-8
        if eta < 1:
            ok_all &= min(wr['swap'], wr['phase'], wr['E0']) > 1e3 * max(e1, e1u, 1e-12) and wr['sign'] > 1e-3 and wr['notheta'] > 1e3 * e2
        else:
            ok_all &= wr['sign'] > 1e-3
print('    eta >= 0.99: E2 is taken over the states without zeros (coherent, thermal, mixtures); on the states with zeros or near-zeros of q the direct')
print('    box average of the score is limited by the grid: ' + ', '.join('c = %g, eta = %g: %.1e' % (k[0], k[1], v) for k, v in sorted(E2Z.items()) if k[1] >= 0.99) + '.')
print('    E1: relative to max|X|.  E2: relative to max(|G - Gamma|, c^2 J).  W: the smallest error of each wrong version over the families')
print('    (at eta = 1 the versions swap, phase, E0 coincide with the right one by construction, so only "sign" is a test there;')
print('     W:eta=1 = the end-to-end sum with the eta = 1 coefficients, over the states whose remainder does not vanish by symmetry).')

print('(E4) the generalized relative bound: max over states of |eta sigma J g_Q - Gamma| / right side')
NR = 6 if QUICK else 24
for c in CS:
    for eta in ETAS:
        if eta == 1.0:
            continue
        th = 1 / eta
        key = (c, eta)
        for k in range(NR):
            mix = random_mix(k)
            S = Two(bx, mix, c, th, 3)
            lhs = abs(S.Gdir - S.Gamma)
            r = lhs / rhs_theta(S.J, c, S.Sp, th); r1 = lhs / rhs_theta(S.J, c, S.Sp, 1.0)
            if r > worst_ratio[key][0]:
                worst_ratio[key] = (r, mix.name)
            if r1 > worst_ratio1[key][0]:
                worst_ratio1[key] = (r1, mix.name)
for key in sorted(worst_ratio):
    c, eta = key
    print('    c = %-4g eta = %-5g  with theta = 1/eta: %.4f (%s)    with the eta = 1 right side: %.4f (%s)' % (
        c, eta, worst_ratio[key][0], worst_ratio[key][1], worst_ratio1[key][0], worst_ratio1[key][1]))
    ok_all &= worst_ratio[key][0] <= 1.0
print('    (ratios <= 1: the bound is not broken.  The second column tells whether the theta-dependence of the right side was needed on these states.)')
print('time %.0f s' % (time.time() - T0))
print('FR EXPANSION CHECK: ALL PASS' if ok_all else 'FR EXPANSION CHECK: SOMETHING FAILED')
sys.exit(0 if ok_all else 1)
