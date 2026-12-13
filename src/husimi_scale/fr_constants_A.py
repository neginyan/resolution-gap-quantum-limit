"""Stage FR, strengthening A: the constants of the theorem "one pair (c, C) for all widths sigma^2 >= hbar/2", in interval arithmetic.
Reuses, unchanged: fn_constants.py (the certified functions of the Husimi-scale proof: psibar, zbar_j, u_jl, k_jl, the tail induction)
and blurred_constants.py (= src/blurred/constants.py of the repository, the certified functions of the proof for eta < 1).

Notation: eta = hbar/(2 sigma^2) = 1/theta,  c = sqrt(eta) sigma = sqrt(hbar/2) (base scale),  t = c/2,  t1 = theta t.

Part 1 (eta in [1/2, 1], theta in [1, 2]): the two-shift expansion gives, for the channel image rho' at the base scale c,
     |G - Gamma| <= c Theta_theta(J) sqrt(S_p) + c^2 [(1/6 + theta/4) J + r_3^theta(J, c) + R_4^theta(c)],        G = eta sigma J_sigma g_Q,
     Theta_theta = (theta/4 + 1/(12 theta)) sqrt(x_2) + (theta/4) sqrt(x_V),
     r_3^theta = theta^2 U_3/8 + theta^3 Kbar_3/16,    R_4^theta = sum_{n>=4} c^{n-3} (theta^{n-1} U_n/2^n + theta^n Kbar_n/2^{n+1}),
     Kbar_n formed with kbar_jl = kappa_jl + t1^2 int_0^1 s^2 P_jl ds  >=  eta k^theta_jl/theta^n.
   Every term increases with theta, so theta = 2 bounds all theta in [1, 2].
   Split by the information as in Sec. IX.A, with Gamma >= c J m(c) (Theorem 52 for rho' at the width c):
     inside  (J <= J0):  |G - Gamma| <= b Gamma,   b the positive root with  x = Theta_theta(J0)/sqrt(alpha_1), alpha_1 = 1/(2 (pi^2 + theta c_1^2));
     outside (J > J0):   |G - Gamma| <= beta_out Gamma.
Part 2 (eta in [0, 1/2]): Theorem 5 with the constants of eta = 1/2 holds for every eta <= 1/2 (every term is monotone in eta).
Part 3: the final pair (c, C).
usage: python3 fr_constants_A.py"""
import sys, io, contextlib
from fractions import Fraction as Fr
from math import factorial

OK = True
buf = io.StringIO()
src = open('fn_constants.py').read().replace('sys.exit(0 if OK else 1)', '')
g = {'__name__': 'fn_constants'}
with contextlib.redirect_stdout(buf):
    exec(compile(src, 'fn_constants.py', 'exec'), g)
print('fn_constants.py re-checked on loading: %s' % ('all claims hold' if g['OK'] else 'FAILED'))
OK &= g['OK']
iv, Iv = g['iv'], g['Iv']
hi, lo_, UP, LO, sq = g['hi'], g['lo_'], g['UP'], g['LO'], g['sq']
psibar, u_table, k_up, CA, CCA = g['psibar'], g['u_table'], g['k_up'], g['CA'], g['CCA']
try:
    import blurred_constants as bc                 # stand-alone copy (stage FR working directory)
except ImportError:                                # inside the repository: src/blurred/constants.py
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'blurred'))
    import constants as bc


def claim(text, cond):
    global OK
    OK &= bool(cond)
    print('    [%s] %s' % ('ok' if cond else 'FAILED', text))


# ------------------------------------------------------------------------------------------------ Part 1
def R4t(c, th):
    """R_4^theta(c); the tail n >= 15 uses u_jl <= 4 2^n sqrt(n!) (c <= 1/5) and kbar_jl <= 2 2^n:
       each of the two terms is <= 4 c^{-3} (4 theta c)^n/sqrt(n!), and the sum over n >= 15 is <= 2 x the first term when 4 theta c <= 2."""
    assert 4 * th * c <= 2 and c <= Fr(1, 5)
    u = u_table(c)
    cc = Iv(c); t1sq = th * th * c * c / 4
    tot = Iv(0)
    for n in range(4, 15):
        U = Iv(0); K = Iv(0)
        for j in range(n + 1):
            w = u[(j, n - j)] / Iv(factorial(j) * factorial(n - j))
            U = U + w; K = K + k_up(j, n - j, t1sq) * w
        tot = tot + cc ** (n - 3) * (Iv(th) ** (n - 1) * U / 2 ** n + Iv(th) ** n * K / 2 ** (n + 1))
    n0 = 15
    first = Iv(8) * (Iv(4 * th) * cc) ** n0 / cc ** 3 / LO(iv.sqrt(Iv(Fr(factorial(n0)))))
    return UP(tot + 2 * first)


def kbar_ok(th, c):
    """kbar_jl <= 2 2^n for n <= 40 (used in the tail): kappa_jl <= int (P + 2) <= 2^n + 2 and t1^2 int s^2 P <= t1^2 2^n/3"""
    t1sq = Iv(th * th * c * c / 4)
    return all((Iv(2 ** n + 2) + t1sq * Iv(Fr(2 ** n, 3))) <= Iv(2 * 2 ** n) for n in range(4, 41))


def relt(J0, c, th):
    pb = Iv(psibar(J0)[0]); J = Iv(J0); s = Iv(c); T = Iv(th)
    xV = UP(pb + 2 * J); x2 = UP(pb + 3 * J)
    if x2.hi > 2:
        x2 = Iv(2)
    y30 = sq(6 * J)
    y21 = UP(s * sq(J * x2) + sq(xV * x2) + 2 * J)
    y12 = UP(s * (2 * sq(J) + sq(xV * J) + s * J) + 5 * J + pb)
    t1sq = th * th * c * c / 4
    U3 = UP(y30 / 3 + (y21 + y12) / 2); K3 = UP(k_up(3, 0, t1sq) * y30 / 3 + k_up(2, 1, t1sq) * (y21 + y12) / 2)
    return dict(psibar=pb, xV=xV, x2=x2, r3=UP(T ** 2 * U3 / 8 + T ** 3 * K3 / 16),
                Th=UP((T / 4 + 1 / (12 * T)) * sq(x2) + (T / 4) * sq(xV)), jcoef=UP(Iv(Fr(1, 6)) + T / 4))


_R = {}


def R4c(c, th):
    if (c, th) not in _R:
        _R[(c, th)] = R4t(c, th)
    return _R[(c, th)]


def bracket_t(J0, c, th):
    r = relt(J0, c, th)
    al = LO(Iv(1) / (2 * (iv.PI * iv.PI + Iv(th) * Iv(c) * Iv(c))))
    x = UP(r['Th'] / iv.sqrt(al))
    rho = UP((r['jcoef'] * Iv(J0) + r['r3'] + R4c(c, th)) / al)
    a = UP(x / iv.sqrt(Iv(2)) + rho)
    return UP((a + iv.sqrt(a * a + 2 * x * x)) / 2), r


def c_over_m(c):
    return UP(Iv(c) * iv.sqrt(iv.ln(Iv(1) / Iv(c)) + Iv(CCA)) / Iv(CA))


def beta_out_t(J0, c, th):
    r = relt(J0, c, th)
    sm = c_over_m(c)
    t1 = UP(iv.sqrt(Iv(Fr(5, 2)) * sm) * r['Th'] / iv.sqrt(Iv(J0)))
    t2 = UP(sm * (r['jcoef'] * Iv(J0) + r['r3'] + R4c(c, th)) / Iv(J0))
    return UP(t1 + t2), t1, t2


print('Part 1: eta in [1/2, 1]  (theta = 1/eta in [1, 2]); the worst case theta = 2 bounds all theta')
TH = Fr(2)
claim('theta = 1 reproduces the Husimi-scale constants: R_4^1(2.3e-8) = R_4(2.3e-8) <= 1.9e-8, jcoef = 5/12, and b(5e-7, 2.3e-8) <= 0.11367',
      R4t(Fr(23, 10 ** 9), Fr(1)) <= Iv('1.9e-8') and relt(Fr(5, 10 ** 7), Fr(23, 10 ** 9), Fr(1))['jcoef'] <= Iv(Fr(5, 12)) + Iv('1e-50')
      and bracket_t(Fr(5, 10 ** 7), Fr(23, 10 ** 9), Fr(1))[0] <= Iv('0.11367'))
claim('tail: kbar_jl <= 2 2^n for 4 <= n <= 40 at theta = 2, c <= 1/10 (and for all n: 2^n + 2 + t1^2 2^n/3 <= 2 2^n when 2^n >= 4, t1 <= 1)', kbar_ok(TH, Fr(1, 10)))
claim('the coefficients: theta/4 + 1/(12 theta) is increasing on [1, 2] (derivative 1/4 - 1/(12 theta^2) >= 1/6); values 1/3 at 1 and 13/24 at 2',
      Fr(1, 4) - Fr(1, 12) > 0 and Fr(2, 4) + Fr(1, 24) == Fr(13, 24))
RES = {}
TABLE = ((Fr(23, 10 ** 9), Fr(486, 10 ** 9)), (Fr(1, 10 ** 8), Fr(218, 10 ** 9)), (Fr(6, 10 ** 10), Fr(143, 10 ** 10)), (Fr(1, 10 ** 10), Fr(25, 10 ** 10)), (Fr(1, 10 ** 12), Fr(275, 10 ** 13)))
for cst, J0 in TABLE:
    b_in, r = bracket_t(J0, cst, TH)
    bo, t1, t2 = beta_out_t(J0, cst, TH)
    beta = b_in if b_in.hi > bo.hi else bo
    RES[cst] = (J0, b_in, bo, beta)
    up5 = lambda v: __import__('math').ceil(hi(v) * 1e5 + 1e-9) / 1e5           # rounded up to 5 decimals
    print('    c <= %-8g J0 = %.2e:  Theta_2(J0) <= %.5f  r_3 <= %.3e  R_4 <= %.3e | inside b <= %.5f;  outside beta_out <= %.5f (= %.5f + %.5f);  beta <= %.5f' % (
        float(cst), float(J0), up5(r['Th']), hi(r['r3']) * 1.0005, hi(R4c(cst, TH)) * 1.0005, up5(b_in), up5(bo), up5(t1), up5(t2), up5(beta)))
S6 = Fr(6, 10 ** 10)
claim('sigma <= 6e-10, every eta in [1/2, 1]:  |sigma J g_Q - Gamma| <= 0.0846 Gamma', RES[S6][3] <= Iv('0.0846'))
claim('sigma <= 2.3e-8, every eta in [1/2, 1]:  |sigma J g_Q - Gamma| <= 0.2212 Gamma', RES[Fr(23, 10 ** 9)][3] <= Iv('0.2212'))
claim('sigma <= 1e-8: beta <= 0.1766;  sigma <= 1e-10: beta <= 0.0535;  sigma <= 1e-12: beta <= 0.0169',
      RES[Fr(1, 10 ** 8)][3] <= Iv('0.1766') and RES[Fr(1, 10 ** 10)][3] <= Iv('0.0535') and RES[Fr(1, 10 ** 12)][3] <= Iv('0.0169'))
claim('c/m(c) is increasing on (0, 1/e)  (d/dc [c^2 (ln(1/c) + C_a)] = c (2 ln(1/c) + 2 C_a - 1) > 0)', 2 * CCA - 1 > 0)
# the strain-deficit form, Theorem 9 branch eta >= 1/2:  Gamma/(sigma J) >= sqrt(1/2) 0.01958/sqrt(l + ln2/2 + 3.4474) >= 0.0138/sqrt(l + 3.80)
ln2h = iv.ln(Iv(2)) / 2
claim('strain-deficit form for eta >= 1/2 (Theorem 9): sqrt(1/2) 0.01958 >= 0.0138 and ln(2)/2 + 3.4474 <= 3.80',
      iv.sqrt(Iv(Fr(1, 2))) * Iv('0.01958') >= Iv('0.0138') and ln2h + Iv('3.4474') <= Iv('3.80'))
cH = {k: LO(Iv('0.0138') * (1 - v[3])) for k, v in RES.items()}
claim('eta in [1/2, 1], sigma <= 6e-10:  g_Q >= (1 - beta) 0.0138/sqrt(l + 3.80) >= 0.0126/sqrt(l + 3.80)', cH[S6] >= Iv('0.0126'))
claim('eta in [1/2, 1], sigma <= 2.3e-8: g_Q >= 0.0107/sqrt(l + 3.80)', cH[Fr(23, 10 ** 9)] >= Iv('0.0107'))

# ------------------------------------------------------------------------------------------------ Part 2
print('Part 2: eta in [0, 1/2]  (Theorem 5 with the constants of eta = 1/2, for every eta <= 1/2)')
A0 = bc.A0


def bracket_sup(etamax, J0, tauW):
    """the bracket b_1 + b_2 + b_3 of Step 1 with every factor at its supremum over eta in [0, etamax]:
       kappa, eta, e^eps, theta_0 at etamax (all increasing in eta), sigma <= a <= A0.  Each of b_1, b_2, b_3 is a sum of products of
       nonnegative increasing functions of these, at fixed J~_0."""
    eta, kap, eeps, th0, eth = bc.common(etamax)
    J0 = Iv(Fr(J0)); al = bc.alpha0()
    assert J0 < bc.exp(-Iv(tauW)) / Iv(tauW) and J0 < 1 / (bc.exp(Iv(1)) * Iv(tauW))
    Xi2t = J0 * (bc.ln(1 / (Iv(tauW) * J0)) / (1 - Iv(tauW)) + 1)
    Xi = Iv(kap) * bc.sqrt(Xi2t)
    hn = bc.sqrt(J0 * bc.ln(1 / (Iv(tauW) * J0)) / (1 - Iv(tauW)))
    cM = eeps * Iv(eta ** 2 * kap) / 6
    Xip = Xi + 2 * cM * hn
    b1 = Xip * Xip / al + Xip / (2 * bc.sqrt(al))
    cM2 = eeps * eth * Iv(eta ** 2 * kap ** 2) / 6 * (bc.sqrt(Iv(2)) * Iv(eta) + bc.sqrt(1 + th0 * th0))
    b2 = cM2 * hn / al
    sJ = bc.sqrt(Iv(kap) * J0)
    b3 = sJ * (eeps * bc.sqrt(Iv(kap ** 3)) / bc.sqrt(Iv(6)) + sJ / 4 + Iv(A0) * Xi / 4) / al          # sigma <= A0
    return b1 + b2 + b3, (b1, b2, b3)


J0L, TW, TB, ST0 = Fr(101, 10 ** 7), Fr(1, 13), Fr(1, 40), Fr(602, 10 ** 12)
br, parts = bracket_sup(Fr(1, 2), J0L, TW)
claim('Step 1, every eta <= 1/2: for J~ <= 1.01e-5 the bracket b_1 + b_2 + b_3 <= %.4f + %.4f + %.4f <= 1/4' % tuple(float(p.hi) for p in parts), br <= Fr(1, 4))
jm = bc.Jmax(Fr(1, 2), ST0, TB)
claim('Step 2 at eta = 1/2: J~max(6.02e-10) <= %.4g <= 1.01e-5, the logarithm exceeds one, 4 C_o sigma~^2 <= 1/(e tau_B)' % float(jm['Jmax'].hi),
      jm['Jmax'] <= Iv(J0L) and jm['mono'] and jm['incr_ok'])
ok_m = True
for eta in (Fr(0), Fr(1, 10), Fr(1, 4), Fr(2, 5), Fr(49, 100)):
    j = bc.Jmax(eta, ST0, TB)
    ok_m &= bool(j['Jmax'] <= jm['Jmax'].hi) and j['mono']
claim('Step 2, monotone in eta: J~max(eta, sigma~) is increasing in C_o = 100 kappa^2 when the logarithm exceeds 1/2 (d/dC[C^2 (a - ln C)] = C(2(a - ln C) - 1));'
      ' spot check at eta = 0, 1/10, 1/4, 2/5, 49/100', ok_m)
ou = bc.outer_uniform()
claim('part (a), uniform in eta: delta_out <= %.5f <= 1/4' % float(ou['delta_out'].hi), ou['ok'])
cx = bc.c_X()
cL = Fr(3, 4) * cx * bc.sqrt(Iv(Fr(45, 100))) * bc.sqrt(Iv(Fr(1, 2)))
CL = bc.C_prime() + bc.ln(Iv(2)) / 2
claim('eta <= 1/2, sigma <= 6e-10:  g_Q >= c\'_eta/sqrt(l + C\'_eta) with c\'_eta >= 0.06857 sqrt(1/2) >= 0.0484 and C\'_eta <= 2.990 + ln(2)/2 <= 3.337',
      cL >= Iv('0.0484') and CL <= Iv('3.337'))
claim('the width: sigma~ = sigma sqrt(1 - eta) <= sigma <= 6e-10 <= 6.02e-10 = sigma~_0(1/2), and a = sigma sqrt(kappa) <= sqrt2 6e-10 <= 1e-2', Fr(6, 10 ** 10) <= ST0)

# ------------------------------------------------------------------------------------------------ Part 3
print('Part 3: one pair (c, C) for all widths')
claim('for every eta in [0, 1], sigma <= 6e-10, (Q1) and (H2):  g_Q >= 0.0126/sqrt(ln(1/sigma) + 3.80)'
      '   (eta <= 1/2: 0.0484/sqrt(l + 3.337);  eta >= 1/2: 0.0126/sqrt(l + 3.80))',
      cH[S6] >= Iv('0.0126') and cL >= Iv('0.0126') and CL <= Iv('3.80'))
claim('and sigma J g_Q >= 0.9154 Gamma (eta >= 1/2), >= 0.75 Gamma (eta <= 1/2)', (1 - RES[S6][3]) >= Iv('0.9154'))
print('ALL FR-A CONSTANT CLAIMS HOLD' if OK else 'SOME CLAIM FAILED')
sys.exit(0 if OK else 1)
