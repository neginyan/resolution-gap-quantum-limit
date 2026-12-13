"""Stage FM: every constant of the report, in interval arithmetic (iv.py of paper L's repository, unchanged) and exact rationals.
Uses unchanged copies of iv.py and fi_constants.py (stage FI).  Constants of earlier stages are used exactly as stated there:
   theorem M (FK, with FL's correction of the hypotheses):  Gamma/(sigma J) >= c_a/sqrt(l + C_a),  c_a = 0.0195, C_a = 3.45,  sigma <= 2.3e-8, (H2)
   theorem O (FK):  f_O(gam) = 1 - 2 c_O/sqrt(gam) - (1/4 + C_D)/gam,  c_O = sqrt2/3 + sqrt(Z_1)/4,  C_D = 1/6 + C_3 (sigma <= 1/100)   (recomputed here)

 (1) theorem Z':  zeta = Z_1 - 1 <= psibar(J0) := [X - S_0(X)(1 - J0)]/S_1(X) - 1 for all J <= J0 (any X > 0; exact rational lower bounds of S_0, S_1)
 (2) the corner:  Gamma < gam sigma^2 and theorem M  =>  J < J0 := gam sigma0 sqrt(l0 + C_a)/c_a   (sigma sqrt(l + C_a) is increasing in sigma)
 (3) relative bounds at (J0, sigma0):  x_V = psibar + 2 J0,  x_2 = psibar + 3 J0,  y_30 = sqrt(6 J0),
       y_21 = sigma sqrt(J x_2) + sqrt(x_V x_2) + 2J,  y_12 = sigma(2 sqrt J + sqrt(x_V J) + sigma J) + 5J + psibar,
       r_3 = U_3/8 + K_3/16,  U_3 = y_30/3 + (y_21 + y_12)/2,  K_3 = k_30 y_30/3 + k_21 (y_21 + y_12)/2
 (4) R_4 = sum_{n>=4} sigma^{n-3} (U_n/2^n + K_n/2^{n+1}) + tail   (absolute bounds of FI)
 (5) inside bracket:  alpha = 1/(2(pi^2 + sigma^2)),  x = Xi/sqrt(alpha),  Xi = sqrt(x_2)/3 + sqrt(x_V)/4,  rho = (5 J0/12 + r_3 + R_4)/alpha,
       b = [(x/sqrt2 + rho) + sqrt((x/sqrt2 + rho)^2 + 2 x^2)]/2
 (6) assembly:  c = min(f_O(gam), 1 - b) c_a
usage: python3 fm_constants.py"""
import sys
from fractions import Fraction as Fr
import iv
from iv import Iv
import fi_constants as fc
from fi_constants import S_low, zbar, up, k_bound, constants

OK = True
f = lambda x: float(Iv.c(x).hi)
fl = lambda x: float(Iv.c(x).lo)
CA, CCA = Fr(195, 10000), Fr(345, 100)          # theorem M as stated: c_a = 0.0195, C_a = 3.45


def claim(text, cond):
    global OK
    OK &= bool(cond)
    print('    [%s] %s' % ('ok' if cond else 'FAILED', text))


def lo(x):
    x = Iv.c(x)
    return Iv(x.lo)


def psibar(J0):
    """exact rational upper bound of psi(J) for all J <= J0: scan a few rational X near sqrt(18 J0)"""
    X0 = float(iv.sqrt(Iv(18 * J0)).hi)
    best = None
    for mult in (Fr(8, 10), Fr(9, 10), Fr(1), Fr(11, 10), Fr(12, 10), Fr(14, 10)):
        X = Fr(X0).limit_denominator(10 ** 6) * mult
        if X > 4:
            X = Fr(87, 25)
        s0, s1 = S_low(0, X), S_low(1, X)
        assert s0 > 0 and s1 > 0
        v = (X - s0 * (1 - J0)) / s1 - 1
        if best is None or v < best[0]:
            best = (v, X)
    return best


def rel(J0, sig, verbose=False):
    """upper bounds of the relative quantities for all J <= J0, sigma <= sig (Fractions)"""
    pb, X = psibar(J0)
    J = Iv(J0); s = Iv(sig); z = up(Iv(pb))
    sq = lambda x: up(iv.sqrt(Iv.c(x)))
    xV = up(z + 2 * J); x2 = up(z + 3 * J)
    if x2.hi > 2:
        x2 = Iv(2)
    y30 = sq(6 * J)
    y21 = up(s * sq(J * x2) + sq(xV * x2) + 2 * J)
    y12 = up(s * (2 * sq(J) + sq(xV * J) + s * J) + 5 * J + z)
    t2 = sig * sig / 4
    k30, k21 = k_bound(3, 0, t2), k_bound(2, 1, t2)
    U3 = up(y30 / 3 + (y21 + y12) / 2)
    K3 = up(k30 * y30 / 3 + k21 * (y21 + y12) / 2)
    r3 = up(U3 / 8 + K3 / 16)
    Xi = up(sq(x2) / 3 + sq(xV) / 4)
    if verbose:
        print('    J0 = %.5e, sigma <= %.3g:  psibar = %.6f (X = %.5f; psibar/sqrt(J0) = %.4f)  x_V = %.6f  x_2 = %.6f  Xi = %.5f' % (float(J0), float(sig), f(z), float(X), f(z) / float(J0) ** 0.5, f(xV), f(x2), f(Xi)))
        print('       y_30 = %.5f  y_21 = %.5f  y_12 = %.5f  k_30 = %.4f  k_21 = %.4f  U_3 = %.5f  K_3 = %.5f  r_3 = %.5f' % (f(y30), f(y21), f(y12), f(k30), f(k21), f(U3), f(K3), f(r3)))
    return dict(psibar=z, xV=xV, x2=x2, Xi=Xi, r3=r3, U3=U3, K3=K3)


_R4 = {}


def R4(sig):
    if sig not in _R4:
        C3, Zb, u, detail, tail = constants(sig, False, verbose=True)
        tot = Iv(0)
        for n, U, K, term in detail:
            if n >= 4:
                tot = tot + term
        _R4[sig] = (up(tot + tail), up(C3))
    return _R4[sig]


def bracket(J0, sig, verbose=False):
    r = rel(J0, sig, verbose)
    al = lo(Iv(1) / (2 * (iv.PI * iv.PI + Iv(sig) * Iv(sig))))
    x = up(r['Xi'] / iv.sqrt(al))
    rho = up((Iv(Fr(5, 12)) * Iv(J0) + r['r3'] + R4(sig)[0]) / al)
    a = up(x / iv.sqrt(Iv(2)) + rho)
    b = up((a + iv.sqrt(a * a + 2 * x * x)) / 2)
    if verbose:
        print('       alpha >= %.6f  R_4 <= %.3e  x = %.5f  rho = %.5f   =>   b <= %.5f,  1 - b >= %.5f' % (fl(al), f(R4(sig)[0]), f(x), f(rho), f(b), 1 - f(b)))
    return b, x, rho


def J0_of(sig, gam):
    """upper bound of gam sigma sqrt(ln(1/sigma) + C_a)/c_a as a Fraction (rounded up)"""
    v = Iv(gam) * Iv(sig) * iv.sqrt(iv.ln(Iv(1) / Iv(sig)) + Iv(CCA)) / Iv(CA)
    return Fr(float(v.hi)).limit_denominator(10 ** 12) + Fr(1, 10 ** 12)


print('Stage FM constants (interval arithmetic)')
print('(0) constants of earlier stages')
Z1 = up(Iv(zbar(1)[0]))
SQ2 = iv.sqrt(Iv(2))
cO = up(SQ2 / 3 + iv.sqrt(Z1) / 4)
CD = up(Iv(Fr(1, 6)) + constants(Fr(1, 100), False))
print('    Z_1 <= %.6f,  c_O <= %.5f,  C_D(sigma <= 1/100) <= %.5f' % (f(Z1), f(cO), f(CD)))
claim('c_O <= 0.9737 and C_D <= 1.4783 (theorem O of FK, with the erratum of FK for C_D)', cO <= Iv('0.9737') and CD <= Iv('1.4783'))


def fO(gam):
    g = Iv(gam)
    return lo(Iv(1) - 2 * cO / iv.sqrt(g) - (Iv(Fr(1, 4)) + CD) / g)


claim('f_O(25) >= 0.5414', fO(25) >= Iv('0.5414'))

print('(1) theorem Z\':  psi(J) <= psibar(J0) for J <= J0')
for J0 in (Fr(1, 10 ** 8), Fr(1, 10 ** 6), Fr(1, 10 ** 4), Fr(1, 10 ** 2), Fr(1, 10), Fr(1)):
    pb, X = psibar(J0)
    print('    J0 = %-8g psibar = %.6f at X = %.5f   psibar/sqrt(J0) = %.4f' % (float(J0), float(pb), float(X), float(pb) / float(J0) ** 0.5))
pb4 = psibar(Fr(1, 10 ** 4))[0]; pb1 = psibar(Fr(1))[0]
claim('psibar(1e-4) <= 1.9 sqrt(1e-4)  (the leading behaviour is (4 sqrt2/3) sqrt J = 1.8857 sqrt J)', pb4 <= Fr(19, 1000))
claim('psibar(1) <= 3.0362  (pure states: theorem Z of FI, Z_1 <= 4.0362)', pb1 <= Fr(30362, 10000))
# closed form: T <= X^3/18, S_0 <= X, S_1 >= X^2/4 - X^3/9 (alternating series with decreasing terms, X <= 1); X = sqrt(18 J) gives
#   psi(J) <= c sqrt(J)/(1 - c sqrt(J)),  c = 4 sqrt2/3,  for J <= 1/18.   Checked against the certified values:
cc = Iv(4) * iv.sqrt(Iv(2)) / 3
okc = True
for J0 in (Fr(1, 10 ** 8), Fr(1, 10 ** 6), Fr(1, 10 ** 4), Fr(135249, 10 ** 9), Fr(1, 10 ** 3), Fr(1, 100), Fr(1, 20)):
    cj = cc * iv.sqrt(Iv(J0))
    closed = cj / (Iv(1) - cj)
    okc &= Iv(psibar(J0)[0]) <= closed
    for X in (Fr(1, 100), Fr(1, 3), Fr(1)):               # the three series bounds, with exact rational partial sums
        okc &= S_low(0, X) <= X and S_low(1, X) >= X * X / 4 - X ** 3 / 9 and (X - S_low(0, X) - S_low(1, X)) > 0
claim('closed form psi(J) <= c sqrt(J)/(1 - c sqrt(J)), c = 4 sqrt2/3 = %.4f (J <= 1/18): consistent with the certified psibar at 7 values of J' % f(cc), okc)

print('(2)-(5) the inside bracket b(J0, sigma0)')
S0 = Fr(23, 10 ** 9)            # 2.3e-8
res = {}
for label, sig, gam in (('theorem K(d): FK\'s corner, sigma <= 2.3e-8, Gamma < 25 sigma^2', S0, 25), ('balanced split, sigma <= 2.3e-8, Gamma < 21 sigma^2', S0, 21),
                        ('sigma <= 1e-8, Gamma < 25 sigma^2', Fr(1, 10 ** 8), 25)):
    J0 = J0_of(sig, gam)
    print('  %s:   J < J0 = %.5e' % (label, float(J0)))
    b, x, rho = bracket(J0, sig, verbose=True)
    fo = fO(gam)
    c = lo(Iv(CA) * (fo if fo.lo < (Iv(1) - b).lo else lo(Iv(1) - b)))
    print('       f_O(%d) >= %.5f   =>   c = min(f_O, 1 - b) c_a >= %.6f' % (gam, fl(fo), fl(c)))
    res[(sig, gam)] = (b, fo, c, J0)
claim('theorem K(d):  sigma <= 2.3e-8 and Gamma < 25 sigma^2  =>  J < 1.36e-4 and |sigma J g_Q - Gamma| <= 0.538 Gamma;  c = 0.462 x 0.0195 >= 0.0090',
      res[(S0, 25)][3] <= Fr(136, 10 ** 6) and res[(S0, 25)][0] <= Iv('0.538') and Iv('0.462') * Iv(CA) >= Iv('0.0090'))
claim('balanced split gam = 21:  b <= 0.5105, f_O(21) >= 0.4927  =>  all density operators with (H2), sigma <= 2.3e-8:  g_Q >= 0.0095/sqrt(l + 3.45)',
      res[(S0, 21)][0] <= Iv('0.5105') and res[(S0, 21)][1] >= Iv('0.4927') and res[(S0, 21)][2] >= Iv('0.0095'))
claim('sigma <= 1e-8:  1 - b >= f_O(25) >= 0.5414  =>  g_Q >= 0.0105/sqrt(l + 3.45) for all density operators with (H2)',
      (Iv(1) - res[(Fr(1, 10 ** 8), 25)][0]) >= res[(Fr(1, 10 ** 8), 25)][1] and res[(Fr(1, 10 ** 8), 25)][2] >= Iv('0.0105'))
# monotonicity of the corner bound in sigma: d/dsigma [sigma^2 (l + C)] = sigma (2 l + 2 C - 1) > 0
claim('sigma sqrt(ln(1/sigma) + C_a) is increasing on (0, 1):  2 l + 2 C_a - 1 > 0', 2 * CCA - 1 > 0)

print('(6) the inside theorem by itself:  J <= J0, sigma <= sigma_1, (H2)  =>  |sigma J g_Q - Gamma| <= b Gamma')
for sig in (Fr(23, 10 ** 9), Fr(1, 10 ** 4), Fr(1, 10 ** 3), Fr(1, 10 ** 2)):
    line = []
    for J0 in (Fr(1, 10 ** 6), Fr(1, 10 ** 5), Fr(1, 10 ** 4), Fr(3, 10 ** 4), Fr(1, 10 ** 3)):
        b, x, rho = bracket(J0, sig)
        line.append('J0=%g: b<=%.3f' % (float(J0), f(b)))
    print('    sigma <= %-8g  %s' % (float(sig), '   '.join(line)))
b_a = bracket(Fr(1, 10 ** 4), Fr(23, 10 ** 9))[0]; b_b = bracket(Fr(1, 10 ** 5), Fr(1, 10 ** 3))[0]
claim('b(1e-4, 2.3e-8) <= 0.492 and b(1e-5, 1e-3) <= 0.267', b_a <= Iv('0.492') and b_b <= Iv('0.267'))

print('(7) theorem R (all density operators, sigma <= 1/10):  |sigma J g_Q - Gamma| <= sigma Xi(J) sqrt(S_p) + sigma^2 [5J/12 + r_3(J, sigma) + R_4(sigma)]')
for sig in (Fr(1, 10), Fr(1, 100), Fr(23, 10 ** 9)):
    r4, c3 = R4(sig)
    print('    sigma <= %-8g  R_4 <= %.4e   (C_3 of FI = %.4f: the n = 3 part, now relative, was %.4f)' % (float(sig), f(r4), f(c3), f(c3) - f(r4)))
claim('R_4(1/10) <= 0.0883,  R_4(1/100) <= 0.0082,  R_4(2.3e-8) <= 2e-8', R4(Fr(1, 10))[0] <= Iv('0.0883') and R4(Fr(1, 100))[0] <= Iv('0.0082') and R4(Fr(23, 10 ** 9))[0] <= Iv('2e-8'))
for J0 in (Fr(1, 10 ** 4), Fr(1, 100), Fr(1, 10), Fr(1)):
    r = rel(J0, Fr(1, 10))
    print('    J <= %-7g (sigma <= 1/10):  Xi <= %.4f   r_3 <= %.4f' % (float(J0), f(r['Xi']), f(r['r3'])))
r1 = rel(Fr(1), Fr(1, 10))
claim('at J = 1 theorem R is weaker than theorem O only through sqrt(x_V) (Xi(1) <= 1.033 vs c_O = 0.9737): theorem O is kept for the outside', r1['Xi'] <= Iv('1.033'))
print('ALL CLAIMS HOLD' if OK else 'SOME CLAIM FAILED')
sys.exit(0 if OK else 1)
