"""Stage FN: every constant of FM's corner theorem, recomputed independently in interval arithmetic and exact rationals.
Does not import fm_constants.py or fi_constants.py; only iv.py (paper L's interval class, unchanged copy) is used for sqrt, ln, pi.

 (1) S_j(X) lower bounds by exact rational partial sums (own stopping rule: stop at a negative term after the terms decrease);
     psibar(J0) = min over rational X of [X - S_0^low (1 - J0)]/S_1^low - 1 >= psi(J) for J <= J0;  closed form c sqrt J/(1 - c sqrt J)
 (2) zbar_j = min_X (j!)^2 X / S_j^low(X) >= Z_j  (theorem Z);  u_jl by FI's recursion (own code), j + l <= 14;  the tail n > 14 by the
     induction u_jl <= 4 2^n sqrt(n!) (FN re-proof: v_n <= sigma v_{n-1}/(2 sqrt n) + (1 + 2e sqrt(n+1))/2^n + v_{n-2} sqrt(n/(n-1))/4)
 (3) k_jl >= int_0^1 |e^{-t^2 u^2} P_jl - 2| du:  |e^{-t^2 u^2} P - 2| <= |P - 2| + t^2 u^2 P;  int |P - 2| exact when P - 2 has one sign
     on [0, 1] (checked by Sturm-free means: all coefficients of P - 2 in the Bernstein basis of one sign), otherwise Cauchy-Schwarz
 (4) relative bounds y_jl, r_3, Xi;  R_4;  alpha;  x, rho, b;  J0 = gam sigma0 sqrt(ln(1/sigma0) + C_a)/c_a;  f_O(gam);  c = min(f_O, 1 - b) c_a
 (5) the table of FM's numbers against FN's
usage: python3 fn_constants.py"""
import sys
from fractions import Fraction as Fr
from math import factorial, comb
import iv
from iv import Iv

OK = True
CA, CCA = Fr(195, 10000), Fr(345, 100)
hi = lambda x: float(Iv.c(x).hi)
lo_ = lambda x: float(Iv.c(x).lo)
UP = lambda x: Iv(Iv.c(x).hi)
LO = lambda x: Iv(Iv.c(x).lo)


def claim(text, cond):
    global OK
    OK &= bool(cond)
    print('    [%s] %s' % ('ok' if cond else 'FAILED', text))


# ------------------------------------------------------------------------------------------------ (1)
def S_low(j, X):
    """exact rational lower bound: partial sum up to (and including) a negative term n_stop with n_stop + 1 > X (the terms decrease
    after it) and |term| < 1e-40 |sum| (so that the cancellation X - S_0 - S_1 is resolved)"""
    s = Fr(0); n = 0
    while True:
        term = Fr((-1) ** n) * X ** (j + n + 1) / (factorial(n) * (j + n + 1) ** 2)
        s += term
        if n % 2 == 1 and n + 1 > X + 1 and abs(term) < Fr(1, 10 ** 40) * abs(s):
            return s
        n += 1


def S_up(j, X):
    s = Fr(0); n = 0
    while True:
        term = Fr((-1) ** n) * X ** (j + n + 1) / (factorial(n) * (j + n + 1) ** 2)
        s += term
        if n % 2 == 0 and n + 1 > X + 1 and abs(term) < Fr(1, 10 ** 40) * abs(s):
            return s
        n += 1


def psibar(J0):
    best = None
    x0 = Fr(float(iv.sqrt(Iv(18 * J0)).hi)).limit_denominator(10 ** 7)
    cands = [x0 * Fr(k, 20) for k in range(12, 31)] if x0 < 3 else [Fr(k, 100) for k in range(300, 400, 4)]
    for X in cands:
        s0, s1 = S_low(0, X), S_low(1, X)
        if s1 <= 0:
            continue
        v = (X - s0 * (1 - J0)) / s1 - 1
        if best is None or v < best[0]:
            best = (v, X)
    return best


print('Stage FN constants (independent of FM and FI code; interval arithmetic)')
print('(1) theorem Z\'')
# sanity of the series bounds: S_low <= S_up and the flat-state identity sum_j S_j/j! = X (checked to 1e-40 with j <= 60 at X = 1)
X = Fr(1)
tot_lo = sum(S_low(j, X) / factorial(j) for j in range(0, 40)); tot_up = sum(S_up(j, X) / factorial(j) for j in range(0, 40))
claim('flat-state identity sum_j S_j(1)/j! = 1: enclosed in [%.20f, %.20f] (j < 40; the rest < 1e-40)' % (float(tot_lo), float(tot_up)), tot_lo <= 1 <= tot_up + Fr(1, 10 ** 40) and tot_up - tot_lo < Fr(1, 10 ** 30))
for Xv in (Fr(1, 100), Fr(1, 3), Fr(1)):
    claim('closed-form bounds at X = %s: S_0 <= X, S_1 >= X^2/4 - X^3/9, T = X - S_0 - S_1 <= X^3/18 (with rational enclosures of S_0, S_1)' % Xv,
          S_up(0, Xv) <= Xv and S_low(1, Xv) >= Xv ** 2 / 4 - Xv ** 3 / 9 and Xv - S_low(0, Xv) - S_low(1, Xv) <= Xv ** 3 / 18 + (S_up(0, Xv) - S_low(0, Xv)) + (S_up(1, Xv) - S_low(1, Xv)))
PB = {}
cc = Iv(4) * iv.sqrt(Iv(2)) / 3
for J0 in (Fr(1, 10 ** 8), Fr(1, 10 ** 6), Fr(1, 10 ** 4), Fr(135249, 10 ** 9), Fr(113609, 10 ** 9), Fr(59957, 10 ** 9), Fr(1, 10 ** 3), Fr(1, 100), Fr(1, 20), Fr(1, 10), Fr(1)):
    pb, X = psibar(J0)
    PB[J0] = pb
    s = '    J0 = %-12.6g psibar = %.7f (X = %.5f)  psibar/sqrt(J0) = %.4f' % (float(J0), float(pb), float(X), float(pb) / float(J0) ** 0.5)
    if J0 <= Fr(1, 18):
        cj = cc * iv.sqrt(Iv(J0)); closed = UP(cj / (1 - cj))
        s += '   closed form c sqrt J/(1 - c sqrt J) = %.7f' % hi(closed)
        OK &= Iv(pb) <= closed
    print(s)
claim('psibar(1) <= 3.0362 (= Z_1 bound of theorem Z minus 1)', PB[Fr(1)] <= Fr(30362, 10000))

# ------------------------------------------------------------------------------------------------ (2)
print('(2) zbar_j and u_jl (own recursion), the tail')
ZB = [Fr(1)]
for j in range(1, 15):
    best = None
    for k in range(2, 8 * (j + 8)):
        X = Fr(k, 8)
        s = S_low(j, X)
        if s > 0:
            v = Fr(factorial(j) ** 2) * X / s
            if best is None or v < best:
                best = v
    ZB.append(best)
print('    zbar_1 = %.6f  zbar_2 = %.4f  zbar_3 = %.3f   (all-j bound 2e(j+1)!: %s)' % (float(ZB[1]), float(ZB[2]), float(ZB[3]), all(ZB[j] <= Fr(54366, 10000) * factorial(j + 1) for j in range(1, 15))))
claim('zbar_j <= 2e (j+1)! for j <= 14 (used in the tail induction)', all(ZB[j] <= Fr(54365, 10000) * factorial(j + 1) for j in range(1, 15)))


def sq(x):
    return UP(iv.sqrt(Iv.c(x)))


def u_table(sig):
    sg = Iv(sig)
    u = {}
    for j in range(15):
        u[(j, 0)] = sq(Fr(factorial(j))); u[(0, j)] = sq(Fr(factorial(j)))
    for n in range(2, 15):
        for l in range(1, n):
            j = n - l
            u[(j, l)] = UP(sg * u[(j, l - 1)] + sq(Fr(factorial(j) * factorial(l - 1))) + sq(Iv(ZB[j]) * Iv(ZB[l - 1])) + j * u[(j - 1, l - 1)])
    return u


# tail induction, sigma <= 1/5:  v_n := max_{j+l=n} u_jl/(2^n sqrt n!) <= 4
u5 = u_table(Fr(1, 5))
v = {n: max(hi(u5[(j, n - j)]) / (2 ** n * factorial(n) ** 0.5) for j in range(n + 1)) for n in range(15)}
ind = True
for n in range(15, 200):
    vn = 0.2 * 4 / (2 * n ** 0.5) + (1 + 2 * 2.718281829 * (n + 1) ** 0.5) / 2 ** n + 4 * (n / (n - 1)) ** 0.5 / 4
    ind &= vn <= 4
claim('tail induction: v_n <= 4 for n <= 14 (max %.3f) and the step keeps v_n <= 4 (step value <= %.3f for n >= 15)' % (max(v.values()), 0.2 * 4 / (2 * 15 ** 0.5) + 1e-3 + 1.035), max(v.values()) <= 4 and ind)


# ------------------------------------------------------------------------------------------------ (3)
def poly_mul(a, b):
    r = [Fr(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for k, y in enumerate(b):
            r[i + k] += x * y
    return r


def ppow(a, n):
    r = [Fr(1)]
    for _ in range(n):
        r = poly_mul(r, a)
    return r


def bernstein(c):
    """Bernstein coefficients on [0, 1] of the polynomial sum c_i u^i (degree d): b_k = sum_{i<=k} C(k,i)/C(d,i) c_i"""
    d = len(c) - 1
    return [sum(Fr(comb(k, i), comb(d, i)) * c[i] for i in range(k + 1)) for k in range(d + 1)]


def k_up(j, l, t2):
    P = [a + b for a, b in zip(poly_mul(ppow([Fr(1), Fr(1)], j), ppow([Fr(1), Fr(-1)], l)), poly_mul(ppow([Fr(1), Fr(-1)], j), ppow([Fr(1), Fr(1)], l)))]
    D = list(P); D[0] -= 2
    integ = lambda c: sum(x / (i + 1) for i, x in enumerate(c))
    bc = bernstein(D) if len(D) > 1 else D
    if all(x >= 0 for x in bc) or all(x <= 0 for x in bc):
        main = Iv(abs(integ(D)))
    else:
        main = iv.sqrt(Iv(integ(poly_mul(D, D))))
    corr = Iv(t2 * integ([Fr(0), Fr(0)] + P))
    return UP(main + corr)


print('(3) k_jl:  k_30 <= %.6f  k_21 <= %.6f  (sigma <= 2.3e-8);  k_30 <= %.6f  k_21 <= %.6f  (sigma <= 1/10)' % (
    hi(k_up(3, 0, Fr(23, 10 ** 9) ** 2 / 4)), hi(k_up(2, 1, Fr(23, 10 ** 9) ** 2 / 4)), hi(k_up(3, 0, Fr(1, 400))), hi(k_up(2, 1, Fr(1, 400)))))


def R4(sig):
    u = u_table(sig)
    sg = Iv(sig); t2 = sig * sig / 4
    tot = Iv(0)
    for n in range(4, 15):
        U = Iv(0); K = Iv(0)
        for j in range(n + 1):
            w = u[(j, n - j)] / Iv(factorial(j) * factorial(n - j))
            U = U + w; K = K + k_up(j, n - j, t2) * w
        tot = tot + sg ** (n - 3) * (U / 2 ** n + K / 2 ** (n + 1))
    n0 = 15
    first = Iv(8) * (Iv(4) * sg) ** n0 / sg ** 3 / LO(iv.sqrt(Iv(Fr(factorial(n0)))))
    return UP(tot + 2 * first)


# ------------------------------------------------------------------------------------------------ (4)
def rel(J0, sig):
    pb = Iv(psibar(J0)[0]); J = Iv(J0); s = Iv(sig)
    xV = UP(pb + 2 * J); x2 = UP(pb + 3 * J)
    if x2.hi > 2:
        x2 = Iv(2)
    y30 = sq(6 * J)
    y21 = UP(s * sq(J * x2) + sq(xV * x2) + 2 * J)
    y12 = UP(s * (2 * sq(J) + sq(xV * J) + s * J) + 5 * J + pb)
    t2 = sig * sig / 4
    U3 = UP(y30 / 3 + (y21 + y12) / 2); K3 = UP(k_up(3, 0, t2) * y30 / 3 + k_up(2, 1, t2) * (y21 + y12) / 2)
    return dict(psibar=pb, xV=xV, x2=x2, y30=y30, y21=y21, y12=y12, r3=UP(U3 / 8 + K3 / 16), Xi=UP(sq(x2) / 3 + sq(xV) / 4))


_R4 = {}


def bracket(J0, sig):
    if sig not in _R4:
        _R4[sig] = R4(sig)
    r = rel(J0, sig)
    al = LO(Iv(1) / (2 * (iv.PI * iv.PI + Iv(sig) * Iv(sig))))
    x = UP(r['Xi'] / iv.sqrt(al))
    rho = UP((Iv(Fr(5, 12)) * Iv(J0) + r['r3'] + _R4[sig]) / al)
    a = UP(x / iv.sqrt(Iv(2)) + rho)
    b = UP((a + iv.sqrt(a * a + 2 * x * x)) / 2)
    return b, x, rho, al, r


def J0_of(sig, gam):
    v = Iv(gam) * Iv(sig) * iv.sqrt(iv.ln(Iv(1) / Iv(sig)) + Iv(CCA)) / Iv(CA)
    return Fr(str(v.hi)) + Fr(1, 10 ** 15)


# theorem O constants: c_O = sqrt2/3 + sqrt(zbar_1)/4;  C_D = 1/6 + C_3 (sigma <= 1/100), C_3 = n = 3 absolute term + R_4
def C3_abs(sig):
    u = u_table(sig); t2 = sig * sig / 4
    U = Iv(0); K = Iv(0)
    for j in range(4):
        w = u[(j, 3 - j)] / Iv(factorial(j) * factorial(3 - j))
        U = U + w; K = K + k_up(j, 3 - j, t2) * w
    return UP(U / 8 + K / 16 + R4(sig))


cO = UP(iv.sqrt(Iv(2)) / 3 + iv.sqrt(Iv(ZB[1])) / 4)
CD = UP(Iv(Fr(1, 6)) + C3_abs(Fr(1, 100)))
print('(4) theorem O constants (recomputed): c_O <= %.6f,  C_D(sigma <= 1/100) <= %.6f' % (hi(cO), hi(CD)))
claim('c_O <= 0.9737 and C_D <= 1.4783 (FK, with FK\'s erratum)', cO <= Iv('0.9737') and CD <= Iv('1.4783'))


def fO(gam):
    return LO(1 - 2 * cO / iv.sqrt(Iv(gam)) - (Iv(Fr(1, 4)) + CD) / Iv(gam))


print('    sigma <= 1/10: R_4 <= %.5f;  sigma <= 1/100: R_4 <= %.6f;  sigma <= 2.3e-8: R_4 <= %.3e' % (hi(R4(Fr(1, 10))), hi(R4(Fr(1, 100))), hi(R4(Fr(23, 10 ** 9)))))
claim('R_4(1/10) <= 0.0883, R_4(1/100) <= 0.0082, R_4(2.3e-8) <= 1.9e-8 (FM\'s report)', R4(Fr(1, 10)) <= Iv('0.0883') and R4(Fr(1, 100)) <= Iv('0.0082') and R4(Fr(23, 10 ** 9)) <= Iv('1.9e-8'))

print('(5) the corner theorem: FM\'s numbers against FN\'s')
S0 = Fr(23, 10 ** 9)
FM = {(S0, 25): dict(J0=1.3525e-4, psibar=0.02208, Xi=0.08734, r3=0.00616, x=0.3881, rho=0.1227, b=0.53725, fO=0.54141, c=0.009024),
      (S0, 21): dict(J0=1.1361e-4, psibar=0.020219, Xi=0.08354, r3=0.00564, x=0.37117, rho=0.11217, b=0.50976, fO=0.49276, c=0.009560),
      (Fr(1, 10 ** 8), 25): dict(J0=5.996e-5, psibar=0.014664, Xi=0.07101, r3=0.00407, x=0.31549, rho=0.08087, b=0.42191, fO=0.54141, c=0.010557)}
res = {}
for (sig, gam), fm in FM.items():
    J0 = J0_of(sig, gam)
    b, x, rho, al, r = bracket(J0, sig)
    fo = fO(gam)
    c = LO(Iv(CA) * (fo if fo.lo < (1 - b).lo else LO(1 - b)))
    res[(sig, gam)] = (J0, b, fo, c)
    print('    sigma <= %-8g gamma = %d:  J0 = %.5e (FM %.4e)  psibar = %.6f (FM %.6f)  Xi = %.5f (FM %.5f)  r_3 = %.5f (FM %.5f)  x = %.5f (FM %.5f)  rho = %.5f (FM %.5f)' % (
        float(sig), gam, float(J0), fm['J0'], hi(r['psibar']), fm['psibar'], hi(r['Xi']), fm['Xi'], hi(r['r3']), fm['r3'], hi(x), fm['x'], hi(rho), fm['rho']))
    print('        b <= %.5f (FM %.5f)   f_O >= %.5f (FM %.5f)   c = min(f_O, 1 - b) c_a >= %.6f (FM %.6f)   alpha >= %.6f' % (hi(b), fm['b'], lo_(fo), fm['fO'], lo_(c), fm['c'], lo_(al)))
    OK &= abs(hi(b) - fm['b']) < 2e-5 and abs(lo_(c) - fm['c']) < 2e-6
claim('theorem K(d): b(25, 2.3e-8) <= 0.538, c >= 0.0090', res[(S0, 25)][1] <= Iv('0.538') and res[(S0, 25)][3] >= Iv('0.0090'))
claim('theorem K*(1): gamma = 21, sigma <= 2.3e-8: min(f_O, 1 - b) c_a >= 0.0095', res[(S0, 21)][3] >= Iv('0.0095'))
claim('theorem K*(2): gamma = 25, sigma <= 1e-8: 1 - b >= f_O(25) and c >= 0.0105', (1 - res[(Fr(1, 10 ** 8), 25)][1]) >= res[(Fr(1, 10 ** 8), 25)][2] and res[(Fr(1, 10 ** 8), 25)][3] >= Iv('0.0105'))
claim('sigma sqrt(ln(1/sigma) + C_a) increasing on (0, 1/e) (derivative of sigma^2 (l + C): sigma (2 l + 2 C - 1) > 0)', 2 * CCA - 1 > 0)
claim('the corner thresholds: J0(2.3e-8, 25) < 1.36e-4, J0(2.3e-8, 21) < 1.137e-4, J0(1e-8, 25) < 6.0e-5',
      res[(S0, 25)][0] < Fr(136, 10 ** 6) and res[(S0, 21)][0] < Fr(1137, 10 ** 7) and res[(Fr(1, 10 ** 8), 25)][0] < Fr(6, 10 ** 5))
print('(6) theorem I table (b for J <= J0, sigma <= sigma_1), FM section 3.7')
# FM's printed table, and FM's own values with more digits (obtained by running fm_constants.py as a black box, for this review)
TAB = {Fr(23, 10 ** 9): ((0.136, 0.254, 0.491, 0.687, 1.020), (0.13642, 0.25392, 0.49067, 0.68707, 1.02013)),
       Fr(1, 10 ** 3): ((0.149, 0.266, 0.503, 0.700, 1.033), (0.14853, 0.26617, 0.50329, 0.69998, 1.03346)),
       Fr(1, 10 ** 2): ((0.273, 0.387, 0.623, 0.821, 1.157), (0.27335, 0.38694, 0.62325, 0.82102, 1.15699))}
okt = True; nround = 0
for sig, (printed, exact) in TAB.items():
    line = []
    for J0, pv, ev in zip((Fr(1, 10 ** 6), Fr(1, 10 ** 5), Fr(1, 10 ** 4), Fr(3, 10 ** 4), Fr(1, 10 ** 3)), printed, exact):
        b = bracket(J0, sig)[0]
        line.append('%.5f (FM %.5f, printed %.3f%s)' % (hi(b), ev, pv, ' <' if pv < ev else ''))
        okt &= hi(b) <= ev + 2e-5
        nround += pv < ev
    print('    sigma <= %-8g %s' % (float(sig), '  '.join(line)))
claim('FN\'s b <= FM\'s b in every entry (FN uses a sharper sign test for k_jl, so it is smaller at sigma = 1e-2)', okt)
print('    NOTE: %d of FM\'s 15 printed entries are rounded to nearest and lie below FM\'s own certified bound by less than 5e-4 ("<");' % nround)
print('          as a table of upper bounds they should be rounded up (e.g. 0.136 -> 0.137, 1.033 -> 1.034).  Theorems K(d) and K* do not use this table.')
print('(7) theorem R remarks of FM section 3.6 (sigma <= 1/10)')
xs = {J0: rel(J0, Fr(1, 10)) for J0 in (Fr(1, 10 ** 4), Fr(1, 100), Fr(1))}
for J0, r in xs.items():
    print('    J <= %-7g Xi <= %.5f  r_3 <= %.5f' % (float(J0), hi(r['Xi']), hi(r['r3'])))
claim('Xi(1e-4) <= 0.081, Xi(1e-2) <= 0.277, Xi(1) <= 1.033 (FM section 3.6)', xs[Fr(1, 10 ** 4)]['Xi'] <= Iv('0.081') and xs[Fr(1, 100)]['Xi'] <= Iv('0.277') and xs[Fr(1)]['Xi'] <= Iv('1.033'))
print('ALL FN CONSTANT CLAIMS HOLD' if OK else 'SOME CLAIM FAILED')
sys.exit(0 if OK else 1)
