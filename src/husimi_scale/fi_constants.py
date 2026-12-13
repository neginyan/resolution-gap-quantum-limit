"""Stage FI: every constant of the report, in interval arithmetic (iv.py of paper L's repository, unchanged) and exact rationals.

 (1) vortex strengths:  Z_j <= zbar_j = min_X (j!)^2 X / S_j(X),  S_j(X) = sum_n (-1)^n X^{j+n+1} / (n! (j+n+1)^2)
     (S_j(X) = 4 I_j(R), X = R^2; alternating series, a partial sum ending with a negative term past the peak is a lower bound).
     In particular 4 pi Z = Z_1 <= zbar_1.
 (2) u_{jl} >= sup |int omega G B_{jl}| by the recursion
        u_{jl} <= sigma u_{j,l-1} + sqrt(j! (l-1)!) + sqrt(Z_j Z_{l-1}) + j u_{j-1,l-1},   u_{j0} = sqrt(j!), u_{0l} = sqrt(l!), u_00 = 1.
 (3) C_3 = sum_{n>=3} sigma^{n-3} [ U_n / 2^n + K_n / 2^{n+1} ],  U_n = sum_{j+l=n} u_{jl}/(j! l!),  K_n = sum_{j+l=n} k_{jl} u_{jl}/(j! l!),
     k_{jl} >= int_0^1 |e^{-t^2 u^2} P_{jl}(u) - 2| du,  P_{jl}(u) = (1+u)^j (1-u)^l + (1-u)^j (1+u)^l,  t = sigma/2;
     tail n > NMAX from u_{jl} <= 4 * 2^n sqrt(n!), k_{jl} <= 2^{n+1}.
 (4) Theorem D (all states):  |sigma J g_Q - Gamma - c_A calA - c_B calB| <= C_D sigma^2,  C_D = 1/6 + C_3 (with Z_0 <= 1).
 (5) Theorem P (pure states): |sigma g_Q - Gamma| <= (sigma/3) sqrt(2 S_p) + C_4 sigma^2,  C_4 = 1/4 + 1/6 + C_3 (with Z_0 = 0), and
        g_Q >= c_1(sigma_1) = a xi - (2/3) sqrt(sigma_1) sqrt(xi + sigma_1) - C_4 sigma_1   for all sigma <= sigma_1,
        a = (1 - sigma_1^2)/2,  xi = (-sigma_1/2 + sqrt(sigma_1^2/4 + a)) / (2a).
usage: python3 fi_constants.py"""
from fractions import Fraction as Fr
from math import factorial
import iv
from iv import Iv

NMAX = 14
E_UP = Iv('2.7182818285')          # upper enclosure of e (only used as an upper bound)


def S_low(j, X):
    """Exact rational lower bound of S_j(X) (X a Fraction)."""
    n_stop = int(2 * X) + 21
    if n_stop % 2 == 0:
        n_stop += 1                                  # last term negative -> lower bound (terms decrease for n >= X)
    s = Fr(0)
    for n in range(n_stop + 1):
        s += Fr((-1) ** n) * X ** (j + n + 1) / (factorial(n) * (j + n + 1) ** 2)
    return s


def zbar(j):
    """Upper bound of Z_j: min over a grid of X of (j!)^2 X / S_j(X)."""
    best = None
    for k in range(2, 8 * (j + 8)):
        X = Fr(k, 8)
        s = S_low(j, X)
        if s <= 0:
            continue
        v = Fr(factorial(j) ** 2) * X / s
        if best is None or v < best[0]:
            best = (v, X)
    return best


def up(x):
    """Upper end of an interval / rational as an Iv point (for chains of upper bounds)."""
    x = Iv.c(x) if not isinstance(x, Iv) else x
    return Iv(x.hi)


def poly_mul(a, b):
    r = [Fr(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for k, y in enumerate(b):
            r[i + k] += x * y
    return r


def poly_pow(a, n):
    r = [Fr(1)]
    for _ in range(n):
        r = poly_mul(r, a)
    return r


def k_bound(j, l, t2):
    """Upper bound of int_0^1 |e^{-t^2 u^2} P_{jl}(u) - 2| du  (t2 = upper bound of t^2, a Fraction)."""
    P = [a + b for a, b in zip(poly_mul(poly_pow([Fr(1), Fr(1)], j), poly_pow([Fr(1), Fr(-1)], l)),
                               poly_mul(poly_pow([Fr(1), Fr(-1)], j), poly_pow([Fr(1), Fr(1)], l)))]
    D = list(P); D[0] -= 2
    integ = lambda c: sum(x / (i + 1) for i, x in enumerate(c))
    if all(x >= 0 for x in D) or all(x <= 0 for x in D):
        main = Iv(abs(integ(D)))
    else:
        main = iv.sqrt(Iv(integ(poly_mul(D, D))))            # Cauchy-Schwarz on [0, 1]
    # |e^{-t^2 u^2} P - 2| <= |P - 2| + t^2 u^2 P   (P >= 0 on [0, 1])
    corr = Iv(t2 * integ([Fr(0), Fr(0)] + P))
    return up(main + corr)


def constants(sig_max, pure, verbose=False):
    """C_3 for all sigma <= sig_max (a Fraction).  pure: Z_0 = 0; otherwise Z_0 <= 1."""
    sg = Iv(sig_max)
    Zb = [Iv(0) if pure else Iv(1)] + [up(Iv(zbar(j)[0])) for j in range(1, NMAX + 1)]
    sq = lambda x: up(iv.sqrt(Iv.c(x)))
    u = {}
    for j in range(NMAX + 1):
        u[(j, 0)] = sq(Fr(factorial(j)))
    for l in range(NMAX + 1):
        u[(0, l)] = sq(Fr(factorial(l)))
    for n in range(2, NMAX + 1):
        for l in range(1, n):
            j = n - l
            val = sg * u[(j, l - 1)] + sq(Fr(factorial(j) * factorial(l - 1))) + sq(Zb[j] * Zb[l - 1]) + Iv(j) * u[(j - 1, l - 1)]
            u[(j, l)] = up(val)
    t2 = sig_max * sig_max / 4
    C3 = Iv(0)
    detail = []
    for n in range(3, NMAX + 1):
        U = Iv(0); K = Iv(0)
        for j in range(n + 1):
            l = n - j
            w = u[(j, l)] / Iv(factorial(j) * factorial(l))
            U = U + w
            K = K + k_bound(j, l, t2) * w
        term = (sg ** (n - 3) if n > 3 else Iv(1)) * (U / Iv(2 ** n) + K / Iv(2 ** (n + 1)))
        C3 = C3 + term
        detail.append((n, up(U), up(K), up(term)))
    # tail n > NMAX: u_{jl} <= 4 2^n sqrt(n!), k_{jl} <= 2^{n+1}:  sigma^{n-3} [4 * 4^n/sqrt(n!) / 2^n + 4 * 4^n * 2^{n+1}/sqrt(n!)/2^{n+1}]
    #   <= 8 sigma^{-3} (4 sigma)^n / sqrt(n!);  ratio of consecutive terms <= 4 sigma / sqrt(n+1) <= 1/2 for sigma <= 0.25
    assert sig_max <= Fr(1, 5)
    n0 = NMAX + 1
    first = Iv(8) * (Iv(4) * sg) ** n0 / (sg ** 3) / iv.sqrt(Iv(Fr(factorial(n0)))).lo
    tail = up(first) * Iv(2)
    C3 = up(C3 + tail)
    if verbose:
        return C3, Zb, u, detail, tail
    return C3


def c1(sig1, C4):
    s = Iv(sig1)
    a = (Iv(1) - s * s) / Iv(2)
    xi = (iv.sqrt(s * s / Iv(4) + a) - s / Iv(2)) / (Iv(2) * a)
    b = Iv(Fr(2, 3)) * iv.sqrt(s)
    val = a * xi - b * iv.sqrt(xi + s) - C4 * s
    # G_1(xi) = a xi - b sqrt(xi + s) - C4 s is increasing on [xi*, infinity):  a >= b / (2 sqrt(xi + s))
    inc = (a - b / (Iv(2) * iv.sqrt(xi + s))).lo > 0
    return val, xi, inc


if __name__ == '__main__':
    ok = True
    print('(1) vortex strengths  Z_j <= zbar_j  (Z_1 = 4 pi Z):')
    for j in range(1, 7):
        v, X = zbar(j)
        print('    j=%d: zbar_j = %.4f  at R^2 = %s   (crude all-j bound 2e(j+1)! = %.1f)' % (j, float(v), X, 2 * 2.71829 * factorial(j + 1)))
    z1 = Iv(zbar(1)[0])
    Zmax = z1 / (Iv(4) * iv.PI) if hasattr(iv, 'PI') else z1 / (Iv(4) * Iv('3.14159265358979'))
    print('    => 4 pi Z <= %.4f,  Z <= %.5f   [conjectured 1/(2 pi) = 0.15915 is FALSE: the hexagonal vortex lattice has Z -> 0.30003]' % (float(z1.hi), float(Zmax.hi)))
    ok &= float(z1.hi) <= 4.037 and float(Zmax.hi) <= 0.3212
    for label, pure in (('pure states (Z_0 = 0)', True), ('all states (Z_0 <= 1)', False)):
        for sm in (Fr(1, 10), Fr(1, 20), Fr(1, 100)):
            C3, Zb, u, detail, tail = constants(sm, pure, verbose=True)
            if sm == Fr(1, 10):
                print('(2,3) %s, sigma <= %s:' % (label, sm))
                print('    u_11 <= %.4f  u_21 <= %.4f  u_12 <= %.4f  u_22 <= %.4f  u_13 <= %.4f  u_31 <= %.4f' % tuple(float(u[k].hi) for k in ((1, 1), (2, 1), (1, 2), (2, 2), (1, 3), (3, 1))))
                for n, U, K, term in detail[:4]:
                    print('    n=%d: U_n <= %.4f  K_n <= %.4f  contribution to C_3 <= %.5f' % (n, float(U.hi), float(K.hi), float(term.hi)))
                print('    tail (n > %d) <= %.2e' % (NMAX, float(tail.hi)))
            print('    %s, sigma <= %-6s: C_3 <= %.4f' % (label, sm, float(C3.hi)))
    print('(4) Theorem D (all states):  |sigma J g_Q - Gamma - c_A calA - c_B calB| <= C_D sigma^2')
    for sm in (Fr(1, 10), Fr(1, 100)):
        CD = up(Iv(Fr(1, 6)) + constants(sm, False))
        print('    sigma <= %-6s: C_D = 1/6 + C_3 <= %.4f' % (sm, float(CD.hi)))
    print('(5) Theorem P (pure states):  |sigma g_Q - Gamma| <= (sigma/3) sqrt(2 S_p) + C_4 sigma^2,   g_Q >= c_1(sigma_1) for all sigma <= sigma_1')
    table = []
    for s1 in (Fr(2, 25), Fr(1, 20), Fr(1, 50), Fr(1, 100), Fr(1, 1000), Fr(1, 10 ** 4), Fr(1, 10 ** 6), Fr(1, 10 ** 8)):
        C4 = up(Iv(Fr(1, 4)) + Iv(Fr(1, 6)) + constants(max(s1, Fr(1, 10 ** 4)) if s1 < Fr(1, 10 ** 4) else s1, True))
        val, xi, inc = c1(s1, C4)
        table.append((s1, float(C4.hi), float(val.lo), inc))
        print('    sigma_1 = %-10s C_4 <= %.4f   c_1 >= %.4f   (xi* = %.4f; monotone branch: %s)' % (float(s1), float(C4.hi), float(val.lo), float(xi.lo), inc))
        ok &= inc
    ok &= table[0][2] > 0 and table[1][2] > 0.14 and table[3][2] > 0.28 and table[4][2] > 0.33
    print('    limit sigma_1 -> 0:  c_1 -> 1/(2 sqrt 2) = 0.35355')
    print('(6) absolute forms of (D2) and of the kick, sigma <= 1/10:')
    for label, pure in (('pure states', True), ('all states', False)):
        C3, Zb, u, detail, tail = constants(Fr(1, 10), pure, verbose=True)
        sgm = Iv(Fr(1, 10))
        sumU = Iv(0); sumK = Iv(0)
        for n, U, K, term in detail:
            sumU = sumU + (sgm ** (n - 3) if n > 3 else Iv(1)) * U / Iv(2 ** n)
            sumK = sumK + (sgm ** (n - 3) if n > 3 else Iv(1)) * K / Iv(2 ** (n + 1))
        E2max = sgm / Iv(4) * (iv.sqrt(Iv(2)) + u[(1, 1)])                    # |E_2| <= (sigma/4)(|calA| + |calB|), |calA| <= sqrt 2, |calB| <= u_11
        CR = up(Iv(Fr(1, 4)) * (Iv(Fr(1, 2)) + E2max) + sumU + tail)
        CN = up(Iv(Fr(1, 24)) + sumK + tail)
        print('    %-11s: |R\'_W| <= %.4f sigma^2 ;   |N_Moyal - (K20 calA + K11 calB)/sigma^2| <= %.4f sigma^2' % (label, float(CR.hi), float(CN.hi)))
    print('(7) Corollary (nearly pure states, 1 - J <= delta_0 sigma):  g_Q >= c for all sigma <= sigma_1')
    for d0, s1 in ((Fr(1, 20), Fr(1, 100)), (Fr(1, 10), Fr(1, 100)), (Fr(1, 10), Fr(1, 1000)), (Fr(1, 5), Fr(1, 1000))):
        CD = up(Iv(Fr(1, 6)) + constants(s1, False))
        s = Iv(s1); a = (Iv(1) - s * s) / Iv(2); d = Iv(d0)
        e = d - s / Iv(2)
        xi = (e + iv.sqrt(e * e + a)) / (Iv(2) * a)
        b = Iv(Fr(2, 3)) * iv.sqrt(s)
        val = a * xi - d - b * iv.sqrt(xi + s) - Iv(Fr(1, 4)) * iv.sqrt(Iv(zbar(1)[0]) * d * s) - (Iv(Fr(1, 4)) + CD) * s
        inc = (a - b / (Iv(2) * iv.sqrt(xi + s))).lo > 0
        print('    delta_0 = %-5s sigma_1 = %-6s:  c >= %.4f  (monotone branch: %s)' % (float(d0), float(s1), float(val.lo), inc))
        ok &= inc and val.lo > 0
    print('ALL CLAIMS HOLD' if ok else 'SOME CLAIM FAILED')
