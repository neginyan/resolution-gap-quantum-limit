"""Stage FK: every constant of the report in interval arithmetic (iv.py of paper L's repository, unchanged;
the functions zbar / constants / k_bound / up are imported from the unchanged copy of FI's fi_constants.py).

 (1) theorem O (all density operators):  sigma J g_Q >= Gamma - c_O sigma sqrt(S_p) - sigma^2 J/4 - C_D sigma^2,
       c_O = sqrt2/3 + sqrt(Z_1)/4;   Gamma >= gam sigma^2  =>  sigma J g_Q >= f_O(gam) Gamma,  f_O = 1 - 2 c_O/sqrt(gam) - (1/4 + C_D)/gam
 (2) thermal pre-blur lam = eta B, eta = 2e-4:  B^ >= (7/8) B   (when J <= (1 + 1/400) B)
 (3) main term for all density operators (m = 1/2):  Gamma/(sigma J) >= min{ c_a/sqrt(l + C_a), 1/(sigma P(l)) },  and sigma_0
 (4) assembly:  c_K = f_O c_a
 (5) theorem W+ (W >= 0):  C_N, outside factor, inside bracket
 (6) corollary (W3):  A <= eps_0 B^2  =>  Bt_m >= B/2  (0 < m <= 1)
usage: python3 fk_constants.py"""
from fractions import Fraction as Fr
from math import factorial, comb
import iv
from iv import Iv
from fi_constants import zbar, constants, k_bound, up

ok = True
lo = lambda x: Iv(Iv.c(x).lo)
f = lambda x: float(Iv.c(x).hi)
fl = lambda x: float(Iv.c(x).lo)
SQ2 = iv.sqrt(Iv(2)); SQ3 = iv.sqrt(Iv(3)); SQ5 = iv.sqrt(Iv(5))


def claim(text, cond):
    global ok
    ok &= bool(cond)
    print('    %s %s' % ('[ok]  ' if cond else '[FAIL]', text))


# ---------------------------------------------------------------------------------------------------------------- (1)
print('(1) theorem O (all density operators)')
Z1 = up(Iv(zbar(1)[0]))
cO = up(SQ2 / Iv(3) + iv.sqrt(Z1) / Iv(4))
print('    Z_1 <= %.4f;  c_O = sqrt2/3 + sqrt(Z_1)/4 <= %.5f;  score moment constant 3 + sqrt2 <= %.5f' % (f(Z1), f(cO), f(Iv(3) + SQ2)))
claim('c_O <= 0.9737', cO <= Iv('0.9737'))
CD = {}
for sm in (Fr(1, 10), Fr(1, 100)):
    CD[sm] = up(Iv(Fr(1, 6)) + constants(sm, False))
    print('    sigma <= %-5s: C_D <= %.4f' % (sm, f(CD[sm])))
claim('C_D(sigma <= 1/10) <= 1.6003 and C_D(sigma <= 1/100) <= 1.4783   (FI printed 1.4782 for the latter: the bound is 1.478217, a rounding slip of FI in the 5th digit)', CD[Fr(1, 10)] <= Iv('1.6003') and CD[Fr(1, 100)] <= Iv('1.4783'))


def fO(gam, sm):
    return Iv(1) - Iv(2) * cO / iv.sqrt(Iv(gam)) - (Iv(Fr(1, 4)) + CD[sm]) / Iv(gam)


for gam in (10, 25, 100, 400):
    print('    Gamma >= %3d sigma^2:  sigma J g_Q >= %.4f Gamma (sigma <= 1/10),  %.4f Gamma (sigma <= 1/100)' % (gam, fl(fO(gam, Fr(1, 10))), fl(fO(gam, Fr(1, 100)))))
fO25 = lo(fO(25, Fr(1, 100)))
claim('f_O(25) >= 0.5365 (sigma <= 1/10) and >= 0.5414 (sigma <= 1/100)', fO(25, Fr(1, 10)) >= Iv('0.5365') and fO25 >= Iv('0.5414'))

# ---------------------------------------------------------------------------------------------------------------- (2)
print('(2) thermal pre-blur with lam = eta B, eta = 2e-4, in the case J <= (1 + 1/400) B')
eta = Iv(Fr(2, 10 ** 4)); r400 = Iv(Fr(401, 400)); c3 = Iv(3) + SQ2
d1 = c3 * iv.sqrt(eta * r400) + Z1 * eta + (c3 * c3 * r400) ** Fr(1, 3) * eta ** Fr(2, 3) / (Iv(1) - eta) ** Fr(1, 3)
eps = Iv(Fr(1, 50))
keep = (Iv(1) - eta) ** 3 * (Iv(1) - eps) * (Iv(1) - d1) - (Iv(1) / eps - Iv(1)) * Iv(2) * eta
print('    Delta_1/B <= %.5f;  with eps = 1/50:  B^/B >= %.5f' % (f(d1), fl(keep)))
claim('B^ >= (7/8) B', keep >= Iv(Fr(7, 8)))
m1max = up(Iv(2) * eta / (Iv(1) - eta))
print('    m_1 = 2 lam/(1 - lam) in [2 eta B, %.6e]' % f(m1max))

# ---------------------------------------------------------------------------------------------------------------- (3)
print('(3) main term for all density operators (finite energy, (H2)), sigma <= 1/100, w-blur m = 1/2, tau = 1/10')
m = Iv(Fr(1, 2)); tau = Iv(Fr(1, 10)); sg2 = Iv(Fr(1, 10 ** 4))
alpha_lo = lo(Iv(1) / (Iv(2) * (iv.PI * iv.PI + sg2)))                       # alpha = 1/(2(pi^2 + sigma^2)) >= this
kap0 = lo(Iv(2) * m / (Iv(2) + m))                                           # kappa_p >= 2m/(2+m)
a_, b_ = Iv(1) + m1max, Iv(1) + m1max + m
kapmax = up(Iv(2) * (a_ * b_ - Iv(1)) / (a_ + b_))
CW = up((Iv(1) + SQ3) / Iv(Fr(9, 10)))                                       # (W3') constant (1 + sqrt3)/(1 - tau)
eps_phi = up(sg2 * (Iv(2) * m1max + m) / Iv(4))
lam_dd = lo(Iv(Fr(1, 2)) * (iv.sqrt(Iv(Fr(3, 4))) - Iv(Fr(1, 20))) ** 2 - Iv(Fr(2, 400)) - eps_phi * r400)
KS = up(Iv(Fr(4, 3)) + (Iv(2) * m1max + m) / (Iv(2) * alpha_lo))
Ca = up((iv.ln(Iv(1) / alpha_lo) + iv.ln(Iv(2) / (tau * kap0))) / Iv(2))
ca = lo(lam_dd / r400 * iv.sqrt(Iv(Fr(9, 10)) * kap0 / (Iv(16) * KS)))
print('    kappa_p in [%.5f, %.5f];  (W3\') constant (1+sqrt3)/0.9 <= %.4f;  lambda++ >= %.5f;  K_S <= %.4f;  alpha >= %.6f' % (fl(kap0), f(kapmax), f(CW), fl(lam_dd), f(KS), fl(alpha_lo)))
print('    sub-case 3a:  Gamma/(sigma J) >= c_a/sqrt(l + C_a),   c_a >= %.5f,  C_a <= %.4f' % (fl(ca), f(Ca)))
claim('c_a >= 0.0195 and C_a <= 3.45', ca >= Iv('0.0195') and Ca <= Iv('3.45'))
l100 = lo(iv.ln(Iv(100)))
top = up(ca / iv.sqrt(l100 + Ca))                                            # the largest value of c_a/sqrt(l + C_a) on sigma <= 1/100
case1 = lo(Iv(100) / Iv(401))
c_s = up(sg2 * (Iv(2) * m1max + m) / Iv(2))
case2 = lo((Iv(1) / (iv.E * tau * kapmax) - c_s) / Iv(4) * Iv(100))
print('    case 1 (B < 400 Gamma): ratio > %.4f;  case 2 (S* + c_s J > 1/(e tau kappa)): ratio > %.2f;  both exceed c_a/sqrt(l + C_a) <= %.5f' % (fl(case1), fl(case2), f(top)))
claim('cases 1 and 2 are above the bound of sub-case 3a', case1 >= top and case2 >= top)
# sub-case 3b:  A > B/(64 C_W^2 (1 + m1 + m) L^2 ln^2(1 + m/m1)),  m1 >= 2 eta B,  B >= 400 alpha sigma^2,  A >= alpha sigma^2
pre = up(r400 * Iv(64) * CW * CW * (Iv(1) + m1max + m))
a1 = up(iv.ln(Iv(10) / (Iv(800) * eta * alpha_lo * alpha_lo)))               # ln(10/(m1 A)) <= 4 l + a1
a2 = up(iv.ln(Iv(10) / (Iv(320000) * eta * alpha_lo * alpha_lo)))            # ln(10/(m1 B)) <= 4 l + a2
a3 = up(iv.ln((m + Iv(800) * eta * alpha_lo * sg2) / (Iv(800) * eta * alpha_lo)))   # ln(1 + m/m1) <= 2 l + a3
print('    sub-case 3b:  Gamma/(sigma J) >= 1/(sigma P(l)),  P(l) = %.1f (4l + %.3f)(4l + %.3f)(2l + %.3f)^2' % (f(pre), f(a1), f(a2), f(a3)))


def P(l):
    return pre * (Iv(4) * l + a1) * (Iv(4) * l + a2) * (Iv(2) * l + a3) ** 2


def F(sig):                                                                    # sigma P(l) c_a/sqrt(l + C_a) with upper bounds
    l = iv.ln(Iv(1) / Iv(sig))
    return Iv(sig) * P(up(l)) * up(ca) / iv.sqrt(lo(l) + lo(Ca))


sig0 = Fr(23, 10 ** 9)
dlog = Iv(4) / (Iv(20) + a1) + Iv(4) / (Iv(20) + a2) + Iv(4) / (Iv(10) + a3)   # (ln P)'(l) at l = 5; decreasing in l
claim('sigma P(l)/sqrt(l + C_a) is increasing in sigma for l >= 5  ((ln P)\'(5) = %.3f < 1)' % f(dlog), dlog < Iv(1))
cap = Iv('0.01948')                                                            # a stated lower bound of c_a used in F
Fs = Iv(sig0) * P(up(iv.ln(Iv(1) / Iv(sig0)))) * Iv('0.0200') / iv.sqrt(lo(iv.ln(Iv(1) / Iv(sig0))))
print('    at sigma_0 = 2.3e-8:  sigma P(l) * 0.02/sqrt(l) <= %.4f  (so 1/(sigma P) >= c_a/sqrt(l + C_a) for all sigma <= sigma_0)' % f(Fs))
claim('sigma_0 = 2.3e-8: the minimum is the first branch for every sigma <= sigma_0  (c_a <= 0.02)', Fs <= Iv(1) and up(ca) <= Iv('0.0200'))
for s in (Fr(1, 100), Fr(1, 10 ** 4), Fr(1, 10 ** 6)):
    l = iv.ln(Iv(1) / Iv(s))
    print('    sigma = %-8s:  c_a/sqrt(l + C_a) >= %.5f,   1/(sigma P(l)) >= %.3e   (the minimum is the second branch here)' % (float(s), fl(ca / iv.sqrt(up(l) + Ca)), fl(Iv(1) / (Iv(s) * P(up(l))))))

# ---------------------------------------------------------------------------------------------------------------- (4)
print('(4) assembly (all density operators with Gamma >= 25 sigma^2, finite energy, (H2))')
cK = lo(fO25 * ca)
print('    g_Q >= f_O(25) * Gamma/(sigma J) >= c_K/sqrt(l + C_a) for sigma <= 2.3e-8,   c_K = f_O c_a >= %.5f,  C_a <= %.3f' % (fl(cK), f(Ca)))
claim('c_K >= 0.0105', cK >= Iv('0.0105'))

# ---------------------------------------------------------------------------------------------------------------- (5)
print('(5) theorem W+ (states with a nonnegative Wigner function; paper L applies to rho = W with eye sigma)')


def pjl(j, l):
    if min(j, l) == 0:
        return Fr(factorial(max(j, l)))                                        # universal: |B_j0|^2/q <= |Psi_j|^2
    return Fr(factorial(j) * factorial(l) * sum(comb(j, k) * comb(l, k) * 2 ** (j + l - 2 * k) for k in range(min(j, l) + 1)))


def CN(sig_max, NMAX=14):
    sg = Iv(sig_max); t2 = sig_max * sig_max / 4
    tot = Iv(0)
    for n in range(3, NMAX + 1):
        s_n = Iv(0)
        for j in range(n + 1):
            l = n - j
            s_n = s_n + k_bound(j, l, t2) * up(iv.sqrt(Iv(pjl(j, l)))) / Iv(factorial(j) * factorial(l))
        tot = tot + (sg ** (n - 3)) * s_n / Iv(2 ** (n + 1))
    # tail: k_jl <= 2^n + 2 <= 2^{n+1}, p_jl <= 2^n n!, sum 1/(j! l!) = 2^n/n!:  term_n <= sigma^{n-3} 2^{1.5 n}/sqrt(n!);  ratio <= 1/2
    n0 = NMAX + 1
    first = sg ** (n0 - 3) * iv.sqrt(Iv(8)) ** n0 / lo(iv.sqrt(Iv(Fr(factorial(n0)))))
    return up(tot + Iv(2) * up(first))


for sm in (Fr(1, 100), Fr(1, 20)):
    print('    C_N^{W+}(sigma <= %s) <= %.4f' % (sm, f(CN(sm))))
CN100 = CN(Fr(1, 100)); CN20 = CN(Fr(1, 20))
t2 = Fr(1, 100) ** 2 / 4
k20 = k_bound(2, 0, t2); k11 = k_bound(1, 1, t2)
kout = up(Iv(2) + SQ3 / iv.sqrt(Iv(112)) + Iv(Fr(3, 448)))
cX = lo(Iv('0.44625') / (r400 * iv.sqrt(Iv(Fr(32, 3)))))
nu_out = up(Iv(Fr(1, 24 * 112)) + (k20 * SQ2 + k11 * SQ5) / Iv(8) * Iv(2) * iv.sqrt(kout / Iv(112)) + CN100 / Iv(112))
d_out = lo(Iv(Fr(1, 2)) - nu_out)
c2 = lo(d_out * cX / kout * iv.sqrt(Iv(Fr(9, 20))))
Cp = up((iv.ln(Iv(2) * (iv.PI * iv.PI + sg2)) + iv.ln(Iv(20))) / Iv(2))
print('    outside (M >= 112 sigma^2, sigma <= 1/100):  |N_Moyal| <= %.5f M,  sigma J g_Q >= %.5f M,  g_Q >= c\'\'/sqrt(l + C\'),  c\'\' >= %.5f,  C\' <= %.4f   [classical L: 0.02106]' % (f(nu_out), fl(d_out), fl(c2), f(Cp)))
claim('c\'\' >= 0.0173 and C\' <= 2.990', c2 >= Iv('0.0173') and Cp <= Iv('2.990'))
# inside: J <= J_0 = 1.1e-4 (paper L, Prop. 18, for sigma <= 2.3e-8); sigma^2 <= 2.1718e-3, alpha >= 0.050649, Xi^2 <= J_0 (ln(1/(tau_W J_0))/(1 - tau_W) + 1), tau_W = 1/13
J0 = Iv(Fr(11, 10 ** 5)); tW = Iv(Fr(1, 13)); al_in = Iv('0.050649'); s2in = Iv('0.0021718')
Xi2 = up(J0 * (iv.ln(Iv(1) / (tW * J0)) / (Iv(1) - tW) + Iv(1)))
Xi = up(iv.sqrt(Xi2))
om = up(Iv(Fr(2, 3)) + s2in / Iv(24))
brk = up(Iv(4) * om * om * Xi2 / al_in + om * Xi / iv.sqrt(al_in) + ((Iv('0.6455') + CN20) * iv.sqrt(J0) + J0 / Iv(24)) / al_in)
print('    inside (J <= 1.1e-4):  Xi^2 <= %.6e, omega = 1/2 + 1/6 + sigma^2/24 <= %.5f,  bracket <= %.5f   [classical L: 0.24942]' % (f(Xi2), f(om), f(brk)))
c_in = lo((Iv(1) - brk) * cX * iv.sqrt(Iv(Fr(9, 20))))
print('    => sigma J g_Q >= %.4f Gamma,  g_Q >= %.5f/sqrt(l + C\')  (inside, sigma <= 2.3e-8)' % (fl(Iv(1) - brk), fl(c_in)))
claim('bracket <= 0.37 and the inside constant exceeds c\'\'', brk <= Iv('0.37') and c_in >= c2)

# ---------------------------------------------------------------------------------------------------------------- (6)
print('(6) corollary (W3) of FI as a theorem:  A <= eps_0 B^2  =>  Bt_m >= B/2  for every 0 < m <= 1 and every density operator')
e0 = Iv(Fr(4, 10 ** 7))
# need: C_W sqrt(1 + m1max + 1) sqrt(eps_0) sqrt(B) sqrt( ln(10/(2 eta eps_0 B^3)) ln(10/(2 eta B^2)) ) ln(1 + 1/(2 eta B)) <= 3/8 on (0, 1]
pre6 = up(CW * iv.sqrt(Iv(2) + m1max) * iv.sqrt(e0))


def g6(Blo, Bhi):
    """upper bound on [Blo, Bhi]: sqrt(B) increasing, the logarithms decreasing in B"""
    B_ = Iv(Blo)
    return up(pre6 * iv.sqrt(Iv(Bhi)) * iv.sqrt(iv.ln(Iv(10) / (Iv(2) * eta * e0 * B_ ** 3)) * iv.ln(Iv(10) / (Iv(2) * eta * B_ * B_))) * iv.ln(Iv(1) + Iv(1) / (Iv(2) * eta * B_)))


worst = Iv(0)
K6 = 4000                                                                      # B = 2^{-k/8}, k = 0..K6  (down to 2^-500)
for k in range(K6):
    v = g6(lo(Iv(2) ** Fr(-(k + 1), 8)), up(Iv(2) ** Fr(-k, 8)))
    if v.hi > worst.hi:
        worst = v
# tail B <= 2^-500 =: B*: with x = ln(1/B):  all three logarithms are <= 3x + 40, and e^{-x/2} (3x + 40)^2 is decreasing for x >= 4
xs = up(Iv(500) * iv.ln(Iv(2)))
tail6 = up(pre6 * iv.exp(-lo(Iv(500) * iv.ln(Iv(2))) / Iv(2)) * (Iv(3) * xs + Iv(40)) ** 2)
print('    eps_0 = 4e-7:  sup over B in (0, 1] of the (W3\') loss / B  <= %.4f  (tail B <= 2^-500: %.1e);  thermal part <= 1/8' % (f(worst), f(tail6)))
claim('loss <= (1/8 + 3/8) B, i.e. Bt_m >= B++ >= B/2', worst <= Iv(Fr(3, 8)) and tail6 <= Iv(Fr(3, 8)) and Iv(1) + e0 <= r400)
claim('the three logarithms are <= 3x + 40 for x = ln(1/B) >= 0', up(iv.ln(Iv(10) / (Iv(2) * eta * e0))) <= Iv(40) and up(iv.ln(Iv(1) + Iv(1) / (Iv(2) * eta))) <= Iv(40))

print('ALL CLAIMS HOLD' if ok else 'SOME CLAIM FAILED')
import sys
sys.exit(0 if ok else 1)
