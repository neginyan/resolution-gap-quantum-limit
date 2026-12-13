"""Stage FT, transplant 2: mixtures of coherent states whose P function is the localized-ripple state of paper O (stage U9),
at the Husimi scale sigma^2 = hbar/2: certified upper bounds of the gap, in interval arithmetic.

The state (kappa > 0, L0 = (99/100) pi, band rho):  P function mu_rho of u9_bound.py with the classical width tau = sqrt2 sigma, i.e.
    rho^_sigma = int mu_rho(z,p) |z,p><z,p| dz dp,      tau(rho) = sqrt(n beta Lam rho^(n+2)/(2(1+kappa))) = sqrt2 sigma,   Lam = ln(kappa L0/(8 sqrt2 rho)).
Its Husimi function is Q = mu_rho * N_{2 sigma^2} = mu_rho * N_{tau^2}: the classical coarse-graining at the width tau.  Quantities that depend on the
density alone are those of the classical observer at the width tau, divided by 2 (the unit is sigma^2 instead of tau^2):
    J_Q = J_cl/2,   Gamma_Q = Gamma_cl/2,   Gamma_Q/(sigma J_Q) = sqrt2 Gamma_cl/(tau J_cl).
Borrowed from stage U9 (u9_bound.bound, unchanged; Theorem U1 (i), (ii) and Step 3 of its proof; statements about the density alone):
    Gamma_cl/(tau J_cl) <= (1 + eta_u) F,   F = K(kappa)/sqrt(Lam) (n = 2),   J_cl <= J_up,   Gamma_cl >= G_low tau^2/T,   Var_mu(z) <= L0^2 (1 + 1e-1000)/(1 - 1e-1000),
    and all of eta_u, J_up, 1/G_low, T are nondecreasing in rho on (0, rho1].
Not borrowed: the classical remainder (Step 4 of U9).  Instead Theorem 45 of paper N (every density operator, sigma <= 1/10; fn_constants.rel, R4):
    sigma J_Q g_Q <= Gamma_Q + sigma Theta(J_Q) sqrt(5 Gamma_Q/2) + sigma^2 [5 J_Q/12 + r_3(J_Q, sigma) + R_4(sigma)],
so with Gamma_Q >= G_low sigma^2/T and J_Q <= J_up/2:
    g_Q <= sqrt2 (1 + delta_Q)(1 + eta_u) F,     delta_Q = Theta(J_up/2) sqrt(5T/(2 G_low)) + T [5 J_up/24 + r_3 + R_4]/G_low.
For the pendulum (n = 2, beta = 1/4): K(kappa) = sqrt(1+kappa)/2 and Lam >= (ln(1/tau) - C_3)/2, hence
    g_Q <= C_1/sqrt(ln(1/sigma) - C_2),    C_1 = (1 + delta_Q)(1 + eta_u) sqrt(1 + kappa),    C_2 = C_3 + ln(2)/2,     for all 0 < sigma <= tau(rho1)/sqrt2.
usage: python3 ft_constants_B.py      (from src/husimi_scale of the repository, or from the stage directory)"""
import os, sys, io, math, contextlib
from fractions import Fraction as Fr
from decimal import Decimal as Dc

HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (HERE, os.path.join(HERE, '..', 'in', 'U9_code', 'log_upper')):
    if os.path.exists(os.path.join(cand, 'u9_bound.py')):
        sys.path.insert(0, cand); break
for cand in (HERE, os.path.join(HERE, '..', 'husimi_scale'), os.path.join(HERE, '..', '..', 'fs', 'repo', 'src', 'husimi_scale')):
    if os.path.exists(os.path.join(cand, 'fn_constants.py')):
        os.chdir(cand); sys.path.insert(0, cand); break
OK = True
src = open('fn_constants.py').read().replace('sys.exit(0 if OK else 1)', '')
g = {'__name__': 'fn_constants'}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src, 'fn_constants.py', 'exec'), g)
print('fn_constants.py re-checked on loading: %s' % ('all claims hold' if g['OK'] else 'FAILED'))
OK &= g['OK']
iv, Iv = g['iv'], g['Iv']
hi, lo_, UP, LO, rel, R4 = g['hi'], g['lo_'], g['UP'], g['LO'], g['rel'], g['R4']
import u9_bound as Bd
from u9_params import EX


class ODec:                                                    # the number type for u9_bound.bound: decimal intervals (iv.py of this repository)
    @staticmethod
    def num(v): return v if isinstance(v, Iv) else Iv(Fr(v)) if isinstance(v, (int, Fr)) else Iv(Dc(v))
    sqrt = staticmethod(iv.sqrt); exp = staticmethod(iv.exp); ln = staticmethod(iv.ln); pi = staticmethod(lambda: iv.PI)
    lower = staticmethod(lambda v: v.lo); upper = staticmethod(lambda v: v.hi); tiny = staticmethod(lambda: Iv(Dc('1e-1000')))
    max = staticmethod(lambda a, b: Iv(max(a.lo, b.lo), max(a.hi, b.hi))); min = staticmethod(lambda a, b: Iv(min(a.lo, b.lo), min(a.hi, b.hi)))


def claim(text, cond):
    global OK
    OK &= bool(cond)
    print('    [%s] %s' % ('ok' if cond else 'FAILED', text))


def frac_up(x, digits=6):
    from decimal import ROUND_CEILING
    d = Iv.c(x).hi
    q = Dc(1).scaleb(d.adjusted() - digits + 1)
    return Fr(str((d / q).to_integral_value(rounding=ROUND_CEILING) * q))


_RC = {}


def remainder_consts(Jup, sig):
    """Theta(J) and 5J/12 + r_3(J, sigma) + R_4(sigma) for J <= Jup, sigma <= sig (both increasing in J and sigma, Theorem 45);
    J and sigma are replaced by max(., 1e-12), which only enlarges the bound."""
    Jup = max(Jup, Fr(1, 10 ** 12)); sig = max(sig, Fr(1, 10 ** 12))
    if (Jup, sig) not in _RC:
        if sig not in _RC:
            _RC[sig] = R4(sig)
        r = rel(Jup, sig)
        _RC[(Jup, sig)] = (r['Xi'], UP(Iv(Fr(5, 12)) * Iv(Jup) + r['r3'] + _RC[sig]))
    return _RC[(Jup, sig)]


SQ2 = iv.sqrt(Iv(2))
LN2H = iv.ln(Iv(2)) / 2
THETA = Fr(99, 100)


def tau_float(rho, kappa):
    """tau(rho) in floats (to choose rho1; the certified value comes from u9_bound.bound)"""
    L0 = 0.99 * math.pi
    lam = math.log(kappa * L0 / (8 * math.sqrt(2) * rho))
    return math.sqrt(2 * 0.25 * lam * rho ** 4 / (2 * (1 + kappa)))


def rho_for(sig, kappa):
    """a decimal rho1 (7 digits, rounded up) with tau(rho1) >= sqrt2 sigma"""
    target = math.log(math.sqrt(2)) + math.log(sig) if not isinstance(sig, Fr) else 0.5 * math.log(2) + math.log(sig.numerator) - math.log(sig.denominator)
    lo, hi_ = -5000.0, math.log(float(kappa) * 0.99 * math.pi / (8 * math.sqrt(2))) - 1.0
    f = lambda lr: 0.5 * math.log(0.25 * (math.log(float(kappa) * 0.99 * math.pi / (8 * math.sqrt(2))) - lr) / (1 + float(kappa))) + 2 * lr
    for _ in range(200):
        mid = (lo + hi_) / 2
        lo, hi_ = (mid, hi_) if f(mid) < target else (lo, mid)
    lr = hi_ / math.log(10)
    e = math.floor(lr)
    m = math.ceil(10 ** (lr - e) * 10 ** 6 * (1 + 1e-9)) + 1
    return '%de%d' % (m, e - 6)


def certify(kappa, rho1):
    """all 0 < sigma <= tau(rho1)/sqrt2, the state with the given kappa"""
    P = dict(EX['pendulum'], kappa=Fr(kappa), theta=THETA, tauW=Fr(1, 13))
    b = Bd.bound(ODec, P, rho1)
    tau = b['sigma']; sigQ = tau / SQ2                                    # enclosure of sigma at rho1
    T = b['L0'] * b['L0'] * (1 + b['x'] * b['x'] * b['y0'] * b['y0'])      # T = L0^2 + tau^2
    JQ = frac_up(b['J_up'] / 2)
    sQ = frac_up(sigQ)
    assert sQ <= Fr(1, 10)
    Th, br = remainder_consts(JQ, sQ)
    G = LO(b['G_low'])
    dQ = UP(Th * iv.sqrt(5 * T / (2 * G)) + T * br / G)
    C1 = UP((1 + dQ) * b['one_eta'] * 2 * b['Kk'])                        # 2 K(kappa) = sqrt(1 + kappa) for n = 2, beta = 1/4 (enclosure from u9_bound)
    assert abs(hi(2 * b['Kk']) - math.sqrt(1 + float(kappa))) < 1e-12
    C2 = UP(b['C3'] + LN2H)
    ell = iv.ln(1 / sigQ)                                                  # ln(1/sigma) at rho1 (the smallest on the range)
    assert (ell - C2).lo > 0
    g_at = UP(SQ2 * (1 + dQ) * b['one_eta'] * b['Kk'] / iv.sqrt(LO(b['Lam'])))      # sup of the bound on the range: its value at rho1
    Cell = UP(C1 * iv.sqrt(ell / (ell - C2)))                             # g_Q <= Cell/sqrt(ln(1/sigma)) on the range (l/(l - C2) decreases in l)
    # (H2): Var(z^) = Var_mu(z) + sigma^2
    varz = UP(b['L0'] * b['L0'] * (1 + Iv(Dc('1e-1000'))) / (1 - Iv(Dc('1e-1000'))) + sigQ * sigQ)
    return dict(b=b, sig=sigQ, dQ=dQ, eta_u=UP(b['one_eta'] - 1), C1=C1, C2=C2, g=g_at, Cell=Cell, JQ=JQ, Lam=b['Lam'], varz=varz, Th=Th, G=G, ell=ell)


def at_sigma(sig, kappa):
    r = certify(kappa, rho_for(sig, kappa))
    assert r['sig'].lo >= Iv(Fr(sig)).hi, 'rho1 too small'
    return r


def best_kappa(sig):
    """kappa (two digits) that minimizes the certified bound at sigma (float search over the certified function)"""
    best = None
    for k100 in list(range(4, 30, 1)) + list(range(30, 101, 5)):
        try:
            r = at_sigma(sig, Fr(k100, 100))
        except AssertionError:
            continue
        if best is None or r['g'].hi < best[1]['g'].hi:
            best = (Fr(k100, 100), r)
    return best


up = lambda v, d=4: math.ceil(hi(v) * 10 ** d * (1 + 1e-13)) / 10 ** d
SB = Fr(23, 10 ** 9)
# ------------------------------------------------------------------------------------------------ Part 1
print('Part 1: one family (fixed kappa) for all 0 < sigma <= sigma_*:   g_Q <= C_1/sqrt(l - C_2) <= C/sqrt(l),   l = ln(1/sigma)')
print('    kappa  sigma_*   rho1        | Lam >=   eps0 <=  eta_u <=   J_Q <=     delta_Q <=  | C_1 <=   C_2 <=   C <=     sup g_Q <= | Var(z^) <= pi^2')
FAM = {}
for kap, sg in ((Fr(1, 2), SB), (Fr(3, 10), SB), (Fr(1, 5), SB), (Fr(1, 10), SB), (Fr(1, 2), Fr(1, 10 ** 6)), (Fr(1, 5), Fr(1, 10 ** 6)), (Fr(1, 5), Fr(1, 10 ** 12)), (Fr(1, 10), Fr(1, 10 ** 30)), (Fr(1, 20), Fr(1, 10 ** 100))):
    r = at_sigma(sg, kap)
    FAM[(kap, sg)] = r
    print('    %-6s %-9.3g %-11s | %.4f  %.4f  %.6f  %.3e  %.6f   | %.5f  %.4f  %.4f  %.5f    | %s' % (
        str(kap), float(sg), rho_for(sg, kap), lo_(r['Lam']), hi(r['b']['em']), hi(r['eta_u']), float(r['JQ']), hi(r['dQ']), up(r['C1'], 5), up(r['C2']), up(r['Cell']), up(r['g'], 5),
        bool(r['varz'] <= iv.PI * iv.PI)))
r5, r2 = FAM[(Fr(1, 2), SB)], FAM[(Fr(1, 5), SB)]
claim('kappa = 1/2, every 0 < sigma <= 2.3e-8:  g_Q <= 1.2595/sqrt(l - 4.264) <= 1.448/sqrt(l),  sup g_Q <= 0.3451 < 0.3530',
      r5['C1'] <= Iv('1.2595') and r5['C2'] <= Iv('4.264') and r5['Cell'] <= Iv('1.448') and r5['g'] <= Iv('0.3451'))
claim('kappa = 1/5, every 0 < sigma <= 2.3e-8:  g_Q <= 1.1235/sqrt(l - 6.057) <= 1.388/sqrt(l),  sup g_Q <= 0.3309 < 0.3530     (Theorem 9 now: 3.63/sqrt(l))',
      r2['C1'] <= Iv('1.1235') and r2['C2'] <= Iv('6.057') and r2['Cell'] <= Iv('1.388') and r2['g'] <= Iv('0.3309'))
claim('every state of the table satisfies (H2): Var(z^) <= pi^2', all(r['varz'] <= iv.PI * iv.PI for r in FAM.values()))

# ------------------------------------------------------------------------------------------------ Part 2
print('Part 2: single widths, kappa chosen for each (two digits)')
print('    sigma     kappa  | Lam >=    J_Q <=     eta_u <=   delta_Q <=  | g_Q <=    g_Q sqrt(l) <=  | Theorem 9 (Table I) now')
OLD = {Fr(23, 10 ** 9): '0.8625', Fr(1, 10 ** 8): '0.8108', Fr(1, 10 ** 12): '0.4879', Fr(1, 10 ** 16): '0.3615', Fr(1, 10 ** 20): '0.2959', Fr(1, 10 ** 24): '0.2550', Fr(1, 10 ** 50): '0.1525', Fr(1, 10 ** 100): '0.1007'}
T2 = {}
for sg in (Fr(1, 10 ** 6), Fr(1, 10 ** 7), SB, Fr(1, 10 ** 8), Fr(1, 10 ** 10), Fr(1, 10 ** 12), Fr(1, 10 ** 16), Fr(1, 10 ** 20), Fr(1, 10 ** 24), Fr(1, 10 ** 50), Fr(1, 10 ** 100)):
    kap, r = best_kappa(sg)
    T2[sg] = (kap, r)
    gsl = UP(r['g'] * iv.sqrt(iv.ln(1 / Iv(sg))))
    print('    %-9.3g %-6s | %.4f   %.3e  %.6f   %.6f    | %.4f    %.4f          | %s' % (float(sg), str(kap), lo_(r['Lam']), float(r['JQ']), hi(r['eta_u']), hi(r['dQ']), up(r['g']), up(gsl), OLD.get(sg, '-')))
claim('sigma = 2.3e-8: g_Q <= 0.3309;  sigma = 1e-8: g_Q <= 0.3175;  sigma = 1e-12: g_Q <= 0.2320;  sigma = 1e-20: g_Q <= 0.1666;  sigma = 1e-100: g_Q <= 0.0684',
      T2[SB][1]['g'] <= Iv('0.3309') and T2[Fr(1, 10 ** 8)][1]['g'] <= Iv('0.3175') and T2[Fr(1, 10 ** 12)][1]['g'] <= Iv('0.2320')
      and T2[Fr(1, 10 ** 20)][1]['g'] <= Iv('0.1666') and T2[Fr(1, 10 ** 100)][1]['g'] <= Iv('0.0684'))
claim('sigma = 1e-8: g_Q sqrt(l) <= 1.363;  sigma = 1e-20: 1.131;  sigma = 1e-100: 1.038',
      all(UP(T2[sg][1]['g'] * iv.sqrt(iv.ln(1 / Iv(sg)))) <= Iv(v) for sg, v in ((Fr(1, 10 ** 8), '1.363'), (Fr(1, 10 ** 20), '1.131'), (Fr(1, 10 ** 100), '1.038'))))

# ------------------------------------------------------------------------------------------------ Part 3
print('Part 3: the coarsest width below the bound 0.3530 of every pure state (Theorem 8, sigma <= 1e-6)')
PURE = Iv('0.3530')


def below(sg):
    k, r = best_kappa(sg)
    return (r['g'] < PURE), k, r


lo, hi_ = 1e-8, 1e-6
for _ in range(14):
    mid = math.sqrt(lo * hi_)
    okb, _, _ = below(Fr(mid).limit_denominator(10 ** 20))
    lo, hi_ = (mid, hi_) if okb else (lo, mid)
e = math.floor(math.log10(lo))
SC = Fr(math.floor(lo / 10 ** e * 10), 10) * Fr(10) ** e
okb, kc, rc = below(SC)
print('    sigma_c = %.2g (kappa = %s):  sup over 0 < sigma <= sigma_c of g_Q <= %.5f;  C_1 <= %.4f, C_2 <= %.4f' % (float(SC), str(kc), up(rc['g'], 5), up(rc['C1']), up(rc['C2'])))
claim('for every 0 < sigma <= 7.4e-8 the state with kappa = %s has g_Q < 0.3530, and Var(z^) <= pi^2' % str(kc), okb and SC >= Fr('7.4e-8') and kc == Fr(23, 100) and rc['varz'] <= iv.PI * iv.PI)
claim('sigma_c <= 1e-6 (the range of the pure-state bound 0.3530)', SC <= Fr(1, 10 ** 6))

# ------------------------------------------------------------------------------------------------ Part 4
print('Part 4: the asymptotic constant.  For fixed kappa, C_1 -> sqrt(1 + kappa) as the range shrinks (eta_u, delta_Q -> 0), and C_2/l -> 0')
AS = {}
for kap, sg in ((Fr(1, 10), Fr(1, 10 ** 30)), (Fr(1, 100), Fr(1, 10 ** 100)), (Fr(1, 1000), Fr(1, 10 ** 300)), (Fr(1, 10000), Fr(1, 10 ** 900))):
    r = at_sigma(sg, kap)
    AS[kap] = r
    print('    kappa = %-7s sigma <= 1e-%-4d  C_1 <= %.6f  (sqrt(1 + kappa) = %.6f),  C_2 <= %.3f,  g_Q sqrt(l) <= %.4f on the range' % (str(kap), len(str(sg.denominator)) - 1, up(r['C1'], 6), math.sqrt(1 + float(kap)), up(r['C2'], 3), up(r['Cell'])))
claim('kappa = 1/100, sigma <= 1e-100: g_Q sqrt(l) <= 1.07;  kappa = 1/10000, sigma <= 1e-900: g_Q sqrt(l) <= 1.011   (limit: sqrt(1 + kappa); infimum over kappa: 1)',
      AS[Fr(1, 100)]['Cell'] <= Iv('1.07') and AS[Fr(1, 10000)]['Cell'] <= Iv('1.011'))
print('ALL FT-B CONSTANT CLAIMS HOLD' if OK else 'SOME CLAIM FAILED')
sys.exit(0 if OK else 1)
