"""constants.py -- stage FF: every explicit constant of the quantum theorem (route A, eta < 1), in interval arithmetic.

Uses iv.py of paper L's repository (decimal, 60 digits, outward rounding), copied unchanged.
For a rational eta in [0, 1):  kappa = 1/(1-eta), sigma~ = sigma/sqrt(kappa), a = sigma sqrt(kappa) = kappa sigma~,
eps = eta kappa sigma^2/2 = eta a^2/2, theta0 = eta a.   Standing hypothesis:  a <= A0 = 1e-2.

Claims certified here (each: whole enclosure on the stated side):
  main      c_X, and the cases 1, 2 of the main-term theorem at sigma~ <= 1e-2
  outer     delta_out <= 1/4 for Gamma >= C_o sigma^2, C_o = 100 kappa^2      (for the given eta, and uniformly in eta)
  inner     bracket(J~0) <= 1/4                                                 (small information, J~ <= J~0)
  range     J~max(sigma~0) <= J~0, monotone below sigma~0                       (inside Gamma < C_o sigma^2)
  final     c'_eta = (3/4) c_X sqrt(0.45) sqrt(1-eta) >= 0.06857 sqrt(1-eta),  C'_eta = 2.990 + (1/2) ln kappa
"""
from fractions import Fraction as Fr
import math
from iv import Iv, PI, sqrt, exp, ln

A0 = Fr(1, 100)
TAU_CORE = Fr(1, 10)
K_MAIN = 400


def c_X():
    lam = Fr(1, 2) * (1 - Fr(1, 20)) ** 2 - Fr(2, K_MAIN)
    return Iv(lam) / (Iv(1 + Fr(1, K_MAIN)) * sqrt(Iv(Fr(32, 3))))


def C_prime():
    return (ln(2 * (PI * PI + Iv(Fr(1, 10 ** 4)))) + ln(Iv(20))) / 2


def alpha0():
    """alpha = 1/(2(pi^2+sigma^2)) >= alpha0 for sigma <= 1e-2."""
    return 1 / (2 * (PI * PI + Iv(Fr(1, 10 ** 4))))


def common(eta):
    eta = Fr(eta)
    kap = 1 / (1 - eta)
    eps = Iv(eta * A0 ** 2 / 2)                  # upper end of eps
    th0 = Iv(eta * A0)
    return eta, kap, exp(eps), th0, exp(th0 * th0 / 2)


def outer(eta, c0=100):
    """delta_out for Gamma >= c0 kappa^2 sigma^2, a <= A0."""
    eta, kap, eeps, th0, eth = common(eta)
    Co = c0 * kap ** 2
    sig2 = Iv(A0 ** 2 / kap)                     # sigma^2 <= A0^2/kappa
    tE2 = sqrt(Iv(2)) * Iv(kap) / sqrt(Iv(Co))
    tR = (eeps * sqrt(Iv(kap ** 3)) / sqrt(Iv(6)) + Fr(1, 2)) / Iv(Co) + sig2 / 2 * tE2
    tN1 = eeps * Iv(eta ** 2) * sqrt(Iv(kap ** 3)) / 6 * 2 * (2 / sqrt(Iv(kap))) / sqrt(Iv(Co))
    tN2 = eeps * eth * Iv(eta ** 2 * kap ** 2) / 6 * 2 * (sqrt(Iv(2)) * Iv(eta) + sqrt(1 + th0 * th0)) / Iv(Co)
    tot = tE2 + tR + tN1 + tN2
    return dict(Co=Co, tE2=tE2, tR=tR, tN1=tN1, tN2=tN2, delta_out=tot, ok=tot <= Fr(1, 4))


def outer_uniform(c0=100):
    """The same bound, uniform in eta in [0,1): each term is bounded by its supremum over eta (kappa >= 1)."""
    eeps, th0 = exp(Iv(A0 ** 2 / 2)), Iv(A0)
    eth = exp(th0 * th0 / 2)
    tE2 = sqrt(Iv(2)) / sqrt(Iv(c0))
    tR = (eeps / sqrt(Iv(6)) + Fr(1, 2)) / c0 + Iv(A0 ** 2) / 2 * tE2          # kappa^{3/2}/kappa^2 <= 1, 1/kappa^2 <= 1
    tN1 = eeps * 4 / (6 * sqrt(Iv(c0)))                                          # eta^2 <= 1
    tN2 = eeps * eth * (sqrt(Iv(2)) + sqrt(1 + th0 * th0)) / (3 * c0)
    tot = tE2 + tR + tN1 + tN2
    return dict(tE2=tE2, tR=tR, tN1=tN1, tN2=tN2, delta_out=tot, ok=tot <= Fr(1, 4))


def bracket(eta, J0, tauW=Fr(1, 13), tauh=Fr(1, 13)):
    """Small information: for J~ <= J0 the remainders are at most N0/4 + bracket * A."""
    eta, kap, eeps, th0, eth = common(eta)
    J0 = Iv(Fr(J0))
    al = alpha0()
    assert J0 < exp(-Iv(tauW)) / Iv(tauW) and J0 < 1 / (exp(Iv(1)) * Iv(tauh))       # monotone ranges
    Xi2t = J0 * (ln(1 / (Iv(tauW) * J0)) / (1 - Iv(tauW)) + 1)                       # Lemma W for (Q, sigma~)
    Xi = Iv(kap) * sqrt(Xi2t)
    hn = sqrt(J0 * ln(1 / (Iv(tauh) * J0)) / (1 - Iv(tauh)))                         # ||h||_2
    cM = eeps * Iv(eta ** 2 * kap) / 6
    Xip = Xi + 2 * cM * hn
    b1 = Xip * Xip / al + Xip / (2 * sqrt(al))
    cM2 = eeps * eth * Iv(eta ** 2 * kap ** 2) / 6 * (sqrt(Iv(2)) * Iv(eta) + sqrt(1 + th0 * th0))
    b2 = cM2 * hn / al
    sJ = sqrt(Iv(kap) * J0)
    sig = sqrt(Iv(A0 ** 2 / kap))
    b3 = sJ * (eeps * sqrt(Iv(kap ** 3)) / sqrt(Iv(6)) + sJ / 4 + sig * Xi / 4) / al
    tot = b1 + b2 + b3
    return dict(Xi=Xi, h=hn, Xi_prime=Xip, b1=b1, b2=b2, b3=b3, bracket=tot, ok=tot <= Fr(1, 4))


def Jmax(eta, sig_t, tauB, c0=100):
    """J~max(sigma~) inside Gamma < C_o sigma^2 (tilde world: Gamma~ < C_o sigma~^2)."""
    eta = Fr(eta)
    kap = 1 / (1 - eta)
    Co = Iv(c0 * kap ** 2)
    s = Iv(Fr(sig_t))
    lt = ln(1 / s)
    arg = 2 * lt - ln(Iv(Fr(tauB)) * Co)
    RO = sqrt(32 * Co * Co * arg / (3 * (1 - Iv(Fr(tauB)))))
    B = (sqrt(Co) * s + sqrt(2 * s * RO + 4 * Co * s * s)) ** 2
    return dict(Jmax=Co * s * s + B, arg=arg, mono=arg > 1, incr_ok=(4 * Co * s * s) <= 1 / (exp(Iv(1)) * Iv(Fr(tauB))))


# --- float helpers to pick the parameters, which are then certified above ----------------------------------
def _f(x):
    return 0.5 * (float(x.lo) + float(x.hi))


def pick(eta, c0=100, digits=3):
    """Choose J~0 (largest with bracket <= 1/4), tau_B and sigma~0 by bisection in floats, round down, certify."""
    eta = Fr(eta)
    kap = 1 / (1 - eta)
    best = None
    for tw in (Fr(1, 8), Fr(1, 13), Fr(1, 20)):
        lo, hi = 1e-12, 1e-2
        for _ in range(80):
            mid = math.sqrt(lo * hi)
            try:
                ok = bracket(eta, Fr(mid).limit_denominator(10 ** 18), tw, tw)['ok']
            except AssertionError:
                ok = False
            lo, hi = (mid, hi) if ok else (lo, mid)
        if best is None or lo > best[0]:
            best = (lo, tw)
    J0f, tw = best
    e = math.floor(math.log10(J0f))
    J0 = Fr(math.floor(J0f / 10 ** e * 10 ** (digits - 1)), 10 ** (digits - 1)) * Fr(10) ** e      # rounded down
    br = bracket(eta, J0, tw, tw)
    assert br['ok']
    bestS = None
    for tb in (Fr(1, 100), Fr(1, 40), Fr(1, 20), Fr(1, 10)):
        lo, hi = 1e-30, float(A0 / kap)
        for _ in range(100):
            mid = math.sqrt(lo * hi)
            r = Jmax(eta, Fr(mid).limit_denominator(10 ** 40), tb, c0)
            ok = (r['Jmax'] <= Iv(J0)) and r['mono'] and r['incr_ok']
            lo, hi = (mid, hi) if ok else (lo, mid)
        if bestS is None or lo > bestS[0]:
            bestS = (lo, tb)
    stf, tb = bestS
    e = math.floor(math.log10(stf))
    st0 = Fr(math.floor(stf / 10 ** e * 10 ** (digits - 1)), 10 ** (digits - 1)) * Fr(10) ** e
    jm = Jmax(eta, st0, tb, c0)
    assert jm['Jmax'] <= Iv(J0) and jm['mono'] and jm['incr_ok'] and Iv(st0) <= Iv(A0 / kap)
    sig0 = sqrt(Iv(kap)) * Iv(st0)                      # sigma0 = sqrt(kappa) sigma~0
    return dict(eta=eta, kappa=kap, tauW=tw, J0=J0, bracket=br, tauB=tb, sig_t0=st0, Jmax=jm, sigma0=sig0)


def final(eta):
    eta = Fr(eta)
    cx = c_X()
    cp = Fr(3, 4) * cx * sqrt(Iv(Fr(45, 100))) * sqrt(Iv(1 - eta))
    Cp = C_prime() + ln(Iv(1 / (1 - eta))) / 2
    return dict(c_prime=cp, C_prime=Cp, c_claim_ok=cp >= Fr(6857, 100000) * sqrt(Iv(1 - eta)),
                C_claim_ok=Cp <= Fr(2990, 1000) + ln(Iv(1 / (1 - eta))) / 2)


def main_term_checks():
    cx = c_X()
    case1 = 1 / (Iv(K_MAIN + 1) * Iv(Fr(1, 100)))                   # 1/(401 sigma~) at sigma~ = 1e-2
    case2 = 1 / (8 * exp(Iv(1)) * Iv(TAU_CORE) * Iv(Fr(1, 100)))    # 1/(8 e tau sigma~)
    return dict(c_X=cx, c_X_ok=cx >= Fr(13629, 100000), case1=case1, case1_ok=case1 >= cx, case2=case2, case2_ok=case2 >= cx)


def report(etas=(0, Fr(1, 10), Fr(1, 4), Fr(1, 2), Fr(3, 4), Fr(9, 10)), verbose=True):
    rows = []
    mt = main_term_checks()
    ou = outer_uniform()
    if verbose:
        print('main term: c_X in %s  (>= 0.13629: %s);  case 1: %s >= c_X: %s;  case 2: %s >= c_X: %s'
              % (mt['c_X'], mt['c_X_ok'], mt['case1'], mt['case1_ok'], mt['case2'], mt['case2_ok']))
        print('outer, uniform in eta: delta_out <= %s  (<= 1/4: %s)   [E2 %s, R\' %s, kick %s + %s]'
              % (ou['delta_out'], ou['ok'], ou['tE2'], ou['tR'], ou['tN1'], ou['tN2']))
        print('C\' in %s' % C_prime())
    allok = mt['c_X_ok'] and mt['case1_ok'] and mt['case2_ok'] and ou['ok']
    for eta in etas:
        o = outer(eta)
        p = pick(eta)
        f = final(eta)
        ok = o['ok'] and p['bracket']['ok'] and f['c_claim_ok'] and f['C_claim_ok']
        allok = allok and ok
        rows.append(dict(eta=str(Fr(eta)), kappa=float(p['kappa']), C_o=float(o['Co']), delta_out=_f(o['delta_out']),
                         J0=float(p['J0']), tauW=str(p['tauW']), bracket=_f(p['bracket']['bracket']),
                         b1=_f(p['bracket']['b1']), b2=_f(p['bracket']['b2']), b3=_f(p['bracket']['b3']),
                         tauB=str(p['tauB']), sig_t0=float(p['sig_t0']), sigma0=float(p['sigma0'].lo),
                         Jmax=float(p['Jmax']['Jmax'].hi), c_prime=float(f['c_prime'].lo), C_prime=float(f['C_prime'].hi), ok=bool(ok)))
        if verbose:
            r = rows[-1]
            print('eta=%-5s kappa=%-6.3g C_o=%-8.5g delta_out<=%.5f | J~0=%.3g (tau_W=%s) bracket<=%.5f [%.4f+%.4f+%.4f] | tau_B=%s sigma~0=%.3g sigma0=%.3g J~max<=%.4g | c\'>=%.5f C\'<=%.4f | %s'
                  % (r['eta'], r['kappa'], r['C_o'], r['delta_out'], r['J0'], r['tauW'], r['bracket'], r['b1'], r['b2'], r['b3'],
                     r['tauB'], r['sig_t0'], r['sigma0'], r['Jmax'], r['c_prime'], r['C_prime'], 'all claims hold' if ok else 'FAILED'))
    return dict(rows=rows, all_ok=bool(allok), main=dict(c_X=_f(mt['c_X'])), outer_uniform=_f(ou['delta_out']))


if __name__ == '__main__':
    r = report()
    print('ALL CLAIMS HOLD' if r['all_ok'] else 'SOME CLAIM FAILED')
