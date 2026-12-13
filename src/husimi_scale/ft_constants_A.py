"""Stage FT, transplant 1: the split by the information for eta < 1 (the method of Lemma 21 of paper O and of Sec. IX.A of paper N),
in interval arithmetic.  It replaces part (a) and Step 2 (Propositions 27) of the proof of Theorem 5.

Reuses, unchanged: fr_constants_A.py (which loads fn_constants.py and src/blurred/constants.py = bc).
Notation of Sec. V: chi = 1/(1 - eta), sigma~ = sigma/sqrt(chi), J~ = J/chi, a = sigma sqrt(chi) <= 1e-2, eps = eta a^2/2, theta_0 = eta a,
alpha >= 1/(2 (pi^2 + 1e-4)),  tau = tau_W = 1/13,  L(x) = ln(1/(tau x))/(1 - tau) + 1,  L_h(x) = ln(1/(tau x))/(1 - tau).
sigma J g_Q = Gamma + E_2 + R'_W + N  (Eq. (splitA)).  The bounds used (all in the paper):
   |E_2| <= (sigma/2) sqrt(S_p) Xi,   Xi = chi Xi~,   Xi~^2 <= I~_z L(I~_z)            (Proposition 22, Lemma 17 for (Q, sigma~))
   |R'_W| <= sigma^2 [e^eps chi^{3/2} sqrt(I_p)/sqrt6 + J/4 + |E_2|/2]                   (Proposition 22)
   |N| <= e^eps eta^2 chi^{3/2} (sigma/6) ||h||_2 [sqrt(S_p/chi) + omega(theta_0) + a e^{theta_0^2/2} sqrt(1 + theta_0^2)],  ||h||_2^2 <= I~_p L_h(I~_p)   (Proposition 24)
   sqrt(S_p) <= sqrt(2 N^0) + sqrt(A/2),   S_p <= (5/2) Gamma,   N^0 + A <= Gamma           (Lemma 15)
   A >= alpha sigma^2  (Lemma 14),      Gamma >= sigma J m,  m = c_X/sqrt(Lambda_Q)          (Proposition 26)

Inside (J~ <= J~_0):   |E_2 + R'_W + N| <= beta (N^0 + A) <= beta Gamma  when  b_1(beta) + b_2 + b_3 <= beta, where, with Xi' = Xi + 2 c_M ||h||_2,
   b_1(beta) = Xi'^2/(8 beta alpha) + Xi'/(2 sqrt(2 alpha))      (Young: (sigma Xi'/sqrt2) sqrt(N^0) <= beta N^0 + sigma^2 Xi'^2/(8 beta)),   b_2, b_3 as in Sec. V;
   the smallest such beta is  beta_in = (c + sqrt(c^2 + Xi'^2/(2 alpha)))/2,  c = Xi'/(2 sqrt(2 alpha)) + b_2 + b_3.
Outside (J~ > J~_0), with X = sigma/m = sigma sqrt(Lambda_Q)/c_X  (increasing in sigma), L_0 = L(J~_0), L_h0 = L_h(J~_0):
   |E_2|/Gamma <= T_E = sqrt(5 chi L_0 X/8),
   |R'_W|/Gamma <= e^eps chi X/(sqrt6 sqrt(J~_0)) + X/4 + (sigma^2/2) T_E,
   |N|/Gamma   <= e^eps eta^2 sqrt(chi)/6 sqrt(5 L_h0 X/2) + e^eps e^{theta_0^2/2} eta^2 chi (sqrt2 eta + sqrt(1 + theta_0^2)) sqrt(L_h0) X/(6 sqrt(J~_0)).
Every term is a nondecreasing function of sigma (through X, eps, theta_0) and of eta (through chi, eta, eps, theta_0, 1/m), so the values at
(eta_max, sigma_*) hold for all eta <= eta_max and all 0 < sigma <= sigma_*.
usage: python3 ft_constants_A.py        (from src/husimi_scale of the repository, or from the stage directory)"""
import os, sys, io, math, contextlib
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (HERE, os.path.join(HERE, '..', 'husimi_scale'), os.path.join(HERE, '..', '..', 'fs', 'repo', 'src', 'husimi_scale')):
    if os.path.exists(os.path.join(cand, 'fr_constants_A.py')):
        os.chdir(cand); sys.path.insert(0, cand); break
OK = True
src = ''.join(open('fr_constants_A.py').read().rsplit('sys.exit(0 if OK else 1)', 1))      # drop only its own last line
g = {'__name__': 'fr_constants_A', '__file__': os.path.join(os.getcwd(), 'fr_constants_A.py')}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src, 'fr_constants_A.py', 'exec'), g)
print('fr_constants_A.py (with fn_constants.py and blurred/constants.py) re-checked on loading: %s' % ('all claims hold' if g['OK'] else 'FAILED'))
OK &= g['OK']
iv, Iv, UP, LO, hi, lo_, bc = g['iv'], g['Iv'], g['UP'], g['LO'], g['hi'], g['lo_'], g['bc']
bracket_t, beta_out_t, CA, CCA = g['bracket_t'], g['beta_out_t'], g['CA'], g['CCA']
TAUW = Fr(1, 13)
SQ2, SQ6 = iv.sqrt(Iv(2)), iv.sqrt(Iv(6))


def claim(text, cond):
    global OK
    OK &= bool(cond)
    print('    [%s] %s' % ('ok' if cond else 'FAILED', text))


def up(v, d=5):
    return math.ceil(hi(v) * 10 ** d * (1 + 1e-13)) / 10 ** d


MAIN = 10          # the strain-deficit bound: Lambda(sigma) = (2 ln(1/sigma) + ln(2 (pi^2 + sigma^2)) + ln(MAIN))/0.9;
#                    MAIN = 10: Theorem 16 of paper O (tau = 1/10);  MAIN = 20: Theorem 11 of paper L, as in Proposition 26 of paper N now.


def C_prime():
    """C' with Lambda <= (2/0.9) (ln(1/sigma) + C') for sigma <= 1e-2:  2.643 for MAIN = 10, 2.990 for MAIN = 20"""
    return (iv.ln(2 * (iv.PI * iv.PI + Iv(Fr(1, 10 ** 4)))) + iv.ln(Iv(MAIN))) / 2


def X_of(sig, etamax):
    """X = sigma/m(sigma) = sigma sqrt(Lambda_Q)/c_X at (etamax, sigma): an upper bound for all eta <= etamax and all smaller sigma
    (sigma^2 (2 ln(1/sigma) + const) is increasing while 2 ln(1/sigma) + const > 1; Lambda <= (2 ln(1/sigma) + 2 C')/0.9 for sigma <= 1e-2)."""
    chi = 1 / (1 - Fr(etamax)); s = Iv(Fr(sig))
    lam = (2 * iv.ln(1 / s) + 2 * C_prime()) / Iv(Fr(9, 10))
    assert (2 * iv.ln(1 / s) + 2 * C_prime()).lo > 1 and Fr(sig) ** 2 * chi <= bc.A0 ** 2
    lamQ = Iv(chi) * (lam + iv.ln(Iv(chi)) / Iv(Fr(9, 10)))
    return UP(s * iv.sqrt(lamQ) / LO(bc.c_X()))


def pieces(etamax, J0):
    eta, chi, eeps, th0, eth = bc.common(etamax)
    J0 = Iv(Fr(J0)); al = bc.alpha0(); tw = Iv(TAUW)
    assert J0 < bc.exp(-tw) / tw and J0 < 1 / (bc.exp(Iv(1)) * tw)          # x L(x) and x L_h(x) are increasing up to these points
    assert 2 < (bc.exp(-tw) / tw).lo and 2 < (1 / (bc.exp(Iv(1)) * tw)).lo  # ... and J~ <= J <= 2 lies below them
    Lh = iv.ln(1 / (tw * J0)) / (1 - tw); L0 = Lh + 1
    return eta, chi, eeps, th0, eth, J0, al, L0, Lh


def inner(etamax, J0):
    eta, chi, eeps, th0, eth, J0, al, L0, Lh = pieces(etamax, J0)
    Xi = Iv(chi) * iv.sqrt(J0 * L0)
    hn = iv.sqrt(J0 * Lh)
    cM = eeps * Iv(eta ** 2 * chi) / 6
    Xip = Xi + 2 * cM * hn
    b2 = eeps * eth * Iv(eta ** 2 * chi ** 2) / 6 * (SQ2 * Iv(eta) + iv.sqrt(1 + th0 * th0)) * hn / al
    sJ = iv.sqrt(Iv(chi) * J0)
    b3 = sJ * (eeps * iv.sqrt(Iv(chi ** 3)) / SQ6 + sJ / 4 + Iv(bc.A0) * Xi / 4) / al               # sigma <= a <= A0
    c = Xip / (2 * iv.sqrt(2 * al)) + b2 + b3
    beta = UP((c + iv.sqrt(c * c + Xip * Xip / (2 * al))) / 2 * Iv(1 + Fr(1, 10 ** 30)))
    # check the defining inequality b_1(beta) + b_2 + b_3 <= beta directly
    b1 = Xip * Xip / (8 * beta * al) + Xip / (2 * iv.sqrt(2 * al))
    assert (b1 + b2 + b3).hi <= beta.lo
    return beta, (b1, b2, b3)


def outer(etamax, J0, sig):
    eta, chi, eeps, th0, eth, J0, al, L0, Lh = pieces(etamax, J0)
    X = X_of(sig, etamax)
    sJ0 = iv.sqrt(J0)
    tE = iv.sqrt(5 * Iv(chi) * L0 * X / 8)
    tR = eeps * Iv(chi) * X / (SQ6 * sJ0) + X / 4 + Iv(bc.A0 ** 2) / 2 * tE
    tN1 = eeps * Iv(eta ** 2) * iv.sqrt(Iv(chi)) / 6 * iv.sqrt(5 * Lh * X / 2)
    tN2 = eeps * eth * Iv(eta ** 2 * chi) * (SQ2 * Iv(eta) + iv.sqrt(1 + th0 * th0)) * iv.sqrt(Lh) * X / (6 * sJ0)
    return UP(tE + tR + tN1 + tN2), (tE, tR, tN1, tN2), X


def beta_of(etamax, sig, J0):
    bi, pi_ = inner(etamax, J0)
    bo, po, X = outer(etamax, J0, sig)
    return (bi if bi.hi > bo.hi else bo), bi, bo, pi_, po, X


def rat(x, digits=3):
    e = math.floor(math.log10(x))
    return Fr(round(x / 10 ** e * 10 ** (digits - 1)), 10 ** (digits - 1)) * Fr(10) ** e


def best_J0(etamax, sig):
    """J~_0 that balances inside and outside (float search on the certified functions; the result is then certified as it stands)"""
    lo, hi_ = 1e-16, 1e-2
    for _ in range(60):
        mid = math.sqrt(lo * hi_)
        _, bi, bo, _, _, _ = beta_of(etamax, sig, Fr(mid).limit_denominator(10 ** 30))
        if bi.hi > bo.hi:
            hi_ = mid
        else:
            lo = mid
    return rat(math.sqrt(lo * hi_))


def sigma_max(etamax, target=Fr(1, 4)):
    """largest sigma (3 digits, rounded down) with beta <= target for all eta <= etamax, and the J~_0 used"""
    chi = 1 / (1 - Fr(etamax))
    lo, hi_ = 1e-14, float(bc.A0) / math.sqrt(float(chi)) * 0.999
    J0 = None
    for _ in range(50):
        mid = math.sqrt(lo * hi_)
        s = Fr(mid).limit_denominator(10 ** 30)
        j = best_J0(etamax, s)
        ok = beta_of(etamax, s, j)[0] <= target
        lo, hi_ = (mid, hi_) if ok else (lo, mid)
    e = math.floor(math.log10(lo))
    s = Fr(math.floor(lo / 10 ** e * 100), 100) * Fr(10) ** e
    j = best_J0(etamax, s)
    assert beta_of(etamax, s, j)[0] <= target
    return s, j


cx = bc.c_X()
C0 = iv.sqrt(Iv(Fr(45, 100))) * cx                       # c_X sqrt(0.45) >= 0.09142


def consts(etamax, beta):
    c = LO((1 - beta) * C0 * iv.sqrt(Iv(1 - Fr(etamax))))
    C = UP(C_prime() + iv.ln(Iv(1 / (1 - Fr(etamax)))) / 2)
    return c, C


# ------------------------------------------------------------------------------------------------ Part 1
print('Part 1: |sigma J g_Q - Gamma| <= beta Gamma for all eta <= eta_max and all 0 < sigma <= sigma_*   (inside J~ <= J~_0, outside J~ > J~_0)')
print('    eta_max sigma_*    J~_0      | inside: beta_in (b_1 + b_2 + b_3)            | outside: beta_out (E_2, R\'_W, N)                  | beta      | g_Q >= c/sqrt(l + C):  c      C')
RES = {}
ETAS = (Fr(0), Fr(1, 10), Fr(1, 4), Fr(1, 2), Fr(3, 4), Fr(17, 20))
SIGS = (Fr(41, 10 ** 6), Fr(23, 10 ** 9), Fr(1, 10 ** 8), Fr(6, 10 ** 10), Fr(1, 10 ** 10), Fr(1, 10 ** 12))
for em in ETAS:
    for sg in SIGS:
        if Fr(sg) ** 2 / (1 - em) > bc.A0 ** 2:
            continue
        J0 = best_J0(em, sg)
        b, bi, bo, pi_, po, X = beta_of(em, sg, J0)
        if b.hi >= 1:
            print('    %-7s %-10.3g no bound below 1' % (str(em), float(sg)))
            continue
        c, C = consts(em, b)
        RES[(em, sg)] = dict(J0=J0, beta=b, bi=bi, bo=bo, c=c, C=C, X=X)
        print('    %-7s %-10.3g %-9.3g | %.5f (%.5f + %.5f + %.5f) | %.5f (%.5f, %.5f, %.5f) | %.5f | %.5f  %.4f' % (
            str(em), float(sg), float(J0), up(bi), up(pi_[0]), up(pi_[1]), up(pi_[2]), up(bo), up(po[0]), up(po[1]), up(po[2] + po[3]), up(b), lo_(c), hi(C)))
H, S0 = Fr(1, 2), Fr(23, 10 ** 9)
claim('every eta <= 1/2, sigma <= 2.3e-8:  |sigma J g_Q - Gamma| <= 0.0177 Gamma  and  g_Q >= 0.0635/sqrt(l + 2.990)   (Theorem 12 now: 0.0484/sqrt(l + 3.337) for sigma <= 6e-10)',
      RES[(H, S0)]['beta'] <= Iv('0.0177') and RES[(H, S0)]['c'] >= Iv('0.0635') and RES[(H, S0)]['C'] <= Iv('2.990'))
claim('the estimate "relative remainder below 1%% at sigma = 2.3e-8": certified beta <= %.4f (eta <= 1/2), %.4f (eta <= 1/4), %.4f (eta <= 1/10), %.4f (eta = 0): below 1%% for eta <= 1/4, below 1.8%% for eta <= 1/2'
      % tuple(up(RES[(e, S0)]['beta'], 4) for e in (H, Fr(1, 4), Fr(1, 10), Fr(0))), RES[(Fr(1, 4), S0)]['beta'] <= Iv('0.01') and RES[(H, S0)]['beta'] <= Iv('0.018'))
S41 = Fr(41, 10 ** 6)
claim('classical observer (eta = 0), sigma <= 4.1e-5 (the range of Theorem 5 of paper O):  beta <= 0.1763 <= 1/4 and g >= 0.0753/sqrt(l + 2.643)  (paper O: 0.0685/sqrt(l + 2.643))',
      RES[(Fr(0), S41)]['beta'] <= Iv('0.1763') and RES[(Fr(0), S41)]['c'] >= Iv('0.0753') and RES[(Fr(0), S41)]['C'] <= Iv('2.643'))
claim('classical observer, sigma <= 2.3e-8:  beta <= 0.0055 and g >= 0.0909/sqrt(l + 2.643)',
      RES[(Fr(0), S0)]['beta'] <= Iv('0.0055') and RES[(Fr(0), S0)]['c'] >= Iv('0.0909'))
claim('c_X sqrt(0.45) >= 0.09142 (the limit of the constant as beta -> 0, eta = 0) and C\' <= 2.643 (paper O)', C0 >= Iv('0.09142') and C_prime() <= Iv('2.643'))

print('Part 2: the largest width with beta <= 1/4 (the new sigma_0(eta) of Theorem 5; before: Step 2)')
OLD = {Fr(0): '4.28e-8', Fr(1, 10): '2.61e-8', Fr(1, 4): '1.02e-8', Fr(1, 2): '8.51e-10', Fr(3, 4): '8.46e-12', Fr(9, 10): '2.57e-14'}
SM = {}
for em in (Fr(0), Fr(1, 10), Fr(1, 4), Fr(1, 2), Fr(3, 4), Fr(9, 10)):
    s, j = sigma_max(em)
    b = beta_of(em, s, j)[0]
    SM[em] = (s, j, b)
    print('    eta_max = %-5s sigma <= %.3g  (J~_0 = %.3g, beta <= %.5f);   before: sigma_0(eta) = %s' % (str(em), float(s), float(j), up(b), OLD[em]))
claim('new ranges with |sigma J g_Q - Gamma| <= Gamma/4:  eta = 0: 8.8e-5,  eta <= 1/10: 6.6e-5,  eta <= 1/4: 3.6e-5,  eta <= 1/2: 6.6e-6,  eta <= 3/4: 2.5e-7,  eta <= 9/10: 4.8e-9',
      all(SM[e][0] >= Fr(v) and SM[e][2] <= Fr(1, 4) for e, v in ((Fr(0), '8.8e-5'), (Fr(1, 10), '6.6e-5'), (Fr(1, 4), '3.6e-5'), (H, '6.6e-6'), (Fr(3, 4), '2.5e-7'), (Fr(9, 10), '4.8e-9'))))

# ------------------------------------------------------------------------------------------------ Part 3
print('Part 3: one pair (c, C) for all eta in [0, 1], sigma <= 2.3e-8')
cH = LO(Iv('0.0138') * (1 - g['RES'][S0][3]))            # fr_constants_A: eta in [1/2, 1], sigma <= 2.3e-8, beta <= 0.2212
claim('junction at eta = 1/2 (as in Theorem 12): eta <= 1/2: %.4f/sqrt(l + 2.990);  eta >= 1/2: 0.0107/sqrt(l + 3.80)   =>   g_Q >= 0.0107/sqrt(l + 3.80) for all eta in [0, 1], sigma <= 2.3e-8'
      % lo_(RES[(H, S0)]['c']), cH >= Iv('0.0107') and RES[(H, S0)]['c'] >= Iv('0.0107') and RES[(H, S0)]['C'] <= Iv('3.80'))


def upper_branch(etastar, sig, J0):
    """eta in [etastar, 1]: the two-shift expansion with theta <= 1/etastar; Gamma/(sigma J) >= sqrt(etastar) C_A/sqrt(l + ln(1/etastar)/2 + C_a)"""
    th = 1 / Fr(etastar)
    b_in, r = bracket_t(J0, sig, th)
    bo, t1, t2 = beta_out_t(J0, sig, th)
    beta = b_in if b_in.hi > bo.hi else bo
    c = LO((1 - beta) * iv.sqrt(Iv(Fr(etastar))) * Iv(CA))
    C = UP(iv.ln(Iv(th)) / 2 + Iv(CCA))
    return beta, b_in, bo, c, C


def best_J0_upper(etastar, sig):
    th = 1 / Fr(etastar)
    lo, hi_ = 1e-10, 1e-4
    for _ in range(22):
        mid = math.sqrt(lo * hi_)
        j = Fr(mid).limit_denominator(10 ** 30)
        if bracket_t(j, sig, th)[0].hi > beta_out_t(j, sig, th)[0].hi:
            hi_ = mid
        else:
            lo = mid
    return rat(math.sqrt(lo * hi_))


JUN = {}
print('    junction eta_* | eta <= eta_*: J~_0, beta, c, C                  | eta >= eta_* (theta <= 1/eta_*): J_0, beta, c, C            | pair for all eta')
for es in (Fr(1, 2), Fr(3, 5), Fr(2, 3), Fr(3, 4), Fr(4, 5), Fr(17, 20)):
    jl = best_J0(es, S0)
    bl = beta_of(es, S0, jl)[0]
    cl, Cl = consts(es, bl)
    ju = best_J0_upper(es, S0)
    bu, b_in, bo, cu, Cu = upper_branch(es, S0, ju)
    cpair = cl if cl.lo < cu.lo else cu
    Cpair = Cl if Cl.hi > Cu.hi else Cu
    JUN[es] = dict(jl=jl, bl=bl, cl=cl, Cl=Cl, ju=ju, bu=bu, cu=cu, Cu=Cu, c=cpair, C=Cpair)
    print('    %-14s | %.3g  %.5f  %.5f  %.4f | %.3g  %.5f  %.5f  %.4f | c >= %.5f, C <= %.4f' % (
        str(es), float(jl), up(bl), lo_(cl), hi(Cl), float(ju), up(bu), lo_(cu), hi(Cu), lo_(cpair), hi(Cpair)))
B34, B85 = JUN[Fr(3, 4)], JUN[Fr(17, 20)]
claim('junction at eta_* = 3/4, sigma <= 2.3e-8:  eta <= 3/4: beta <= 0.0806, g_Q >= 0.0420/sqrt(l + 3.336);  eta >= 3/4: beta <= 0.1463, g_Q >= 0.0144/sqrt(l + 3.594)',
      B34['bl'] <= Iv('0.0806') and B34['cl'] >= Iv('0.0420') and B34['Cl'] <= Iv('3.336') and B34['bu'] <= Iv('0.1463') and B34['cu'] >= Iv('0.0144') and B34['Cu'] <= Iv('3.594'))
claim('junction at eta_* = 17/20, sigma <= 2.3e-8:  eta <= 17/20: beta <= 0.2333, g_Q >= 0.0271/sqrt(l + 3.592);  eta >= 17/20: beta <= 0.1307, g_Q >= 0.0156/sqrt(l + 3.532)',
      B85['bl'] <= Iv('0.2333') and B85['cl'] >= Iv('0.0271') and B85['Cl'] <= Iv('3.592') and B85['bu'] <= Iv('0.1307') and B85['cu'] >= Iv('0.0156') and B85['Cu'] <= Iv('3.532'))
claim('ONE PAIR for all eta in [0, 1], sigma <= 2.3e-8 (junction 17/20):  g_Q >= 0.0156/sqrt(l + 3.60)   (Theorem 12 now: 0.0126/sqrt(l + 3.80) for sigma <= 6e-10; Theorem 7 at eta = 1: 0.0172/sqrt(l + 3.45))',
      B85['c'] >= Iv('0.0156') and B85['C'] <= Iv('3.60'))
SD_lo = LO(C0 * iv.sqrt(Iv(Fr(3, 20)))); SD_up = LO(iv.sqrt(Iv(Fr(17, 20))) * Iv(CA))
claim('the strain-deficit form with the junction 17/20 (Theorem 11):  eta <= 17/20: Gamma/(sigma J) >= %.5f/sqrt(l + 3.592);  eta >= 17/20: >= %.5f/sqrt(l + 3.532);'
      '  so Gamma/(sigma J) >= 0.0179/sqrt(l + 3.60) for all eta in [0, 1]   (now: 0.0138/sqrt(l + 3.80))' % (lo_(SD_lo), lo_(SD_up)),
      SD_lo >= Iv('0.0179') and SD_up >= Iv('0.0179') and B85['Cl'] <= Iv('3.60') and B85['Cu'] <= Iv('3.60'))
print('    the same junction 17/20 on smaller ranges:')
for sg in (Fr(1, 10 ** 8), Fr(6, 10 ** 10), Fr(1, 10 ** 10)):
    jl = best_J0(Fr(17, 20), sg); bl = beta_of(Fr(17, 20), sg, jl)[0]; cl, Cl = consts(Fr(17, 20), bl)
    ju = best_J0_upper(Fr(17, 20), sg); bu, _, _, cu, Cu = upper_branch(Fr(17, 20), sg, ju)
    cp = cl if cl.lo < cu.lo else cu
    JUN[(Fr(17, 20), sg)] = (bl, bu, cp)
    print('    sigma <= %-7.3g eta <= 17/20: beta <= %.5f, c >= %.5f;   eta >= 17/20: beta <= %.5f, c >= %.5f;   pair: c >= %.5f (C <= 3.60)' % (float(sg), up(bl), lo_(cl), up(bu), lo_(cu), lo_(cp)))
claim('junction 17/20:  sigma <= 1e-8: g_Q >= 0.0160/sqrt(l + 3.60);  sigma <= 6e-10: 0.0170;  sigma <= 1e-10: 0.0173',
      JUN[(Fr(17, 20), Fr(1, 10 ** 8))][2] >= Iv('0.0160') and JUN[(Fr(17, 20), Fr(6, 10 ** 10))][2] >= Iv('0.0170') and JUN[(Fr(17, 20), Fr(1, 10 ** 10))][2] >= Iv('0.0173'))

# ------------------------------------------------------------------------------------------------ Part 4
print('Part 4: the same with the strain-deficit bound of paper L (ln 20 in Lambda, C\' = 2.990), as Proposition 26 of paper N stands now')
MAIN = 20
r20 = {}
for em, sg in ((H, S0), (Fr(0), S41), (Fr(0), S0)):
    j = best_J0(em, sg); b = beta_of(em, sg, j)[0]; c, C = consts(em, b)
    r20[(em, sg)] = (b, c, C)
    print('    eta <= %-4s sigma <= %-8.3g J~_0 = %.3g:  beta <= %.5f,  g_Q >= %.5f/sqrt(l + %.4f)' % (str(em), float(sg), float(j), up(b), lo_(c), hi(C)))
s20 = sigma_max(Fr(0))
print('    eta = 0: beta <= 1/4 for sigma <= %.3g' % float(s20[0]))
claim('with ln 20: eta <= 1/2, sigma <= 2.3e-8: beta <= 0.0178, g_Q >= 0.0635/sqrt(l + 3.337);  eta = 0, sigma <= 4.1e-5: beta <= 0.1780, g >= 0.0751/sqrt(l + 2.990);  eta = 0: beta <= 1/4 up to 8.6e-5',
      r20[(H, S0)][0] <= Iv('0.0178') and r20[(H, S0)][1] >= Iv('0.0635') and r20[(H, S0)][2] <= Iv('3.337') and r20[(Fr(0), S41)][0] <= Iv('0.1780')
      and r20[(Fr(0), S41)][1] >= Iv('0.0751') and r20[(Fr(0), S41)][2] <= Iv('2.990') and s20[0] >= Fr('8.6e-5'))
MAIN = 10
print('ALL FT-A CONSTANT CLAIMS HOLD' if OK else 'SOME CLAIM FAILED')
sys.exit(0 if OK else 1)
