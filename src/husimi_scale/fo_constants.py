"""Stage FO, section 1: the constants of the J-split assembly (no theorem O), in interval arithmetic.
Reuses the certified functions of stage FN (fn_constants.py, unchanged copy; its own claims are re-checked when it is loaded).

  inside  (J <= J0):  |sigma J g_Q - Gamma| <= b(J0, sigma0) Gamma                      (inside theorem; b as in FN)
  outside (J > J0):   |sigma J g_Q - Gamma| <= beta_out(J0, sigma0) Gamma,
        beta_out(J, sigma) = sqrt(5 sigma/(2 m(sigma))) Xi(J)/sqrt(J) + (sigma/m(sigma)) (5J/12 + r_3(J, sigma) + R_4(sigma))/J,
        m(sigma) = c_a/sqrt(ln(1/sigma) + C_a),  c_a = 0.0195,  C_a = 3.45        (main-term theorem, sigma <= 2.3e-8, (H2))
  beta = max(b, beta_out);  g_Q >= (1 - beta) c_a / sqrt(ln(1/sigma) + C_a).
usage: python3 fo_constants.py"""
import sys, io, contextlib
from fractions import Fraction as Fr

OK = True
buf = io.StringIO()
src = open('fn_constants.py').read().replace('sys.exit(0 if OK else 1)', '')
g = {'__name__': 'fn_constants'}
with contextlib.redirect_stdout(buf):
    exec(compile(src, 'fn_constants.py', 'exec'), g)
fn_ok = g['OK']
print('FN constants re-checked on loading: %s' % ('all claims hold' if fn_ok else 'FAILED'))
OK &= fn_ok
iv, Iv = g['iv'], g['Iv']
rel, R4, bracket, hi, lo_, UP, LO = g['rel'], g['R4'], g['bracket'], g['hi'], g['lo_'], g['UP'], g['LO']
CA, CCA = g['CA'], g['CCA']


def claim(text, cond):
    global OK
    OK &= bool(cond)
    print('    [%s] %s' % ('ok' if cond else 'FAILED', text))


def sigma_over_m(sig):
    """upper bound of sigma / m(sigma) = sigma sqrt(ln(1/sigma) + C_a)/c_a"""
    return UP(Iv(sig) * iv.sqrt(iv.ln(Iv(1) / Iv(sig)) + Iv(CCA)) / Iv(CA))


def beta_out(J0, sig):
    r = rel(J0, sig)
    sm = sigma_over_m(sig)
    t1 = UP(iv.sqrt(Iv(Fr(5, 2)) * sm) * r['Xi'] / iv.sqrt(Iv(J0)))
    t2 = UP(sm * (Iv(Fr(5, 12)) * Iv(J0) + r['r3'] + R4(sig)) / Iv(J0))
    return UP(t1 + t2), t1, t2


print('J-split assembly at the cut (sigma^2 = hbar/2), all density operators with (H2)')
RES = {}
for sig, J0 in ((Fr(23, 10 ** 9), Fr(5, 10 ** 7)), (Fr(1, 10 ** 8), Fr(224, 10 ** 9)), (Fr(1, 10 ** 10), Fr(25, 10 ** 10)), (Fr(1, 10 ** 12), Fr(4, 10 ** 11))):
    b_in = bracket(J0, sig)[0]
    bo, t1, t2 = beta_out(J0, sig)
    beta = b_in if b_in.hi > bo.hi else bo
    c = LO(Iv(CA) * (1 - beta))
    RES[sig] = (J0, b_in, bo, beta, c)
    print('    sigma <= %-8g J0 = %.3e:  inside b <= %.5f;  outside beta_out <= %.5f (= %.5f + %.5f);  beta <= %.5f;  g_Q >= %.6f / sqrt(l + 3.45)' % (
        float(sig), float(J0), hi(b_in), hi(bo), hi(t1), hi(t2), hi(beta), lo_(c)))
S0 = Fr(23, 10 ** 9)
claim('sigma <= 2.3e-8:  |sigma J g_Q - Gamma| <= 0.115 Gamma for every density operator with (H2);  g_Q >= 0.0172/sqrt(l + 3.45)',
      RES[S0][3] <= Iv('0.115') and RES[S0][4] >= Iv('0.0172'))
claim('sigma <= 1e-8:  beta <= 0.093;  g_Q >= 0.0176/sqrt(l + 3.45)', RES[Fr(1, 10 ** 8)][3] <= Iv('0.093') and RES[Fr(1, 10 ** 8)][4] >= Iv('0.0176'))
claim('the bracket shrinks with sigma:  beta(1e-10) <= 0.030,  beta(1e-12) <= 0.014', RES[Fr(1, 10 ** 10)][3] <= Iv('0.030') and RES[Fr(1, 10 ** 12)][3] <= Iv('0.014'))
claim('sigma/m(sigma) is increasing on (0, 1/e): d/dsigma [sigma^2 (l + C_a)] = sigma (2 l + 2 C_a - 1) > 0', 2 * CCA - 1 > 0)
claim('the new constant improves the previous one (0.0095 at sigma <= 2.3e-8) by a factor >= 1.8', RES[S0][4] >= Iv('0.0095') * Iv('1.8'))
print('ALL FO CONSTANT CLAIMS HOLD' if OK else 'SOME CLAIM FAILED')
sys.exit(0 if OK else 1)
