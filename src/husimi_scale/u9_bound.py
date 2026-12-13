"""U9: the explicit upper bound for the localized-ripple state (Theorem U below), written once for any number type.

The same function runs with floats/mpmath numbers (to compare the bound with the exact evaluator) and with two independent
interval arithmetics (u9_certificate.py), where its value at rho1 is an enclosure and the upper end is the certified constant.

State (0 < kappa, L0 < L, even n >= 2, 0 < rho <= rho1):
    Lam(rho)   = ln( kappa L0 / (8 sqrt2 rho) )                     (so e^-Lam = 8 sqrt2 rho/(kappa L0))
    sigma(rho) = sqrt( n beta Lam rho^(n+2) / (2 (1+kappa)) )       beta = c_{n+2} (n-1)!!/(n! 2^(n/2))   (increasing in rho when Lam >= 1)
    T = L0^2 + sigma^2,   a = rho^2 T/(rho^2+T) - sigma^2,   k = sqrt(Lam)/sigma,   r = (1/a - 1/L0^2)^(-1/2),
    mu = Z^-1 gamma_{L0^2}(z) gamma_{L0^2}(p) [1 + exp(-z^2/(2 r^2)) cos(k_z z + k_p p)],  k_z = (k/sqrt2)(1+sigma^2/a), k_p = (k/sqrt2)(1+sigma^2/L0^2).
Its blur is Z^-1 gamma_T(z) gamma_T(p) [1 + eps0 exp(-z^2/(2 rho^2)) cos(k (z+p)/sqrt2)] with
    eps0^2 = (1 - x^2 T/L0^2) e^-Lam exp(-(Lam/2)(sigma^2/a + sigma^2/L0^2)) <= e^-Lam,      x = sigma/rho.

Theorem U (proved in the report).  With F = beta rho^n/(2 sigma) + sigma (1+kappa)/(2 Lam rho^2) = ((n+2)/(2n)) (1+kappa) sigma/(Lam rho^2):
    Gamma/(sigma J) <= F (1 + eta),      J <= J_up,      Var(X_z) <= L^2,
and, by Theorem 20 of the paper with (delta_u, tau_W, J0 = J_up),   g <= (1 + delta_u) (1 + eta) F.
Every correction below is a non-decreasing function of the primitives
    x = sigma/rho,  y0 = rho/L0,  em = e^(-Lam/2),  Lam x^2,  Lam y0^2,  omega-terms,
each of which increases with rho on (0, rho1] when Lam(rho1) >= 1; so the values at rho1 bound the whole range.
The phase-average errors carry omega = exp(-k^2 T/4); we assert k^2 L0^2/4 >= 2400 + Lam, which gives omega <= omega/eps0 <= TINY = 1e-1000
and omega k^2 T <= 3e-500 on the whole range."""


def bound(O, P, rho1):
    """O: number operations (num, sqrt, exp, ln, lower, upper, tiny);  P: dict of exact parameters;  returns a dict of numbers of type O."""
    num, sqrt, exp, ln = O.num, O.sqrt, O.exp, O.ln
    pw = lambda a_, b_: exp(b_ * ln(a_))                        # a^b for a non-integer exponent
    n = P['n']; c = num(P['c_top']); phimax = num(P['phi_max']); M4 = num(P['M4']); G3 = num(P['G3'])
    L = O.pi() * num(P['L_over_pi']); L0 = L * num(P['theta']); kap = num(P['kappa']); tauW = num(P['tauW']); tau = num(P['tau'])
    rho = num(rho1)
    fact = 1; dfact = 1
    for i in range(2, n + 1): fact *= i
    for i in range(n - 1, 0, -2): dfact *= i
    beta0 = c / fact                                            # phi <= beta0 z^n (hypothesis H)
    beta = beta0 * dfact / num(2) ** (n // 2)                   # beta of Theorem 7 (n even)
    s2 = sqrt(num(2)); spi = sqrt(O.pi())
    Lam = ln(kap * L0 / (8 * s2 * rho))
    assert O.lower(Lam) >= 1, 'need Lam(rho1) >= 1 (monotonicity)'
    sig2 = n * beta * Lam * rho ** (n + 2) / (2 * (1 + kap)); sig = sqrt(sig2)
    x = sig / rho; y0 = rho / L0; tr = 1 + x * x * y0 * y0      # T/L0^2
    em2 = 8 * s2 * y0 / kap; em = sqrt(em2)                     # e^-Lam, e^(-Lam/2): upper bounds of eps0^2, eps0
    assert O.upper(em) < 1 and O.upper(x * x * tr) < 1
    den_a = 1 / (1 + y0 * y0) - x * x; assert O.lower(den_a) > 0
    expo = Lam / 2 * (x * x / den_a + x * x * y0 * y0)          # (Lam/2)(sigma^2/a + sigma^2/L0^2)
    one_m = 1 - x * x * tr
    kap_fac = sqrt(1 + y0 * y0 / 2) * exp(expo) / one_m          # kappa_ex <= kappa * kap_fac
    # omega-terms: k^2 T/4 >= Lam L0^2/(4 sigma^2) = Lam/(4 x^2 y0^2)
    kq = Lam * tr / (x * x * y0 * y0)                           # k^2 T
    expo_w = Lam / (4 * x * x * y0 * y0)                        # k^2 L0^2/4
    assert O.lower(expo_w - Lam) >= 2400, 'omega is not below 1e-1000'
    assert O.lower(Lam / (x * x)) >= 1                          # (k rho)^2 >= 1
    TINY = O.tiny()                                             # >= omega, omega0, omega/eps0-factor exp(-Lam(L0^2/(4 sigma^2) - 1/4))
    rt = sqrt(1 - em2)
    M1 = (1 + em) / ((1 - em) * rt)                             # l^1 norm of the Fourier coefficients of 1/(1 + eps cos theta)
    C_B = 2 * s2 * (1 + s2 * y0 + sqrt(y0 * y0 + 2) / spi + s2) + (num(1) / 2 + 2 * sqrt(y0 * y0 + 2) / spi + 2)
    C_N = (y0 + 1) ** 2 / 2 + 1 + s2 / spi + num(1) / 4 + phimax / 2 * ((1 + 1 / s2) + s2 / spi + 1 / (2 * spi) + 1 / s2 + num(1) / 2)
    e_B = M1 * C_B * TINY * exp(expo / 2) / sqrt(one_m)         # error of the denominator relative to (k^2/2) I0
    # omega K^2 = K^2 exp(-K^2/4) <= (8/e) exp(-K^2/8) <= 3 exp(-1200) <= 3 sqrt(TINY)   (K^2 = k^2 T >= 4 * 2400, t e^(-t/8) <= 8/e)
    e_N = M1 * C_N * 3 * sqrt(TINY)                             # error of the numerator relative to 2/T
    s0 = 2 / (1 + rt); c0 = 2 / (rt * (1 + rt))                 # phase averages: 2<sin^2/(1+eps cos)>, 2<cos^2/(1+eps cos)> at eps = em
    edge = (c0 + kap * kap_fac * (1 + e_N)) / (1 + kap)
    one_eta = O.max(s0, edge) / (1 - e_B)                       # 1 + eta
    # information of the state
    J_up = (2 * x * x * y0 * y0 * (1 + e_N) + 8 * y0 * y0 / kap * (x * x * c0 / 4 + Lam / 2 * (s0 + e_B))) / (1 - TINY)
    assert O.upper(J_up) < num(1) / 2 and O.upper(2 * tauW * exp(tauW)) < 1
    # Theorem 20 of the paper with J0 = J_up: smallest delta with  a/delta + b <= delta nu
    nu = 2 - phimax / 2; J0 = J_up
    al0 = (1 - 2 * J0) / (2 * L * L); LW = ln(1 / (tauW * J0)) / (1 - tauW) + 1; Xi2 = J0 * LW
    a_ = Xi2 * M4 / (4 * al0); b_ = sqrt(Xi2) * G3 / (2 * sqrt(al0)) + sqrt(num(15)) / 6 * M4 * sqrt(J0) / al0
    delta_T20 = (b_ + sqrt(b_ * b_ + 4 * nu * a_)) / (2 * nu)
    # direct route (Lemma 21, first claim, and Lemma 12; no threshold):  |E2| <= sigma sqrt(M4 e3 Gamma h_W(I_z)/2),  |R'| <= (sqrt15/6) M4 sigma^2 sqrt(J),
    # with the lower bound  Gamma >= 2A >= (2 sigma^2/T) (1 + d_low/kappa - e_N)/(1 + TINY)  of this state
    e3 = O.max(num(2), phimax / nu)
    d_low = one_m * exp(-expo) / sqrt((1 + y0 * y0 / 2) ** 3)
    G_low = 2 * (1 + d_low / kap - e_N) / (1 + TINY)             # Gamma T/sigma^2 >= G_low
    assert O.lower(G_low) > 0 and O.upper(e_B) < 1
    T_up = L0 * L0 * tr
    delta_dir = sqrt(M4 * e3 * Xi2 * T_up / (2 * G_low)) + sqrt(num(15)) / 6 * M4 * sqrt(J0) * T_up / G_low
    delta_u = O.min(delta_T20, delta_dir)
    # (C2): Var(X_z) <= L0^2 (1+omega0)/(1-omega0) <= L^2
    assert O.upper(num(P['theta']) ** 2 * (1 + TINY) / (1 - TINY)) <= 1
    # the law in sigma
    q = num(n) / (n + 2); p_exp = num(n - 2) / (n + 2)
    Kk = num(n + 2) / (2 * n) * pw(n * beta / 2, num(2) / (n + 2)) * pw(1 + kap, q)          # F = Kk sigma^p / Lam^q
    C3 = -(num(n + 2) / 2) * ln(kap * L0 / (8 * s2)) - ln(n * beta * Lam / (2 * (1 + kap))) / 2   # Lam_*(sigma) >= (2/(n+2)) (ln(1/sigma) - C3)
    ell1 = -ln(sig)
    assert O.lower(ell1 - C3) > 0
    C_up = (1 + delta_u) * one_eta * Kk * pw(num(n + 2) / 2, q)                                # g <= C_up sigma^p/(ln(1/sigma) - C3)^q
    K1 = ln(2 * (L * L + sig2) / tau)
    assert O.upper(-C3) < O.lower(K1 / 2)                       # then (ell - C3)/(ell + K1/2) increases with ell
    cLam = (1 - tau) / (n + 2) * (ell1 - C3) / (ell1 + K1 / 2)  # Lam_*(sigma) >= cLam * Lambda_paper(sigma) on (0, sigma1]
    C_paper = (1 + delta_u) * one_eta * Kk / pw(cLam, q)          # g <= C_paper sigma^p / Lambda_paper(sigma)^q
    Cp = num(P['Cp'])                                           # the C' of the paper's lower bound (2.643)
    assert O.upper(-C3) < O.lower(Cp)                           # then (ell + Cp)/(ell - C3) decreases with ell
    C_same = C_up * pw((ell1 + Cp) / (ell1 - C3), q)            # g <= C_same sigma^p / (ln(1/sigma) + C')^q
    asym = num(n + 2) / (2 * n) * pw(n * beta / 2, num(2) / (n + 2)) * pw(num(n + 2) / 2, q)   # limsup constant
    F1 = num(n + 2) / (2 * n) * (1 + kap) * sig / (Lam * rho * rho)
    qn = num(n) / (n + 2) * pw(num(2) / (n + 2), num(2) / n)
    asym_low = pw(nu / (64 * qn), q) * pw(c / (2 * fact), num(2) / (n + 2))      # Theorem 9 of the paper
    return dict(Lam=Lam, sigma=sig, x=x, y0=y0, em=em, kap_fac=kap_fac, s0=s0, c0=c0, e_B=e_B, e_N=e_N, one_eta=one_eta, J_up=J_up, delta_u=delta_u,
                Kk=Kk, C3=C3, C_up=C_up, cLam=cLam, C_paper=C_paper, C_same=C_same, Cp=Cp, asym=asym, F=F1, g_bound=(1 + delta_u) * one_eta * F1, A_coef=(1 + delta_u) * one_eta * Kk, asym_low=asym_low, asym_ratio=asym / asym_low,
                beta=beta, nu=nu, L0=L0, p=p_exp, q=q, LW=LW, delta_T20=delta_T20, delta_dir=delta_dir, G_low=G_low)
