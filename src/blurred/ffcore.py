"""ffcore.py -- stage FF (route A, eta = hbar/(2 sigma^2) < 1): the quantities of the quantum expansion and their bounds.

Notation: kappa = 1/(1-eta), sigma~^2 = sigma^2 - hbar/2 = sigma^2/kappa, eps = hbar kappa/4, a = sigma sqrt(kappa),
theta0 = hbar/(2 sigma~).  Q = W * N(hbar/2) >= 0 (Husimi), varrho = Q * N(sigma~^2).
Genuine joint law: X_Q ~ Q, Y = X_Q + sigma~ Z~.

Identity (star):   sigma J g_Q = (3A+B)/2 - e^eps E[ sbar_p(Y) sin(Y_z - a Z~_z) ],
                   sbar_p(y) = (ln varrho(y + hbar/2 e_p) - ln varrho(y - hbar/2 e_p)) / hbar.
Everything here is computed from W on the grid of qgap.Observer; the Q-representation is computed independently
(from Q with the complex-shifted Gaussian kernel) and compared.
"""
import numpy as np
import qgap as Q

SQ2 = np.sqrt(2.0)
TAU = 0.1


def params(sig, hb):
    eta = hb / (2 * sig ** 2)
    kap = 1.0 / (1.0 - eta)
    st2 = sig ** 2 / kap
    return dict(eta=eta, kappa=kap, st2=st2, st=np.sqrt(st2), eps=hb * kap / 4, a=sig * np.sqrt(kap),
                th0=hb / (2 * np.sqrt(st2)))


def omega(th):
    return np.sqrt(np.exp(th ** 2) * (1 + th ** 2) - 1)


def C_R(eta, sig):
    """Taylor form of the bound on R'_W:  |R'_W| <= C_R sigma^2 sqrt(J);  C_R -> sqrt(15)/6 as eta -> 0."""
    kap = 1 / (1 - eta)
    eps = eta * kap * sig ** 2 / 2
    return np.exp(eps) * (np.sqrt(15) / 6 * kap ** 1.5 + (kap - 1) * (SQ2 / 4 + kap * sig / (2 * SQ2)))


def G_bound(Sp, kap, th, a):
    return np.sqrt(Sp / kap) + omega(th) + a * np.exp(th ** 2 / 2) * np.sqrt(1 + th ** 2)


def h_tau(x, tau=TAU):
    return x * np.log(1 / (tau * x)) if x > 0 else 0.0


def gl_nodes(n=6):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1), 0.5 * w          # on [0, 1]


def ff_terms(O, tau=TAU, floor=1e-13, nt=6, full=True):
    """All FF quantities for an Observer (Wigner function on a grid).  The Q-representation is cross-checked."""
    g, sig, hb = O.g, O.sigma, O.hbar
    rho = g.blur(O.W, sig ** 2)
    F = g.blur(np.sin(g.Z) * O.W, sig ** 2)                               # (sin z W) * N_sigma = varrho m_W
    P = params(sig, hb)
    Qh = g.blur(O.W, hb / 2)                                               # Husimi function
    conv = np.fft.ifft2(g.fft(Qh) * np.exp(-0.5 * P['st2'] * ((g.KZ + P['kappa']) ** 2 + g.KP ** 2)))
    F_Q = np.exp(P['eps']) * np.imag(np.exp(1j * g.Z) * conv)              # e^eps int Q N_st sin(y_z - kappa (y_z - x_z))
    out = ff_from_fields(g, rho, F, sig, hb, tau, floor, nt, full)
    out['qrep_err'] = float(np.abs(F - F_Q).max() / np.abs(F).max())
    # deliberately wrong versions of the Q-representation (power check P4): relative error of F
    conv1 = np.fft.ifft2(g.fft(Qh) * np.exp(-0.5 * P['st2'] * ((g.KZ + 1.0) ** 2 + g.KP ** 2)))
    out['wrong_noexp'] = float(np.abs(F - F_Q * np.exp(-P['eps'])).max() / np.abs(F).max())          # e^eps dropped
    out['wrong_kappa1'] = float(np.abs(F - np.exp(P['eps']) * np.imag(np.exp(1j * g.Z) * conv1)).max() / np.abs(F).max())   # kappa -> 1 in the sine
    out['wrong_nobox'] = abs(out['sJg_Q'] - out['sJg_W'])                                             # kick dropped (= |N_Moyal|)
    return out


def ff_from_fields(g, rho, F, sig, hb, tau=TAU, floor=1e-13, nt=6, full=True):
    """Same from the two fields varrho and F = (sin z W) * N_sigma on the grid (enough for every quantity)."""
    P = params(sig, hb)
    kap, st2, st, eps, a, th0, eta = P['kappa'], P['st2'], P['st'], P['eps'], P['a'], P['th0'], P['eta']
    yz = g.Z
    rmax = rho.max()
    mask = rho > floor * rmax
    safe = np.where(mask, rho, 1.0)
    E = lambda F_: g.integ(np.where(mask, rho * F_, 0.0))
    sz = np.where(mask, g.dzf(rho) / safe, 0.0)
    sp = np.where(mask, g.dpf(rho) / safe, 0.0)
    A = sig ** 2 * E(0.5 * (sz - sp) ** 2)
    B = sig ** 2 * E(0.5 * (sz + sp) ** 2)
    J = A + B
    Ip = sig ** 2 * E(sp ** 2)
    Iz = sig ** 2 * E(sz ** 2)
    phi0 = 1 - np.cos(yz)
    stw2, stv2 = 0.5 * sig ** 2 * (sz - sp) ** 2, 0.5 * sig ** 2 * (sz + sp) ** 2
    Gam = 2 * E(stw2 * (1 - 0.25 * phi0)) + 0.5 * E(stv2 * phi0)
    N0 = 0.5 * E(stv2 * phi0)
    Sp = sig ** 2 * E(np.sin(yz) ** 2 * sp ** 2)
    rzz = np.where(mask, g.dzf(g.dzf(rho)) / safe, 0.0)
    rpp = np.where(mask, g.dpf(g.dpf(rho)) / safe, 0.0)
    Wzz = sig ** 2 * rzz
    Xi2 = E(Wzz ** 2)
    E2 = 0.5 * sig ** 2 * E(sp * np.sin(yz) * Wzz)
    C1 = sig ** 2 * E(sp * sz * np.cos(yz))
    post_max = float(np.abs(F[mask] / rho[mask])[rho[mask] > 1e-8 * rmax].max())

    # finite-difference score (the kick)
    rp_, rm_ = g.shift_p(rho, hb / 2), g.shift_p(rho, -hb / 2)
    m3 = mask & (rp_ > floor * rmax) & (rm_ > floor * rmax)
    sbar = np.where(m3, (np.log(np.where(m3, rp_, 1.0)) - np.log(np.where(m3, rm_, 1.0))) / hb, 0.0)
    sJg_W = 1.5 * A + 0.5 * B - g.integ(np.where(mask, sp * F, 0.0))
    sJg_star = 1.5 * A + 0.5 * B - g.integ(np.where(m3, sbar * F, 0.0))
    Rp = sJg_W - Gam - E2
    Nm = -g.integ(np.where(m3, (sbar - sp) * F, 0.0))

    out = dict(P)
    out.update(A=A, B=B, J=J, Ip=Ip, Iz=Iz, Gamma=Gam, N0=N0, Sp=Sp, Xi2=Xi2, E2=E2, C1=C1, sJg_W=sJg_W, sJg_Q=sJg_star,
               Rprime=Rp, N_Moyal=Nm, post_max=post_max, post_bound=float(np.exp(eps)),
               g_Q=sJg_star / (sig * J), ratio=(E2 + Rp + Nm) / Gam, J_over_max=J * (1 + eta) / 2)
    # --- conjecture R ---------------------------------------------------------------------------
    out['r_R'] = abs(Rp) / (sig ** 2 * np.sqrt(J))                       # vs 0.6455 (naive) and C_R(eta, sigma)
    out['C_R'] = C_R(eta, sig)
    wick_rhs = sig ** 2 * (np.exp(eps) * kap ** 1.5 * np.sqrt(Ip) / np.sqrt(6) + J / 4 + abs(E2) / 2)
    out['r_Rw'] = abs(Rp) / wick_rhs
    Tr = Rp - (1 - np.exp(-sig ** 2 / 2)) * (C1 - E2)                    # the Wick remainder alone
    out['T_wick'] = Tr
    out['r_Tw'] = abs(Tr) / (np.exp(eps) * kap ** 1.5 * sig ** 2 * np.sqrt(Ip) / np.sqrt(6))
    # Lemma H directly: the conditional mean of the Wick remainder, rem(y) = E[Im(e^{iY_z} r_3(Z~_z)) | y], in L^2(varrho)
    rem = np.where(mask, np.exp(sig ** 2 / 2) * F / safe - np.sin(yz) - sig ** 2 * sz * np.cos(yz) + 0.5 * sig ** 2 * Wzz * np.sin(yz), 0.0)
    out['r_H'] = float(np.sqrt(E(rem ** 2)) / np.sqrt(np.exp(a ** 2) - 1 - a ** 2 - a ** 4 / 2))
    # the general lower bound  sigma J g_Q >= Gamma - c1 sigma sqrt(Gamma) - c2 sigma^2  (outer region of the theorem)
    c1 = SQ2 * kap * (1 + sig ** 2 / 2) + np.exp(eps) * eta ** 2 * kap * 2 / 3
    c2 = np.exp(eps) * kap ** 1.5 / np.sqrt(6) + 0.5 + np.exp(eps) * eta ** 2 * kap ** 1.5 / 3 * (omega(th0) + a * np.exp(th0 ** 2 / 2) * np.sqrt(1 + th0 ** 2)) / sig
    out['outer_rhs'] = c1 * sig * np.sqrt(Gam) + c2 * sig ** 2
    out['r_out'] = (Gam - sJg_star) / out['outer_rhs']
    out['r_tot'] = -(E2 + Rp + Nm) / Gam
    if not full:
        return out
    # --- the kick ---------------------------------------------------------------------------------
    h = np.where(mask, st2 * (rpp - sp ** 2), 0.0)                       # sigma~^2 d_p^2 ln varrho = Var(Z~_p|y) - 1
    h2 = E(h ** 2)
    Ipt = Ip / kap
    out['h2'] = h2
    out['r_h'] = h2 * (1 - tau) / h_tau(Ipt, tau) if Ipt < 1 / (np.e * tau) else np.nan
    out['r_h_nolog'] = h2 / Ipt
    # FE's candidate for N3: sigma~^3 E|d_p^3 ln varrho| <= C (ln 1/(tau I~_p))^{3/2} sqrt(I~_p)
    # d_p^3 ln rho = rho_ppp/rho - 3 (rho_pp/rho) s_p + 2 s_p^3, each derivative taken on the smooth varrho itself
    rppp = np.where(mask, g.dpf(g.dpf(g.dpf(rho))) / safe, 0.0)
    d3 = st ** 3 * (rppp - 3 * rpp * sp + 2 * sp ** 3)
    E3 = E(np.abs(d3))
    out['E_d3'] = E3
    out['r_N3'] = E3 / (np.log(1 / (tau * Ipt)) ** 1.5 * np.sqrt(Ipt)) if 0 < Ipt < 1 / tau else np.nan
    if full == 'noG':
        return out
    dF = g.dpf(F)
    xs, ws = gl_nodes(nt)
    Kint, G2max, G2_0 = 0.0, 0.0, None
    for sgn in (1.0, -1.0):
        for x, w in zip(xs, ws):
            t = sgn * x * hb / 2
            Kt = (hb / 2 - abs(t)) ** 2 / (2 * hb)
            dFs = g.shift_p(dF, -t)
            Kint += w * (hb / 2) * Kt * g.integ(np.where(mask, dFs * h, 0.0))
            G2 = st2 * np.exp(-2 * eps) * g.integ(np.where(mask, dFs ** 2 / safe, 0.0))
            G2max = max(G2max, G2)
    # at the end points t = +-hbar/2 (largest tilt)
    for t in (hb / 2, -hb / 2, 0.0):
        dFs = g.shift_p(dF, -t)
        G2 = st2 * np.exp(-2 * eps) * g.integ(np.where(mask, dFs ** 2 / safe, 0.0))
        G2max = max(G2max, G2)
        if t == 0.0:
            G2_0 = G2
    Nm_formula = Kint / st2                                              # = -e^eps st^-3 int K(t) E[G_t h] dt
    out['N_Moyal_formula'] = Nm_formula
    out['nm_formula_err'] = abs(Nm_formula - Nm) / max(abs(Nm), 1e-300)
    Gb = G_bound(Sp, kap, th0, a)
    out['G_norm'] = np.sqrt(G2max)
    out['r_G'] = np.sqrt(G2max) / Gb
    out['r_G_noa'] = np.sqrt(G2_0) / np.sqrt(Sp / kap) if Sp > 0 else np.nan     # false version: drop omega and a
    N_rhs = np.exp(eps) * eta ** 2 * kap ** 1.5 * sig / 6 * np.sqrt(h2) * Gb
    out['N_rhs'] = N_rhs
    out['r_N'] = abs(Nm) / N_rhs if N_rhs > 0 else 0.0
    # with the bound (h) inserted for ||h||_2 (the form used in the theorem)
    hb_ = np.sqrt(min(4.0, h_tau(Ipt, tau) / (1 - tau))) if Ipt < 1 / (np.e * tau) else 2.0
    out['r_N_thm'] = abs(Nm) / (np.exp(eps) * eta ** 2 * kap ** 1.5 * sig / 6 * hb_ * Gb)
    return out
