"""Stage FH: derived ratios (candidate L^p yardsticks) from the integrals of cutcore.observe."""
import numpy as np

TAU = 0.1
SQ2 = np.sqrt(2.0)
PAIRS = ((4 / 3, 4.0), (1.5, 3.0), (1.75, 7 / 3))     # Hoelder pairs (p, q), 1/p + 1/q = 1


def hlog(S, ms, tau=TAU):
    """S/(1-tau) ln(ms/(tau S)): the right side of paper L's (bT)."""
    return S / (1 - tau) * np.log(ms / (tau * S))


def derived(o, ps=(1.0, 4 / 3, 1.5, 5 / 3, 1.75, 2.0)):
    d = {}
    S, ms, Iz, A = o['Sp'], o['ms'], o['Iz'], o['A']
    rhs_bT = hlog(S, ms)
    rhs_W = Iz * (np.log(1 / (TAU * Iz)) / (1 - TAU) + 1)
    for p in ps:
        # L^p forms of (bT) and of Lemma 10, with the classical Hoelder shape  ms^{1-p/2} (rhs)^{p/2}
        d['bT_%g' % p] = o['sDp_%g' % p] / (ms ** (1 - p / 2) * rhs_bT ** (p / 2))
        d['W_%g' % p] = o['Wzz_%g' % p] / rhs_W ** (p / 2)
        d['Dpn_%g' % p] = o['Dp_%g' % p] ** (1 / p)
        d['Wzzn_%g' % p] = o['Wzz_%g' % p] ** (1 / p)
        d['Htn_%g' % p] = o['Ht_%g' % p] ** (1 / p)
    # the identity (IT) and the core inequality of paper L itself (squared form, tau = 0.1)
    d['IT_err'] = abs(o['lhsIT'] - o['rhsIT']) / max(abs(o['lhsIT']), 1e-12)
    d['core'] = o['lhsIT'] ** 2 / (8 * A * rhs_bT)
    # Hoelder version of the core:  |E[sin Dp st_w]| <= ||sin Dp||_p ||st_w||_q
    for p, q in PAIRS:
        if 'tw_%g' % q in o and 'sDp_%g' % p in o:
            d['coreH_%g' % p] = abs(o['rhsIT']) / (2 * SQ2 * o['sDp_%g' % p] ** (1 / p) * o['tw_%g' % q] ** (1 / q))
    for q in (3.0, 3.5, 4.0):
        if 't_%g' % q in o:
            d['Kq_%g' % q] = o['t_%g' % q]                       # E|st|^q
            d['twq_over_A_%g' % q] = o['tw_%g' % q] / A          # E|st_w|^q / A
    if 'N_Moyal' in o:
        d['r_R0'] = o['r_R0']
        d['N_over_Gamma'] = o['N_over_Gamma']
        d['N_over_sigGamma'] = abs(o['N_Moyal']) / (o['sigma'] * o['Gamma'])
        d['R_over_sig3'] = abs(o['Rprime']) / o['sigma'] ** 3
        d['g_Q'] = o['g_Q']
        if 'Nhat' in o:
            d['Nhat_over_sigGamma'] = o['Nhat'] / (o['sigma'] * o['Gamma'])     # two-point bound of the kick
            d['N_over_Nhat'] = abs(o['N_Moyal']) / o['Nhat'] if o['Nhat'] > 0 else 0.0
        for p, q in ((1.2, 6.0), (4 / 3, 4.0), (1.5, 3.0)):
            if 'Fr_%g' % p in o and 'dsb_%g' % q in o:
                rhs = o['dsb_%g' % q] ** (1 / q) * o['Fr_%g' % p] ** (1 / p) / o['sigma']
                d['NH_%g' % p] = abs(o['N_Moyal']) / rhs
                d['NHrhs_%g' % p] = rhs
        # E2 by Hoelder (the L^2 form |E2| <= sigma/2 sqrt(Sp) ||Wzz||_2 is infinite at the cut)
        for p, q in PAIRS:
            if 'tp_%g' % q in o:
                d['E2H_%g' % p] = abs(o['E2']) / (0.5 * o['sigma'] * o['tp_%g' % q] ** (1 / q) * o['Wzz_%g' % p] ** (1 / p))
    return d
