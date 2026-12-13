"""checks_ff.py -- stage FF: verify the identities and the bounds of the quantum expansion on the FE families A-E."""
import numpy as np
import qgap as Q, families as F, ffcore as C

BOUND_KEYS = ('r_R_over_CR', 'r_Rw', 'r_Tw', 'r_H', 'r_h', 'r_G', 'r_N', 'r_N_thm', 'r_out', 'post_ratio')


def run(hb, sig, states=None, grid_kw=None, flux_check=True):
    rows = []
    for st in (states or F.all_families(hb, sig)):
        G = F.auto_grid(st, hb, sig, **(grid_kw or {}))
        O = Q.Observer(G, st.W(G), sig, hb)
        t = C.ff_terms(O)
        t['name'], t['family'], t['pure'], t['n'] = st.name, st.family, st.pure, (G.n1, G.n2)
        if flux_check:                       # sigma J g_Q from the Moyal flux (FE engine) against the identity (star)
            O.form = 'score'
            t['star_err'] = abs(t['sJg_Q'] - O.J * (1 - O.R('top', True)))
        t['r_R_over_CR'] = t['r_R'] / t['C_R']
        t['post_ratio'] = t['post_max'] / t['post_bound']
        rows.append({k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in t.items()})
    return rows


def summarize(rows):
    s = dict(n=len(rows), hbar=rows[0]['eta'] * 0 + None if False else None)
    s = dict(n=len(rows), eta=rows[0]['eta'], kappa=rows[0]['kappa'], C_R=rows[0]['C_R'])
    for k in ('qrep_err', 'star_err'):
        s[k] = max(r[k] for r in rows)
    nm = [r for r in rows if abs(r['N_Moyal']) > 1e-9]
    s['nm_formula_err'] = max(r['nm_formula_err'] for r in nm) if nm else 0.0
    for k in BOUND_KEYS + ('r_R', 'r_N3', 'r_h_nolog', 'r_G_noa', 'r_tot'):
        v = [(r[k], r['name']) for r in rows if r.get(k) is not None and np.isfinite(r[k])]
        s[k] = max(v) if v else (np.nan, '-')
    for k in ('wrong_noexp', 'wrong_kappa1'):
        s[k] = min(r[k] for r in rows)
    s['wrong_nobox'] = (sum(r['wrong_nobox'] > 1e-8 for r in rows), max(r['wrong_nobox'] for r in rows))
    s['violations'] = [(k, r['name'], r[k]) for r in rows for k in BOUND_KEYS if np.isfinite(r[k]) and r[k] > 1 + 1e-9]
    return s
