"""Stage FI: the exact pieces of the gap at the cut (sigma^2 = hbar/2) and the constants of the expansion
    sigma J g_Q = Gamma + c_A * calA + c_B * calB + Rest,
    calA = E[st_p sin Y_z (W_zz - W_pp)],  calB = E[st_p sin Y_z (1 + W_zz + W_pp)],   E_2 = (sigma/4)(calA + calB),
with t = sigma/2 and
    K20 = e^{-t^2} t^3 int_0^1 [e^{-t^2 u^2}(2 + 2u^2) - 2] du,   K11 = e^{-t^2} t^3 int_0^1 [e^{-t^2 u^2}(2 - 2u^2) - 2] du,
    K10 = 2 t e^{-t^2} (int_0^t e^{-s^2} ds - t),
    c_A = sigma/4 + K20/sigma^2,  c_B = sigma/4 + K11/sigma^2."""
import numpy as np
from scipy.integrate import quad
import cutcore as C

SQ2 = np.sqrt(2.0)


def Kconst(sig):
    t = sig / 2
    K20 = np.exp(-t * t) * t ** 3 * quad(lambda u: np.exp(-t * t * u * u) * (2 + 2 * u * u) - 2, 0, 1)[0]
    K11 = np.exp(-t * t) * t ** 3 * quad(lambda u: np.exp(-t * t * u * u) * (2 - 2 * u * u) - 2, 0, 1)[0]
    K10 = 2 * t * np.exp(-t * t) * (quad(lambda s: np.exp(-s * s), 0, t)[0] - t)
    return dict(K20=K20, K11=K11, K10=K10, cA=sig / 4 + K20 / sig ** 2, cB=sig / 4 + K11 / sig ** 2)


def extra_fields(sig):
    s2 = sig * sig

    def extra(Z, P, rho, sz, sp, hzz, hzp, hpp):
        tz, tp = sig * sz, sig * sp
        tw = (tz - tp) / SQ2
        n2 = tz ** 2 + tp ** 2
        Wzz = s2 * (hzz + sz ** 2); Wpp = s2 * (hpp + sp ** 2)
        V = 1 + s2 * (hzz + hpp)
        sn, cs = np.sin(Z), np.cos(Z)
        return dict(cos=rho * cs, phi0=rho * (1 - cs), sin2=rho * sn ** 2, cos2z=rho * np.cos(2 * Z),
                    cos_n2=rho * cs * n2, phi0_n2=rho * (1 - cs) * n2, sin2_n2=rho * sn ** 2 * n2, phi0_tw2=rho * (1 - cs) * tw ** 2,
                    calA=rho * tp * sn * (Wzz - Wpp), calB=rho * tp * sn * (1 + Wzz + Wpp),
                    cubic=rho * sn * n2 * tp, cos_zp=rho * cs * tz * tp, sinVp=rho * sn * V * tp,
                    V=rho * V, cosV=rho * cs * V, phi0V=rho * (1 - cs) * V, sin2V=rho * sn ** 2 * V, Vn2=rho * V * n2)
    return extra


def measure(st, h=None, fine=16):
    sig = np.sqrt(st.hb / 2)
    o = C.observe(st, h=h or sig / fine, ps=(1.5,), qs=(3.0,), extra=extra_fields(sig))
    K = Kconst(sig)
    o.update(K)
    o['x'] = o['phi0']
    o['Rest'] = o['sJg_Q'] - o['Gamma'] - K['cA'] * o['calA'] - K['cB'] * o['calB']
    o['N_lead'] = -2 * K['K10'] / sig ** 2 * o['cos_zp'] + K['K20'] / sig ** 2 * o['calA'] + K['K11'] / sig ** 2 * o['calB']
    o['R_lead'] = (1 - np.exp(-sig ** 2 / 4)) * (o['cos_zp'] - o['E2'])
    return o
