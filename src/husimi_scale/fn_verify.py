"""Stage FN: line-by-line numerical check of FM's proof, with new code (no FM code is imported).

 E0  the formula B_jl = sum_k k! C(j,k) C(l,k) d^{j-k} dbar^{l-k} q, exactly (rational polynomial algebra) on coherent states,
     where Psi_j = (conj(beta) - conj(alpha))^j Psi; by linearity in rho this proves it for every state.
 E1  FI's theorem D re-derived (FN section 1.6): the n-th terms of the flux and of the kick, n = 0..3, against the quantities built
     from W directly:  X = (sin z W)*g,  D = int_0^t delta_u^2 X du,  int s_p X,  int (sbar_p - s_p) X.
       n = 0: both 0 (E[sin z s_p] = 0)
       n = 1: (3A+B)/2 - flux_1 - kick_1 = Gamma + [(1 - e^{-t^2}) - 2 K_10/sigma^2] E[cos z s_z s_p]
       n = 2: -(flux_2 + kick_2) = c_A calA + c_B calB
       n = 3: |flux_3| <= sigma^2 U_3/8,  |kick_3| <= sigma^2 K_3/16 with the state's own sup|Y_jl|, and term by term
              |int ImG Im[w B_jl]| <= (|Y_jl[w]| + |Y_lj[conj w]|)/2
     power checks: wrong phase (-i)^n, wrong kick polynomial, dropped e^{-t^2}
 L   lemmas A (log formula), B (two identities), C (n = 2 bounds), D (lemma 6 recursions, each sub-bound), theorem Z' (zeta <= psi(J))
 I   theorem I's three facts: (i) sqrt S_p <= sqrt2 sqrt N0 + sqrt(A/2), (ii) Gamma >= A + N0, (iii) A >= sigma^2 / (2 (Var z + sigma^2))
 R   theorem R (psi form and own-zeta form);  power check: right side / 100
usage: python3 fn_verify.py [--quick]"""
import sys, time, numpy as np
from math import pi, sqrt, factorial, comb
from types import SimpleNamespace
from flgrid import Box, W_gauss, W_fock, W_superpos, cov_squeezed, cov_thermal
import fnlib as m

quick = '--quick' in sys.argv
t0 = time.time()
NCHK = [0, 0]
MX = {}


def chk(name, cond, text=''):
    NCHK[0] += 1
    if not cond:
        NCHK[1] += 1
        print('      FAIL  %s  %s' % (name, text), flush=True)
    return cond


def upd(k, v):
    MX[k] = max(MX.get(k, -1e300), v)


# ================================================================================================ E0
print('E0  B_jl formula on coherent states, exact (polynomials in a = conj(beta - alpha), b = beta - alpha, times q)')
from fractions import Fraction as Fr


def d_op(P):        # d(a^m b^n q) = -n a^m b^{n-1} q + a^{m+1} b^n q      (d a = 0, d b = -1, d q = a q)
    out = {}
    for (mm, nn), c in P.items():
        if nn:
            out[(mm, nn - 1)] = out.get((mm, nn - 1), 0) - nn * c
        out[(mm + 1, nn)] = out.get((mm + 1, nn), 0) + c
    return out


def db_op(P):       # dbar(a^m b^n q) = -m a^{m-1} b^n q + a^m b^{n+1} q   (dbar a = -1, dbar b = 0, dbar q = b q)
    out = {}
    for (mm, nn), c in P.items():
        if mm:
            out[(mm - 1, nn)] = out.get((mm - 1, nn), 0) - mm * c
        out[(mm, nn + 1)] = out.get((mm, nn + 1), 0) + c
    return out


ok0 = True
for j in range(7):
    for l in range(7):
        tot = {}
        for k in range(min(j, l) + 1):
            P = {(0, 0): Fr(1)}
            for _ in range(l - k):
                P = db_op(P)
            for _ in range(j - k):
                P = d_op(P)
            for key, c in P.items():
                tot[key] = tot.get(key, 0) + factorial(k) * comb(j, k) * comb(l, k) * c
        tot = {kk: c for kk, c in tot.items() if c != 0}
        ok0 &= tot == {(j, l): 1}
chk('E0 B_jl formula exact for j, l <= 6', ok0)
print('   sum_k k! C(j,k) C(l,k) d^{j-k} dbar^{l-k} q = a^j b^l q = conj(Psi_l) Psi_j for all j, l <= 6: %s' % ('exact' if ok0 else 'FAILED'))
# power: without the k! factor the formula fails
P = {(0, 0): Fr(1)}; P = d_op(db_op(P)); bad = dict(P); bad[(0, 0)] = bad.get((0, 0), 0) + 1 * 1       # k! C C with k! -> 1 is the same for (1,1);
P2 = {}
for k in range(3):
    Q = {(0, 0): Fr(1)}
    for _ in range(2 - k):
        Q = db_op(Q)
    for _ in range(2 - k):
        Q = d_op(Q)
    for key, c in Q.items():
        P2[key] = P2.get(key, 0) + comb(2, k) * comb(2, k) * c        # k! dropped
P2 = {kk: c for kk, c in P2.items() if c != 0}
chk('E0 power check: dropping k! breaks (2,2)', P2 != {(2, 2): 1})


# ================================================================================================ states
def sq_fock(bx, n, c, r, th):
    """Wigner of the squeezed, displaced Fock state S(r, th) D|n>: W_fock evaluated at the symplectically transformed point"""
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    M = R @ np.diag([np.exp(r), np.exp(-r)]) @ R.T                  # inverse of the squeezing (variances e^{-2r}, e^{2r} along the rotated axes)
    dx = bx.X - c.real; dy = bx.Y - c.imag
    xs = M[0, 0] * dx + M[0, 1] * dy; ys = M[1, 0] * dx + M[1, 1] * dy
    return W_fock(SimpleNamespace(al=xs + 1j * ys), n)


def states(sg):
    out = []
    rng = np.random.default_rng(7)
    zcs = (pi / 2, 3.0) if quick else (0.0, pi / 2, 3.0)
    for zc in zcs:
        c0 = zc / (2 * sg) + 0j
        for r_sq, th, nb in (((0.7, -pi / 4, 3.0),) if quick else ((0.7, -pi / 4, 3.0), (0.0, 0.0, 5.0), (1.2, pi / 4, 1.0))):
            cov = cov_squeezed(r_sq, th, nb)
            L = sqrt(30 * 2 * max(np.linalg.eigvalsh(cov + 0.25 * np.eye(2)))) + 7
            n = min(int(2 ** np.ceil(np.log2(2 * L / 0.11))), 512)
            bx = m.shifted_box(Box, L, n, c0)
            Wp = W_gauss(bx, c0 + 0.4j, cov)
            comps = [('squeezed |2>', sq_fock(bx, 2, c0 + 0.5 - 0.3j, 0.6, 0.4)),
                     ('5 coherent states in a row (superposed)', W_superpos(bx, [1, -1, 1, -1, 1], [c0 + 0.9 * (k - 2) * np.exp(0.3j) for k in range(5)])),
                     ('random superposition of 4 coherent states', W_superpos(bx, list(rng.normal(size=4) + 1j * rng.normal(size=4)), list(c0 + rng.normal(0, 1.2, 4) + 1j * rng.normal(0, 1.2, 4))))]
            for lab, Wc in (comps[:2] if quick else comps):
                for eps in ((0.1, 0.5) if quick else (0.05, 0.25, 0.6)):
                    out.append(('z_c=%.2f ped(r=%.1f,th=%+.2f,nb=%g) + %.2f %s' % (zc, r_sq, th, nb, eps, lab), bx, (1 - eps) * Wp / (np.sum(Wp) * bx.dA) + eps * Wc / (np.sum(Wc) * bx.dA), m.mixed_q(bx, eps, c0 + 0.4j, cov, Wc)))
    return out


# ================================================================================================ E1, L, I, R
SIGS = (0.1,) if quick else (0.1, 0.05, 0.03)
nst = 0
unres = 0
for sg in SIGS:
    t = sg / 2
    K = {(j, n - j): np.exp(-t * t) * t ** (n + 1) * m.kcoef(j, n - j, sg) for n in range(4) for j in range(n + 1)}
    cA = np.exp(-t * t) * sg / 4 + K[(2, 0)] / sg ** 2; cB = np.exp(-t * t) * sg / 4 + K[(1, 1)] / sg ** 2
    chk('c_A in [0, sigma/3], c_B in (0, sigma/4]', 0 <= cA <= sg / 3 and 0 < cB <= sg / 4)
    first = (1 - np.exp(-t * t)) + 2 * abs(K[(1, 0)]) / sg ** 2
    chk('first-term coefficient <= sigma^2/3', first <= sg * sg / 3, '%.4e vs %.4e' % (first, sg * sg / 3))
    print('sigma = %.2f:  c_A = %.6f (sigma/3 = %.6f)  c_B = %.6f (sigma/6 = %.6f)  [(1-e^{-t^2}) + 2|K_10|/sigma^2]/sigma^2 = %.5f (<= 1/3)  R_4 = %.4f' % (
        sg, cA, sg / 3, cB, sg / 6, first / sg ** 2, m.R4(sg)), flush=True)
    for lab, bx, W, qq in states(sg):
        nst += 1
        st = m.State(bx, W, sg, q=qq)
        J = st.J; I = st.I; q = st.q; G = st.G; ImG = G.imag; B = st.B
        # resolution guard: the two routes to zeta (direct with V, and the log formula of lemma A) must agree
        res_z = abs(st.zeta - st.zeta_log) / J
        if res_z > 1e-5:
            unres += 1
            print('   %-72s (filled zeros sharper than the grid: |zeta - zeta_log| = %.1e J; only theorem R is tested)' % (lab[:72], res_z))
            gp = st.gap_parts()
            RR = m.thmR_rhs(J, sg, st.Sp, zeta=st.zeta_log)
            chk('R (unresolved state, log-formula zeta)', abs(gp['val'] - st.Gamma) <= RR); upd('Rz', abs(gp['val'] - st.Gamma) / RR)
            continue
        # ---------------- E1
        gp = st.gap_parts()
        ser = st.series(3)
        Xs = sum(s['Xn'] for s in ser)
        Bscale = max(np.max(np.abs(B[k])) for k in B)                 # natural size of the B_jl
        errX = np.max(np.abs(st.Xdir - Xs)) / Bscale
        Ddir = st.kick_direct_D()
        Ds = sum(s['Dn'] for s in ser)
        errD = np.max(np.abs(Ddir - Ds)) / (Bscale * t ** 3)            # D_n ~ t^{n+1} B for n >= 2, ~ t^3 B for n = 0
        upd('errX/t^4', errX / t ** 4); upd('errD/t^2', errD / t ** 2)
        chk('E1 X series to order 3', errX < 3 * t ** 4, '%s: %.2e' % (lab, errX))
        chk('E1 D series to order 3 (error < 3 t^5 max|B_jl|)', errD < 3 * t ** 2, '%s: %.2e' % (lab, errD))
        fl = [s['flux'] for s in ser]; kk = [s['kick'] for s in ser]
        chk('E1 n = 0 terms vanish', abs(fl[0]) < 1e-9 * sqrt(J) and abs(kk[0]) < 1e-9 * sqrt(J))
        lhs1 = (3 * st.A + st.Bv) / 2 - fl[1] - kk[1]
        rhs1 = st.Gamma + ((1 - np.exp(-t * t)) - 2 * K[(1, 0)] / sg ** 2) * st.Ecos
        g_id = abs(st.Gamma - ((3 * st.A + st.Bv) / 2 - st.Ecos))
        chk('E1 Gamma = (3A+B)/2 - E[cos z s_z s_p]', g_id < 1e-12)
        chk('E1 n = 1', abs(lhs1 - rhs1) < 1e-10 * J, '%s: %.2e' % (lab, abs(lhs1 - rhs1)))
        calA = I(st.sp * np.sin(st.z) * B[(2, 0)].real); calB = I(st.sp * np.sin(st.z) * B[(1, 1)].real)
        n2 = -(fl[2] + kk[2]); c2 = cA * calA + cB * calB
        chk('E1 n = 2', abs(n2 - c2) < 1e-9 * max(abs(c2), sg ** 3 * J), '%s: %.2e vs %.2e' % (lab, n2, c2)); upd('n2', abs(n2 - c2) / max(abs(c2), 1e-300))
        # n = 3 against the state's own Y's
        ez = np.exp(1j * st.z)
        y = {}
        for j in range(4):
            l = 3 - j
            y[(j, l)] = max(abs(st.Y(j, l, ez)), abs(st.Y(j, l, np.conj(ez))))
            for ph in (1, 1j, -1, -1j):
                w = ph * ez
                lhs = abs(I(ImG * np.imag(w * B[(j, l)])))
                rhs = 0.5 * (abs(st.Y(j, l, w)) + abs(st.Y(l, j, np.conj(w))))
                chk('E1 |int ImG Im[w B_jl]| <= (|Y_jl[w]| + |Y_lj[conj w]|)/2', lhs <= rhs * (1 + 1e-9)); upd('ImIm', lhs / rhs)
        U3 = sum(y[(j, 3 - j)] / (factorial(j) * factorial(3 - j)) for j in range(4))
        K3 = sum(m.kcoef(j, 3 - j, sg, False) * y[(j, 3 - j)] / (factorial(j) * factorial(3 - j)) for j in range(4))
        chk('E1 |flux_3| <= sigma^2 U_3/8', abs(fl[3]) <= sg ** 2 * U3 / 8); upd('flux3', abs(fl[3]) / (sg ** 2 * U3 / 8))
        chk('E1 |kick_3| <= sigma^2 K_3/16', abs(kk[3]) <= sg ** 2 * K3 / 16); upd('kick3', abs(kk[3]) / (sg ** 2 * K3 / 16))
        # the remainder after n <= 3, against the direct values (should be O(sigma^3))
        rem4 = (gp['flux'] - sum(fl)) + (gp['kick'] - sum(kk))
        upd('rem4/s^3', abs(rem4) / sg ** 3)
        chk('E1 terms n >= 4 within R_4', abs(rem4) <= sg ** 2 * m.R4(sg), '%s: %.2e' % (lab, rem4))
        # power checks: wrong phase, wrong kick polynomial, dropped e^{-t^2}
        Xw = sum(np.exp(-t * t) * np.imag(ez * (-1j * t) ** (j + l) * B[(j, l)]) / (factorial(j) * factorial(l)) for j in range(4) for l in range(4 - j))
        upd('pw_phase', -(np.max(np.abs(st.Xdir - Xw)) / Bscale) / max(errX, 1e-300))
        Kbad = sum(np.imag(ez * (1j) ** n * np.exp(-t * t) * t ** (n + 1) * m.integrate.quad(lambda u: np.exp(-t * t * u * u) * 2 * (1 + u) ** n - 2, 0, 1)[0] * B[(j, n - j)]) / (factorial(j) * factorial(n - j)) for n in range(4) for j in range(n + 1))
        upd('pw_kick', -(np.max(np.abs(Ddir - Kbad)) / (Bscale * t ** 3)) / max(errD, 1e-300))
        # ---------------- L: lemma A, B, C, D, theorem Z'
        chk('L lemma A: J by the log formula', abs(st.J_log / J - 1) < 3e-5, '%.1e' % abs(st.J_log / J - 1)); upd('LA', abs(st.J_log / J - 1))
        idB1 = abs(st.XV + st.eV - st.zeta - 2 * J) / J
        idB2 = abs(st.X2 - (st.XV + J - st.eV)) / J
        chk('L lemma B identities', max(idB1, idB2) < 1e-4, '%s: %.1e %.1e' % (lab, idB1, idB2)); upd('LB', max(idB1, idB2))
        GG = np.abs(G) ** 2
        G4 = I(q * GG ** 2); dG = np.where(st.ok, B[(2, 0)] / np.maximum(q, 1e-300) - G ** 2, 0)
        a_id = abs(np.real(I(q * np.conj(G) ** 2 * dG)) - (2 * J - 2 * st.eV - G4)) / J
        chk('L lemma B step (a)', a_id < 1e-4, '%.1e' % a_id); upd('LB', a_id)
        psJ = m.psi(J)
        chk('L theorem Z\' zeta <= psi(J)', st.zeta <= psJ); upd('Zp', st.zeta / psJ)
        chk('L lemma C |calA| <= sqrt(S_p X_2)', abs(calA) <= sqrt(st.Sp * st.X2)); upd('C_A', abs(calA) / sqrt(st.Sp * st.X2))
        chk('L lemma C |calB| <= sigma J + sqrt(S_p X_V)', abs(calB) <= sg * J + sqrt(st.Sp * st.XV)); upd('C_B', abs(calB) / (sg * J + sqrt(st.Sp * st.XV)))
        calB2 = -2 * sg * st.Ecos - I(q * np.sin(st.z) * st.V * st.sp)
        chk('L lemma C identity for calB', abs(calB - calB2) < 3e-5 * sqrt(J), '%.1e' % abs(calB - calB2)); upd('Cid', abs(calB - calB2) / sqrt(J))
        Vm = 1 - st.V
        for w in (ez, np.conj(ez)):
            dw = (1j if w is ez else -1j) * sg * w; ddw = (1j if w is ez else -1j) * sg * dw
            Yw = lambda j, l, ww: st.Y(j, l, ww)
            # (2,1)
            t21 = (-Yw(2, 0, dw), I(w * Vm * B[(2, 0)]) + 0j * 0 + complex(np.sum(w * Vm * B[(2, 0)]) * bx.dA) * 0, 2 * Yw(1, 0, w))
            t21 = (-Yw(2, 0, dw), complex(np.sum(w * Vm * B[(2, 0)]) * bx.dA), 2 * Yw(1, 0, w))
            r21 = abs(Yw(2, 1, w) - sum(t21)) / sqrt(J)
            # (1,2)
            ip = complex(np.sum(w * Vm * B[(1, 1)]) * bx.dA)
            t12 = (-Yw(1, 1, dw), ip, Yw(0, 1, w))
            r12 = abs(Yw(1, 2, w) - sum(t12)) / sqrt(J)
            # split of the middle term and its parts
            p1 = complex(np.sum(w * Vm * q) * bx.dA); p2 = complex(np.sum(w * Vm ** 2 * q) * bx.dA); p3 = complex(np.sum(w * Vm * GG * q) * bx.dA)
            rs = abs(ip - (p1 - p2 + p3)) / sqrt(J)
            p1b = complex(np.sum(dw * G * q) * bx.dA) + complex(np.sum(w * GG * q) * bx.dA)
            rp1 = abs(p1 - p1b) / sqrt(J)
            t11 = (-Yw(1, 0, ddw), complex(np.sum(dw * Vm * B[(1, 0)]) * bx.dA), Yw(0, 0, dw))
            r11 = abs(Yw(1, 1, dw) - sum(t11)) / sqrt(J)
            worst = max(r21, r12, rs, rp1, r11 / sg)
            chk('L lemma D identities', worst < 1e-4, '%s: %.1e %.1e %.1e %.1e %.1e' % (lab, r21, r12, rs, rp1, r11)); upd('LD', worst)
            # power: drop the (1-V) term of (2,1) and the j Y term
            upd('LDdrop', -min(abs(t21[1]), abs(t21[2]), abs(t12[1]), abs(t12[2])) / max(worst * sqrt(J), 1e-15 * sqrt(J)) / sqrt(J) * sqrt(J))
            # sub-bounds
            sb = [(abs(Yw(2, 0, dw)), sg * sqrt(J * st.X2)), (abs(t21[1]), sqrt(st.XV * st.X2)), (abs(Yw(1, 0, w)), J), (abs(Yw(0, 1, w)), J),
                  (abs(p1), sg * sqrt(J) + J), (abs(p2), st.XV), (abs(p3), J + st.eV), (abs(Yw(1, 0, ddw)), sg * sg * J), (abs(t11[1]), sg * sqrt(st.XV * J)), (abs(t11[2]), sg * sqrt(J)),
                  (abs(st.Y(3, 0, w)), sqrt(6 * J)), (abs(st.Y(0, 3, w)), sqrt(6 * J)),
                  (abs(Yw(2, 1, w)), sg * sqrt(J * st.X2) + sqrt(st.XV * st.X2) + 2 * J), (abs(Yw(1, 2, w)), sg * (2 * sqrt(J) + sqrt(st.XV * J) + sg * J) + 3 * J + st.XV + st.eV)]
            for i_, (v, bd) in enumerate(sb):
                chk('L lemma D sub-bound %d' % i_, v <= bd * (1 + 1e-9), '%s: %.3e > %.3e' % (lab, v, bd))
                upd('Dsub%02d' % i_, v / bd)
        # ---------------- I: three facts
        Nz = st.N0
        f1 = sqrt(st.Sp) / (sqrt(2 * Nz) + sqrt(st.A / 2)); f2 = (st.A + Nz) / st.Gamma
        zz = st.z
        Ez = I(st.W * zz); varz = I(st.W * (zz - Ez) ** 2)
        f3 = (sg * sg / (2 * (varz + sg * sg))) / st.A
        chk('I (i)', f1 <= 1 + 1e-12); chk('I (ii)', f2 <= 1 + 1e-12); chk('I (iii) Cramer-Rao', f3 <= 1 + 1e-9, '%.4f' % f3)
        upd('I1', f1); upd('I2', f2); upd('I3', f3)
        # ---------------- R
        RR = m.thmR_rhs(J, sg, st.Sp); RRz = m.thmR_rhs(J, sg, st.Sp, zeta=st.zeta)
        dev = abs(gp['val'] - st.Gamma)
        chk('R theorem R (psi form)', dev <= RR); chk('R theorem R (own zeta)', dev <= RRz)
        upd('R', dev / RR); upd('Rz', dev / RRz); upd('R100', dev / (RRz / 100))
        if not quick or nst % 2 == 1:
            print('   %-72s J=%.4f zeta=%+.4f | X err %.2f t^4, D err %.2f t^5 | n2 %.0e | flux3 %.3f kick3 %.3f | n>=4 %.3f s^3 | Z\' %.3f | R %.4f (own zeta %.4f)' % (
                lab[:72], J, st.zeta, errX / t ** 4, errD / t ** 2, abs(n2 - c2) / max(abs(c2), 1e-300), abs(fl[3]) / (sg ** 2 * U3 / 8), abs(kk[3]) / (sg ** 2 * K3 / 16),
                abs(rem4) / sg ** 3, st.zeta / psJ, dev / RR, dev / RRz), flush=True)

print('SUMMARY  %d states with q > 0 (%d with filled zeros sharper than the grid: only theorem R tested there)' % (nst, unres))
print('   E1  X and D series to order 3 (errors in units of max|B_jl|): X <= %.2f t^4, D <= %.2f t^5 (the truncation orders);  n = 0, 1 exact;  n = 2 relative error <= %.1e' % (MX['errX/t^4'], MX['errD/t^2'], MX['n2']))
print('       n = 3:  |flux_3|/(sigma^2 U_3/8) <= %.3f,  |kick_3|/(sigma^2 K_3/16) <= %.3f  (with the state\'s own sup|Y|);  term-by-term Im-Im bound <= %.4f;  n >= 4: |rest| <= %.3f sigma^3' % (
    MX['flux3'], MX['kick3'], MX['ImIm'], MX['rem4/s^3']))
print('       power checks: phase (-i)^n instead of i^n: X error >= %.0f x the true truncation error;  kick polynomial 2(1+u)^n instead of P_jl: D error >= %.0f x (both detected)' % (-MX['pw_phase'], -MX['pw_kick']))
print('   L   lemma A (J): %.1e;  lemma B (both identities and step (a)): %.1e;  lemma D identities: %.1e;  with a term dropped the residual grows by a factor >= %.0f (detected);  zeta/psi(J) <= %.4f' % (MX['LA'], MX['LB'], MX['LD'], -MX['LDdrop'], MX['Zp']))
print('       lemma C: |calA|/sqrt(S_p X_2) <= %.3f, |calB|/(sigma J + sqrt(S_p X_V)) <= %.3f;  lemma D sub-bounds (max ratio each): %s' % (
    MX['C_A'], MX['C_B'], ' '.join('%.2f' % MX['Dsub%02d' % i] for i in range(14))))
print('   I   (i) %.4f  (ii) %.4f  (iii) %.4f   (all <= 1)' % (MX['I1'], MX['I2'], MX['I3']))
print('   R   theorem R: |sigma J g_Q - Gamma| / right side <= %.4f (psi form), %.4f (own zeta);  false version (right side/100): max %.2f (%s)' % (
    MX['R'], MX['Rz'], MX['R100'], 'broken' if MX['R100'] > 1 else 'NOT broken'))
chk('power checks detected', MX['R100'] > 1 and -MX['LDdrop'] > 10 and -MX['pw_phase'] > 100 and -MX['pw_kick'] > 100)
print('FN VERIFY: %s, %d checks, %d failed   [%.0f s]' % ('ALL PASS' if NCHK[1] == 0 else 'FAILURES', NCHK[0], NCHK[1], time.time() - t0))
sys.exit(0 if NCHK[1] == 0 else 1)
