"""Stage FN, item 3: the reduction of FM section 3.1 (any density operator <- q > 0 states), numerically.

rho_{N,eps} = (1 - eps) P_N rho P_N / tr + eps |0><0|.  For (a) a pure cat (zeros of q) and (b) a mixed state with W < 0 (cat + thermal),
at sigma = 0.1:
  * the six quantities A, B, J, Gamma, S_p, sigma J g_Q converge to those of rho as N grows and eps -> 0;
  * the uniform bound |q_{N,eps}(alpha) - q(alpha)| <= ||rho_{N,eps} - rho||_1 / pi (B_00 = q is <alpha|rho|alpha>/pi);
  * theorem R holds at every step, and its right side converges (psi form; psi is continuous).
usage: python3 fn_limits.py [--quick]"""
import sys, time, numpy as np
from math import pi, sqrt, factorial, exp
from flgrid import Box, W_superpos, W_fockmat, W_fock, fock_coeffs_superpos
import fnlib as m

quick = '--quick' in sys.argv
t0 = time.time()
OK = True
sg = 0.1
bx = Box(9.0, 256 if quick else 384)


def thermal_p(nb, N):
    x = nb / (nb + 1)
    return np.array([(1 - x) * x ** n for n in range(N + 1)])


NB = 60
CS, BS = [1, 1j], [2.0 * np.exp(1j * pi / 3), -2.0 * np.exp(1j * pi / 3)]
HV = np.array([bx.al ** n / sqrt(factorial(n)) for n in range(NB + 1)])                       # alpha^n/sqrt(n!)
HP = np.array([(bx.al + 0.5j * sg) ** n / sqrt(factorial(n)) for n in range(NB + 1)])       # continuation X -> X + i sigma/2
HM = np.array([(np.conj(bx.al) + 0.5j * sg) ** n / sqrt(factorial(n)) for n in range(NB + 1)])


def rho_of(kind, N, eps):
    cfull = fock_coeffs_superpos(CS, BS, NB)
    if kind == 'pure cat':
        rho = np.outer(cfull, np.conj(cfull))
    else:
        p = thermal_p(1.0, NB)
        rho = 0.7 * np.outer(cfull, np.conj(cfull)) + 0.3 * np.diag(p / p.sum())
    if N is None:
        return rho, rho
    P = np.zeros_like(rho); P[:N + 1, :N + 1] = rho[:N + 1, :N + 1]
    rN = P / np.trace(P).real
    vac = np.zeros_like(rho); vac[0, 0] = 1
    return (1 - eps) * rN + eps * vac, rho


def q_and_X(rho):
    """q = <alpha|rho|alpha>/pi = e^{-|alpha|^2}/pi sum rho_mn conj(alpha)^m alpha^n/sqrt(m! n!);
       X = (sin z W)*g = Im[e^{-sigma^2/2} e^{iz} q(X + i sigma/2, Y)]  (lemma 2 of FI, re-derived in FN; q continued as a polynomial in
       (alpha, conj alpha) times e^{-alpha conj alpha}, both shifted by i sigma/2)"""
    Hc = np.conj(HV)
    q = np.real(np.einsum('mij,mn,nij->ij', Hc, rho, HV)) * np.exp(-np.abs(bx.al) ** 2) / pi
    qc = np.einsum('mij,mn,nij->ij', HM, rho, HP) * np.exp(-(bx.al + 0.5j * sg) * (np.conj(bx.al) + 0.5j * sg)) / pi
    X = np.imag(np.exp(-sg * sg / 2) * np.exp(2j * sg * bx.X) * qc)
    return q, X


def quantities(rho):
    q, X = q_and_X(rho)
    st = m.State(bx, q, sg, q=q)
    st.Xdir = X
    # gap: (3A+B)/2 - int sbar_p X  (sbar from shifted q)
    t = sg / 2
    qp = bx.shiftY(st.q, t); qm = bx.shiftY(st.q, -t); thr = 1e-13 * st.q.max()
    okk = st.ok & (qp > thr) & (qm > thr)
    sbar = np.where(okk, (np.log(np.maximum(qp, thr)) - np.log(np.maximum(qm, thr))) / (2 * sg * sg), 0.0)
    val = (3 * st.A + st.Bv) / 2 - st.I(sbar * X)
    return st, dict(A=st.A, B=st.Bv, J=st.J, Gamma=st.Gamma, Sp=st.Sp, val=val), q


# check of the closed form for X against (sin z W)*g with W from Fock-basis closed forms (N = 10)
rho10, _ = rho_of('pure cat', 10, 1e-2)
qa, Xa = q_and_X(rho10)
ev, U = np.linalg.eigh(rho10)
Wc = sum(lam * W_fockmat(bx, v[:11]) for lam, v in zip(ev, U.T) if lam > 1e-14)
Wc = Wc / (Wc.sum() * bx.dA)
Xw = bx.husimi(np.sin(2 * sg * bx.X) * Wc); qw = bx.husimi(Wc)
dX = np.max(np.abs(Xa - Xw)) / np.max(np.abs(Xw)); dQ = np.max(np.abs(qa - qw)) / qw.max()
print('check: q and X from the density matrix (closed forms) vs from W (Fock-basis Wigner functions + FFT), N = 10:  q %.1e,  X %.1e' % (dQ, dX))
OK &= dQ < 1e-10 and dX < 1e-10


for kind in ('pure cat', 'cat + thermal (W < 0)'):
    rl, _ = rho_of(kind, None, 0.0)
    stl, lim, ql = quantities(rl)
    Rl = m.thmR_rhs(lim['J'], sg, lim['Sp'])
    print('%s:  limit  J = %.6f  Gamma = %.6f  sigma J g_Q = %.6f  |sigma J g_Q - Gamma| = %.2e  theorem R right side = %.4e' % (kind, lim['J'], lim['Gamma'], lim['val'], abs(lim['val'] - lim['Gamma']), Rl))
    OK &= abs(lim['val'] - lim['Gamma']) <= Rl
    for N in ((12, 30) if quick else (8, 12, 18, 25, 35, 50)):
        for eps in ((1e-2, 1e-5) if quick else (1e-1, 1e-3, 1e-6)):
            rN, rho = rho_of(kind, N, eps)
            dist = np.abs(np.linalg.eigvalsh(rN - rho)).sum()
            st, qn, q = quantities(rN)
            dq = np.max(np.abs(q - ql))
            RR = m.thmR_rhs(qn['J'], sg, qn['Sp'])
            dev = max(abs(qn[k] - lim[k]) / abs(lim[k]) for k in lim)
            okR = abs(qn['val'] - qn['Gamma']) <= RR
            okq = dq <= dist / pi * (1 + 1e-6) + 1e-12
            OK &= okR and okq
            print('   N = %-3d eps = %-6g ||rho_N,eps - rho||_1 = %.2e   sup|q_N - q| = %.2e (<= dist/pi = %.2e: %s)   max rel. change of the six quantities = %.2e   theorem R: %.3e <= %.3e (%s)   right side / limit = %.4f' % (
                N, eps, dist, dq, dist / pi, 'yes' if okq else 'NO', dev, abs(qn['val'] - qn['Gamma']), RR, 'yes' if okR else 'NO', RR / Rl), flush=True)
            last = (N, eps, dev, RR / Rl)
    OK &= last[2] < 1e-3 and abs(last[3] - 1) < 1e-3
    print('   finest step: max relative change %.1e, right side of theorem R / limit = %.6f' % (last[2], last[3]))
print('FN LIMITS: %s   [%.0f s]' % ('the six quantities and the right side of theorem R converge; theorem R holds at every step' if OK else 'CHECK FAILED', time.time() - t0))
sys.exit(0 if OK else 1)
