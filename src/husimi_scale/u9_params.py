"""U9: the exact parameters of the three examples (terrain constants are those certified in the paper, Table 1 / u5_constants.json, rounded up)."""
from fractions import Fraction as Fr
# hypothesis (H): phi(z) <= (c_top/n!) z^n for all z.  True for the three examples: phi = 2 sin^2(z/2), (8/3) sin^4(z/2), (16/5) sin^6(z/2) and |sin t| <= |t|.
EX = {
    'pendulum': dict(n=2, c_top=1, phi_max=2, M4=1, G3=1, L_over_pi=1, tau=Fr(1, 10), sigma0='4.1e-5', Cp='2.643'),
    'flat': dict(n=4, c_top=4, phi_max=Fr(8, 3), M4=Fr(26667, 10000), G3=Fr(17338, 10000), L_over_pi=1, tau=Fr(1, 10), sigma0='7.9e-10', Cp='2.643'),
    'order6': dict(n=6, c_top=36, phi_max=Fr(16, 5), M4=Fr(48, 10), G3=Fr(24883, 10000), L_over_pi=1, tau=Fr(1, 10), sigma0='1.3e-15', Cp='2.643'),
}
