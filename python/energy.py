"""
energy.py -- the elastic energy of a planar director and the energetic examples of the paper
(section "Energetics of partners", Fig. 6).  Same examples as the Mathematica notebooks
Ex_1_2.nb (Sec. 11.3.3 of the energy document) and EX3_4.nb (Sec. 11.4).

The energy, Eq. (27):
    E = int_D [ Ks (s - s0)^2 + Kb (b - b0)^2 ] dA
      = A_el int_D [ |w - w_ref|^2 + lam Re (w - w_ref)^2 ] dA,
    w_ref = s0 + i b0,   A_el = (Ks + Kb)/2,   lam = (Ks - Kb)/(Ks + Kb).
The complex stress, Eq. (29):
    G = conj(w - w_ref) + lam (w - w_ref) = (1 + lam)(s - s0) - i (1 - lam)(b - b0).

All integrals are done with Gauss-Legendre quadrature (nodes and weights from numpy).  For
the smooth integrands used here, n nodes integrate a polynomial of degree 2n - 1 exactly, and
400 radial nodes (annulus) or 100 x 100 nodes (square) give machine precision -- this is
checked in verify_paper.py against scipy's adaptive integrator (the analogue of NIntegrate).
"""
import numpy as np
from numpy.polynomial.legendre import leggauss

import examples as ex


def gauss_legendre(a, b, n):
    """Nodes and weights of the n-point Gauss-Legendre rule on [a, b]."""
    x, w = leggauss(n)                       # rule on [-1, 1]
    return 0.5*(b - a)*x + 0.5*(b + a), 0.5*(b - a)*w


def stress(w, w_ref, lam):
    """Complex stress G of Eq. (29)."""
    return np.conj(w - w_ref) + lam*(w - w_ref)


def energy_density(s, b, s0, b0, Ks, Kb):
    """Integrand of Eq. (27), first form."""
    return Ks*(s - s0)**2 + Kb*(b - b0)**2


def energy_density_complex(w, w_ref, Ks, Kb):
    """Integrand of Eq. (27), second form (must equal energy_density)."""
    A_el, lam = (Ks + Kb)/2, (Ks - Kb)/(Ks + Kb)
    return A_el*(np.abs(w - w_ref)**2 + lam*np.real((w - w_ref)**2))


# =========================================================================================
# Example on the annulus sqrt2 < r < sqrt5:  the radial pair of f = 2/zbar  [Fig. 6(a),(b)]
# =========================================================================================
# The pair is n_k = e^{i theta_k} with theta_k = phi + psi_k(r):
#     psi_1 = beta(r) = arccos(1/r),   psi_2 = pi - beta(r)        (cos psi_k = +-1/r).
# For a director theta = phi + psi(r) the splay and bend are (Eq. (2): s = nperp.grad theta,
# b = n.grad theta, with grad theta = psi'(r) e_r + (1/r) e_phi):
#     s = -sin(psi) psi' + cos(psi)/r,     b = cos(psi) psi' + sin(psi)/r.
# Both partners give s = 0, b = 1/sqrt(r^2 - 1).
# The perturbation theta_k -> theta_k + eps*eta(r), eta = (r^2 - 2)(5 - r^2), vanishes on both
# circles, so it is an admissible variation; the energy then depends on r only and
#     E = 2 pi int_{sqrt2}^{sqrt5} [ Ks (s - s0)^2 + Kb (b - b0)^2 ] r dr.
# Reference curvature of the lambda = 0 example (Ks = Kb = 1), chosen in the energy document
# so that G = sqrt(r^2-1) - 3/2 - (i/2)(r^2 - 3):
#     s0 = 3/2 - sqrt(r^2 - 1),   b0 = 1/sqrt(r^2 - 1) - (r^2 - 3)/2.
# (Mathematica: s0Ex1, b0Ex1, etaEx1, betaEx1, E1Ex1, E2Ex1 in Ex_1_2.nb.)

class AnnulusExample:
    r1, r2 = np.sqrt(2), np.sqrt(5)

    def __init__(self, n=400):
        R, W = gauss_legendre(self.r1, self.r2, n)
        self.R, self.W = R, W
        self.beta = np.arccos(1/R)                       # psi_1
        self.betap = 1/(R*np.sqrt(R**2 - 1))             # d beta/dr
        self.eta = (R**2 - 2)*(5 - R**2)                 # radial perturbation
        self.etap = 2*R*(7 - 2*R**2)                     # d eta/dr
        self.s0 = 1.5 - np.sqrt(R**2 - 1)                # reference splay  (lambda = 0 example)
        self.b0 = 1/np.sqrt(R**2 - 1) - (R**2 - 3)/2     # reference bend   (lambda = 0 example)

    def sb(self, eps, k):
        """splay and bend of theta_k + eps*eta at the quadrature nodes."""
        psi = (self.beta if k == 1 else np.pi - self.beta) + eps*self.eta
        psip = (self.betap if k == 1 else -self.betap) + eps*self.etap
        return -np.sin(psi)*psip + np.cos(psi)/self.R, np.cos(psi)*psip + np.sin(psi)/self.R

    def energy(self, eps, k, Ks=1.0, Kb=1.0, s0=None, b0=None):
        """E[theta_k + eps*eta].  Default: the lambda = 0 example (Ks = Kb = 1, s0, b0 above).
        The lambda = +1 example of Sec. 11.4 is energy(eps, k, Ks=1, Kb=0, s0=0)."""
        s, b = self.sb(eps, k)
        s0 = self.s0 if s0 is None else s0
        b0 = self.b0 if b0 is None else b0
        return 2*np.pi*np.sum(self.W*self.R*(Ks*(s - s0)**2 + Kb*(b - b0)**2))


# =========================================================================================
# Example on the square |x| <= 1/2, 0 <= y <= 1:  the pair of f = e^{zbar}   [Fig. 6(c)]
# =========================================================================================
# n_{1,2} = e^{-iy} (+-e^x/2 + i sqrt(4 - e^{2x})/2), i.e. theta_1 = -y + arccos(e^x/2) and
# theta_2 = -y + pi - arccos(e^x/2).  Both have (Eq. (16)) s = -2 sin y/sqrt(4 - e^{2x}),
# b = -2 cos y/sqrt(4 - e^{2x}).  The perturbation eta = cos(pi x) sin(pi y) vanishes on all
# four sides of the square.  With theta = theta_k + eps*eta, the splay and bend follow from
# s = -sin(theta) theta_x + cos(theta) theta_y,  b = cos(theta) theta_x + sin(theta) theta_y,
# where theta_x, theta_y are computed analytically:
#     d/dx arccos(e^x/2) = -(e^x/2)/sqrt(1 - e^{2x}/4),   d/dy(-y) = -1.
# (Mathematica: theta1Ex2, theta2Ex2, etaEx2, E1Ex2 / evalEnergyEx2 in Ex_1_2.nb and EX3_4.nb.)

class SquareExample:
    def __init__(self, n=100):
        X, WX = gauss_legendre(-0.5, 0.5, n)
        Y, WY = gauss_legendre(0.0, 1.0, n)
        self.XX, self.YY = np.meshgrid(X, Y, indexing='ij')
        self.WW = np.outer(WX, WY)                       # 2D weights = product of 1D weights
        XX, YY = self.XX, self.YY
        self.S = -2*np.sin(YY)/np.sqrt(4 - np.exp(2*XX))         # shared splay, Eq. (16)
        self.B = -2*np.cos(YY)/np.sqrt(4 - np.exp(2*XX))         # shared bend,  Eq. (16)

    def n(self, k):
        """the director n_k at the quadrature nodes."""
        XX, YY = self.XX, self.YY
        return np.exp(-1j*YY)*((1 if k == 1 else -1)*np.exp(XX)/2 + 1j*np.sqrt(4 - np.exp(2*XX))/2)

    def reference_lambda0(self, G):
        """lambda = 0: G = (s - s0) - i (b - b0)  ==>  s0 = s - Re G,  b0 = b + Im G."""
        return self.S - G.real, self.B + G.imag

    def reference_antiholomorphic(self, H, lam):
        """Reference curvature that makes the stress equal to a prescribed h(zbar):
           w_ref = w - (conj(h) - lam h)/(1 - lam^2)   (section "Degenerate ground states").
           Returns (s0, b0)."""
        D = (np.conj(H) - lam*H)/(1 - lam**2)            # D = w - w_ref
        return self.S - D.real, self.B - D.imag

    def energy(self, eps, k, S0, B0, Ks=1.0, Kb=1.0):
        """E[theta_k + eps*eta] with reference fields S0, B0 given at the nodes."""
        XX, YY = self.XX, self.YY
        th = -YY + (np.arccos(np.exp(XX)/2) if k == 1 else np.pi - np.arccos(np.exp(XX)/2)) \
            + eps*np.cos(np.pi*XX)*np.sin(np.pi*YY)
        thx = (1 if k == 1 else -1)*(-(np.exp(XX)/2)/np.sqrt(1 - np.exp(2*XX)/4)) \
            - eps*np.pi*np.sin(np.pi*XX)*np.sin(np.pi*YY)
        thy = -1 + eps*np.pi*np.cos(np.pi*XX)*np.cos(np.pi*YY)
        s = -np.sin(th)*thx + np.cos(th)*thy
        b = np.cos(th)*thx + np.sin(th)*thy
        return np.sum(self.WW*(Ks*(s - S0)**2 + Kb*(b - B0)**2))


def G_square_lambda0(X, Y):
    """Stress prescribed in the lambda = 0 square example (energy document, Eq. (197)):
       G = -4 i e^{-x} conj(n_1) + (3 + 2i) e^{-zbar}
         = e^{iy} [ e^{-x}(3 - 2 sqrt(4 - e^{2x})) + 2i (e^{-x} - 1) ]   (Mathematica GEx2).
       The anti-holomorphic term drops out of d_z G, giving d_z G = 2 conj(n_1)/sqrt(4 - e^{2x})."""
    n1 = np.exp(-1j*Y)*(np.exp(X)/2 + 1j*np.sqrt(4 - np.exp(2*X))/2)
    return -4j*np.exp(-X)*np.conj(n1) + (3 + 2j)*np.exp(-(X - 1j*Y))
