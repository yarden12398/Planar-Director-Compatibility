"""
core.py -- the basic mathematics of the paper, shared by the figures and the checks.

Conventions (identical to the paper and to the Mathematica notebooks)
--------------------------------------------------------------------
* A point of the plane is z = x + i y.
* Wirtinger derivatives:      2 d_z    = d_x - i d_y ,      2 d_zbar = d_x + i d_y ,
  so that (2 d_z)(2 d_zbar) = d_x^2 + d_y^2 = Laplacian.
  (Mathematica:  twoDz[f_] := D[f,x] - I D[f,y]   and   twoDzbar[f_] := D[f,x] + I D[f,y].)
* The director is the unit complex number n = e^{i theta} = cos(theta) + i sin(theta),
  i.e. the vector (cos theta, sin theta).
* Complex curvature:  w = 2 d_z n = s + i b,  with
      splay  s = div n          = d_x n_x + d_y n_y ,
      bend   b = curl n (signed) = d_x n_y - d_y n_x .
* Partner directors: two different unit fields with the same w.  Their difference
  f = n_1 - n_2 is anti-holomorphic (a function of zbar only), and Eq. (10) of the paper
  rebuilds the pair from f.

This file contains
  1. finite-difference Wirtinger derivatives (used ONLY by the verification scripts, to
     differentiate a field "from first principles", independently of any closed form);
  2. the partner construction of Eq. (10), in a vectorized form (for grids) and a pointwise
     form (for the streamline integrator);
  3. the pointwise recovery of the director from w, Eqs. (5)-(6);
  4. the explicit expressions A(w), B(w) of Eqs. (8)-(9), whose square difference is the
     closed equation A^2 = B^2 for w alone.
"""
import math
import numpy as np


# ----------------------------------------------------------------------------------------
# 1. Finite-difference derivatives of a function F(x, y) (F may be real or complex).
# ----------------------------------------------------------------------------------------
# A fourth-order central stencil:   F'(x) ~ [-F(x+2h) + 8F(x+h) - 8F(x-h) + F(x-2h)] / (12h)
# has truncation error ~ h^4 F^(5)/30 and round-off error ~ 1e-16 |F| / h.  With h = 1e-3
# both are about 1e-12 for the smooth fields of the paper, so a first derivative is
# accurate to ~1e-11 and a second derivative (two nested stencils) to ~1e-8.
# These operators return NEW FUNCTIONS, so they can be nested:  Dx(Dy(F)) is d_x d_y F.

H_FD = 1e-3


def Dx(F, h=H_FD):
    """d/dx of F, returned as a function of (x, y)."""
    return lambda x, y: (-F(x + 2*h, y) + 8*F(x + h, y) - 8*F(x - h, y) + F(x - 2*h, y))/(12*h)


def Dy(F, h=H_FD):
    """d/dy of F, returned as a function of (x, y)."""
    return lambda x, y: (-F(x, y + 2*h) + 8*F(x, y + h) - 8*F(x, y - h) + F(x, y - 2*h))/(12*h)


def D2z(F, h=H_FD):
    """2 d_z F = d_x F - i d_y F   (Mathematica: twoDz)."""
    fx, fy = Dx(F, h), Dy(F, h)
    return lambda x, y: fx(x, y) - 1j*fy(x, y)


def D2zb(F, h=H_FD):
    """2 d_zbar F = d_x F + i d_y F   (Mathematica: twoDzbar)."""
    fx, fy = Dx(F, h), Dy(F, h)
    return lambda x, y: fx(x, y) + 1j*fy(x, y)


def laplacian(F, h=H_FD):
    """d_x^2 F + d_y^2 F."""
    return lambda x, y: Dx(Dx(F, h), h)(x, y) + Dy(Dy(F, h), h)(x, y)


def director(theta):
    """n = e^{i theta(x,y)} as a function of (x, y)."""
    return lambda x, y: np.exp(1j*theta(x, y))


# ----------------------------------------------------------------------------------------
# 2. Partner directors from an anti-holomorphic generator f, Eq. (10) of the paper:
#
#        n_{1,2} = (f/|f|) ( +-|f|/2 + i sqrt(1 - |f|^2/4) ),        0 < |f| < 2.
#
# Geometry (Fig. 2): n_1 and n_2 are the two ends of a chord of the unit circle whose chord
# vector is f = n_1 - n_2.  The factor f/|f| rotates the chord to its direction, +-|f|/2 moves
# along the chord to each end, and i sqrt(1-|f|^2/4) is the perpendicular offset from the
# centre of the circle to the chord (so that |n_1| = |n_2| = 1).  The upper sign gives n_1.
# Outside 0 < |f| < 2 the pair does not exist (|f| = 0: same point, direction undefined;
# |f| >= 2: the chord would be longer than the diameter).
# ----------------------------------------------------------------------------------------

def partner_pair(F):
    """Vectorized Eq. (10).  F = values of f on a grid (complex array).
    Returns (n1, n2) as complex arrays (NaN where |f| = 0 or |f| > 2)."""
    with np.errstate(invalid='ignore', divide='ignore'):
        a = np.abs(F)
        return F/a*(a/2 + 1j*np.sqrt(1 - a**2/4)), F/a*(-a/2 + 1j*np.sqrt(1 - a**2/4))


def partner_field(fun, sign, amin=1e-3, amax=2 - 1e-9):
    """Pointwise Eq. (10), used by the streamline integrator.

    fun  : the generator as a function of ONE complex variable u = zbar
           (e.g. fun = cmath.exp gives f = e^{zbar});
    sign : +1 returns n_1, -1 returns n_2.
    The returned function field(x, y) gives the complex unit vector n at (x, y), or None
    where the pair is undefined: |f| <= amin (at and very near a zero of f, where the pair
    is singular) or |f| >= amax (on or beyond the curve |f| = 2)."""
    def field(x, y):
        F = fun(complex(x, -y))          # f evaluated at zbar = x - i y
        a = abs(F)
        if not (amin < a < amax):
            return None
        return F/a*(sign*a/2 + 1j*math.sqrt(1 - a*a/4))
    return field


# ----------------------------------------------------------------------------------------
# 3. Pointwise recovery of the director from its curvature, Eqs. (4)-(6).
#
#   For n = e^{i theta}:   nbar * (2 w_zbar) = -|w|^2 + i Laplacian(theta)            (4)
#   Taking the modulus:    R = sqrt(|2 w_zbar|^2 - |w|^4) = |Laplacian(theta)|          (5)
#   Solving (4) for n:     n_sigma = n_e + sigma n_o,                                    (6)
#                          n_e = -|w|^2 / (2 wbar_z),   n_o = i R / (2 wbar_z),
#                          sigma = -sgn Laplacian(theta),
#   where 2 wbar_z = conj(2 w_zbar).
# (Mathematica, Automatic_Branch_Recovery.wl:
#      nRecovered = (-wAbsSq + branchSign*I*Rexpr)/wDzbarBar,  branchSign = -Sign[laplacianTheta].)
# ----------------------------------------------------------------------------------------

def recovery(w, w2zb):
    """Given the values of w and of 2 w_zbar at some points, return (R, n_e, n_o).
    R is real where |2 w_zbar|^2 >= |w|^4 (otherwise NaN: no director can exist there)."""
    w2bz = np.conj(w2zb)                                    # 2 wbar_z
    with np.errstate(invalid='ignore'):
        R = np.sqrt(np.abs(w2zb)**2 - np.abs(w)**4)
    return R, -np.abs(w)**2/w2bz, 1j*R/w2bz


# ----------------------------------------------------------------------------------------
# 4. The explicit forms of A(w) and B(w), Eqs. (7)-(9).
#
#   Definitions (7):  A(w) = w - 2 d_z n_e ,   B(w) = 2 d_z n_o .
#   The branch sigma is physical (2 d_z n_sigma = w) iff A = sigma B, hence A^2 = B^2  (8).
#   Expanding the derivatives (text below Eq. (8), and Eq. (9)):
#     A = 2w + wbar (2 w_z)/(2 wbar_z) - |w|^2 (2 d_z)^2 wbar / (2 wbar_z)^2
#     B = i/(2R) [ Lap w - 2|w|^2 w - 2|w|^2 wbar (2 w_z)/(2 wbar_z)
#                  - (|2 w_zbar|^2 - 2|w|^4)/(2 wbar_z)^2 (2 d_z)^2 wbar ]
# The inputs are the values of w and of its derivatives at the same points.
# ----------------------------------------------------------------------------------------

def A_B_explicit(w, w2z, w2zb, w2bz, wbzz4, lapw):
    """w      : w
       w2z    : 2 w_z         (2 d_z applied to w)
       w2zb   : 2 w_zbar      (2 d_zbar applied to w)
       w2bz   : 2 wbar_z      (2 d_z applied to conj(w)) = conj(2 w_zbar)
       wbzz4  : (2 d_z)^2 wbar
       lapw   : Laplacian of w
    Returns (A, B) from Eqs. (8)-(9)."""
    q = np.abs(w)**2                 # |w|^2
    p = np.abs(w2zb)**2              # |2 w_zbar|^2
    R = np.sqrt(p - q**2)
    A = 2*w + np.conj(w)*w2z/w2bz - q*wbzz4/w2bz**2
    B = 1j/(2*R)*(lapw - 2*q*w - 2*q*np.conj(w)*w2z/w2bz - (p - 2*q**2)*wbzz4/w2bz**2)
    return A, B
