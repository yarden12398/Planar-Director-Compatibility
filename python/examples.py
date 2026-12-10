"""
examples.py -- closed-form expressions for every example that appears in the paper.

Each formula here is written exactly as it appears in the paper (equation numbers refer to
partner_directors.tex).  The figure script draws these closed forms; the script
verify_paper.py checks each of them against first-principles numerical derivatives of the
director itself, so a typo in a formula here (or in the paper) would be caught.

All functions accept numpy arrays X, Y (or scalars) and return arrays of the same shape.
"""
import cmath
import numpy as np

# =========================================================================================
# A. Test textures of Table I and Fig. 1:  n = e^{i theta}
# =========================================================================================
# Each entry: (theta(x, y), Laplacian of theta as written in Table I).  The physical
# recovery branch is sigma = -sgn(Laplacian theta).
TABLE_I = {
    'linear':  (lambda x, y: x + y,
                lambda x, y: 0*x),
    'cubic':   (lambda x, y: 1 + x**3 + 5*y + 2*x**2*y,
                lambda x, y: 6*x + 4*y),
    'trig':    (lambda x, y: np.cos(x) + np.sin(y),                      # the texture of Fig. 1
                lambda x, y: -np.cos(x) - np.sin(y)),
    'gauss':   (lambda x, y: np.exp(-(x**2 + (y - 0.5)**2)/5),            # rho^2 = x^2 + (y-1/2)^2
                lambda x, y: 0.8*((x**2 + (y - 0.5)**2)/5 - 1)*np.exp(-(x**2 + (y - 0.5)**2)/5)),
}


def theta_fig1(X, Y):
    """Fig. 1: theta = cos x + sin y, whose Laplacian is -theta."""
    return np.cos(X) + np.sin(Y)


# =========================================================================================
# B. The spurious second root, n = e^{i z zbar} (text after Fig. 1)
# =========================================================================================
def spurious_demo(x, y):
    """Returns n, w, the second root and the residual 2 d_z(second root) - w, as in the text:
       w = 2 i zbar e^{i z zbar},  R = 4,  second root = [(z zbar - i)/(z zbar + i)] e^{i z zbar},
       residual = 4 zbar e^{i z zbar} (z zbar + 2i)/(z zbar + i)^2."""
    z = x + 1j*y; zz = (z*np.conj(z)).real
    n = np.exp(1j*zz)
    w = 2j*np.conj(z)*n
    other = (zz - 1j)/(zz + 1j)*n
    residual = 4*np.conj(z)*n*(zz + 2j)/(zz + 1j)**2
    return n, w, other, residual


# =========================================================================================
# C. Partner pairs (Fig. 3) -- generators f(zbar) and their common curvature w
# =========================================================================================
# The generators as functions of one complex variable u = zbar (pointwise, for streamlines):
F_LINEAR = lambda u: u/2                       # f = zbar/2,        pair on the disk r < 4
F_EXP = cmath.exp                              # f = e^{zbar},      pair on the half plane x < ln 2
F_COS = lambda u: 0.5*cmath.cos(u)             # f = cos(zbar)/2,   pair on |y| < ~2.06
F_ANNULUS = lambda u: 2/u                      # f = 2/zbar,        pair used in Fig. 6 (r > 1)


def f_linear(X, Y):  return (X - 1j*Y)/2                 # the same generators on grids
def f_exp(X, Y):     return np.exp(X - 1j*Y)
def f_cos(X, Y):     return 0.5*np.cos(X - 1j*Y)
def f_annulus(X, Y): return 2/(X - 1j*Y)


def w_linear_polar(R, PHI):
    """Eq. (15): common curvature of the pair f = zbar/2, in polar coordinates z = r e^{i phi}:
       w = -4 i e^{-2 i phi} / (r sqrt(16 - r^2)),  so
       s = -4 sin(2 phi)/(r sqrt(16 - r^2)),  b = -4 cos(2 phi)/(r sqrt(16 - r^2))."""
    return -4j*np.exp(-2j*PHI)/(R*np.sqrt(16 - R**2))


def sb_exp(X, Y):
    """Eq. (16): pair f = e^{zbar}:  w = -2 i e^{-iy}/sqrt(4 - e^{2x}), i.e.
       s = -2 sin(y)/sqrt(4 - e^{2x}),  b = -2 cos(y)/sqrt(4 - e^{2x})."""
    S = np.sqrt(4 - np.exp(2*X))
    return -2*np.sin(Y)/S, -2*np.cos(Y)/S


def w_exp(X, Y):
    """Eq. (16) as a complex number."""
    return -2j*np.exp(-1j*Y)/np.sqrt(4 - np.exp(2*X))


def w_cos(X, Y):
    """Eq. (17): pair f = cos(zbar)/2:  w = i cos^2(zbar) sin(z) / (4 |f|^3 sqrt(4 - |f|^2)),
       with |f|^2 = (cos 2x + cosh 2y)/8.  Returns (w, |f|)."""
    Z = X + 1j*Y
    A = np.abs(0.5*np.cos(np.conj(Z)))
    return 1j*np.cos(np.conj(Z))**2*np.sin(Z)/(4*A**3*np.sqrt(4 - A**2)), A


def w_general(F, dz_fbar):
    """Eq. (11): the common curvature of any pair,
       w = -2 i f^2 d_z(fbar) / (|f|^3 sqrt(4 - |f|^2)).
       F = values of f, dz_fbar = values of d_z(conj f) (note: d_z, not 2 d_z)."""
    a = np.abs(F)
    return -2j*F**2*dz_fbar/(a**3*np.sqrt(4 - a**2))


def annulus_pair(X, Y):
    """Fig. 6(a) and the energy example: f = 2/zbar on sqrt2 < r < sqrt5 gives
       n_{1,2} = e^{i phi} (+-1 + i sqrt(r^2 - 1))/r,  s = 0,  b = 1/sqrt(r^2 - 1)."""
    r = np.hypot(X, Y); ph = np.arctan2(Y, X)
    n1 = np.exp(1j*ph)*(1 + 1j*np.sqrt(r**2 - 1))/r
    n2 = np.exp(1j*ph)*(-1 + 1j*np.sqrt(r**2 - 1))/r
    return n1, n2, 1j/np.sqrt(r**2 - 1)


# =========================================================================================
# D. A director without a partner (Fig. 4):  theta_1 = x + y^2/2
# =========================================================================================
def no_partner(X, Y):
    """Eq. (18) and the text before it:
       n_1   = e^{i theta_1},           w_1 = (y + i) e^{i theta_1},   R = 1,
       n_alg = e^{i theta_1} (1 + y^2 - i)/(1 + y^2 + i)     (the second pointwise root),
       res   = 2 d_z n_alg - w_1 = 2 e^{i theta_1} [(1 + y^2 + 3y) + i (1 - y - y^3)]/(1 + y^2 + i)^2,
       chord = |n_1 - n_alg| = 2/sqrt((1 + y^2)^2 + 1)    (the gray level of Fig. 4(e))."""
    N1 = np.exp(1j*(X + Y**2/2))
    W1 = N1*(Y + 1j)
    NALG = N1*(1 + Y**2 - 1j)/(1 + Y**2 + 1j)
    RES = 2*N1*((1 + Y**2 + 3*Y) + 1j*(1 - Y - Y**3))/(1 + Y**2 + 1j)**2
    CHORD = 2/np.sqrt((1 + Y**2)**2 + 1)
    return N1, W1, NALG, RES, CHORD


def n1_no_partner_point(x, y):
    """pointwise n_1 = e^{i(x + y^2/2)} (for the streamline integrator)."""
    return cmath.exp(1j*(x + y*y/2))


def nalg_point(x, y):
    """pointwise n_alg (for the streamline integrator)."""
    return cmath.exp(1j*(x + y*y/2))*(1 + y*y - 1j)/(1 + y*y + 1j)
