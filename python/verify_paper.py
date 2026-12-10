"""
verify_paper.py -- checks, one by one, the equations, examples and numbers of the paper.

Method
------
Every claim is tested NUMERICALLY and INDEPENDENTLY of the way it was derived:
* derivatives are taken by finite differences of the director itself (core.Dx, core.D2z, ...),
  never from the closed forms being tested;
* integrals are done with two different quadratures (Gauss-Legendre and scipy's adaptive
  Gauss-Kronrod, the analogue of Mathematica's NIntegrate);
* each test is evaluated at many random points (fixed random seed, so the run is repeatable).
A test passes when the largest error is below its tolerance; the tolerance reflects the
finite-difference accuracy (~1e-10 for first derivatives, ~1e-7 for second derivatives).

Usage:   python verify_paper.py          (about half a minute; prints PASS/FAIL for each test
                                          and exits with code 1 if any test fails)
Equation numbers refer to partner_directors.tex (version of 9 Dec 2026).
"""
import math
import sys

import numpy as np
from scipy import integrate

import core
from core import Dx, Dy, D2z, D2zb, laplacian, director, partner_pair, recovery, A_B_explicit
import examples as ex
import energy as en
from streamlines import even_streamlines

rng = np.random.default_rng(12345)
conj = np.conj
RESULTS = []                               # (passed, section, label, error, tol)


def check(label, err, tol):
    """record and print one test; err may be an array (its largest |value| is used)."""
    e = float(np.max(np.abs(err)))
    ok = bool(e <= tol)
    RESULTS.append((ok, label, e, tol))
    print('  [%s] %-86s max err %.1e  (tol %.0e)' % ('PASS' if ok else 'FAIL', label, e, tol))


def check_true(label, cond, info=''):
    ok = bool(np.all(cond))
    RESULTS.append((ok, label, 0.0, 0.0))
    print('  [%s] %-86s %s' % ('PASS' if ok else 'FAIL', label, info))


def note(text):
    print('  [NOTE] ' + text)


def section(title):
    print('\n' + '=' * 110 + '\n' + title + '\n' + '=' * 110)


def box_points(n, xlo, xhi, ylo, yhi):
    return rng.uniform(xlo, xhi, n), rng.uniform(ylo, yhi, n)


# =========================================================================================
section('1. Complex formulation: Eqs. (1)-(3)')
# =========================================================================================
# (a) for ANY planar vector F = (Fx, Fy):  2 d_z (Fx + i Fy) = div F + i curl F
Fx = lambda x, y: np.sin(x + 2*y) + x**2*y
Fy = lambda x, y: np.cos(x*y) - y**3
x, y = box_points(40, -1.5, 1.5, -1.5, 1.5)
lhs = D2z(lambda x, y: Fx(x, y) + 1j*Fy(x, y))(x, y)
rhs = (Dx(Fx)(x, y) + Dy(Fy)(x, y)) + 1j*(Dx(Fy)(x, y) - Dy(Fx)(x, y))
check('2 d_z (Fx + i Fy) = div F + i curl F  (generic vector field)', lhs - rhs, 1e-9)

TEXTURES = dict(ex.TABLE_I)
TEXTURES['x+y^2/2 (Fig. 4)'] = (lambda x, y: x + y**2/2, lambda x, y: 1 + 0*x)
for name, (th, lap_th) in TEXTURES.items():
    n = director(th)
    nx = lambda x, y, th=th: np.cos(th(x, y)); ny = lambda x, y, th=th: np.sin(th(x, y))
    x, y = box_points(40, -1.5, 1.5, -1.5, 1.5)
    t = th(x, y); tx, ty = Dx(th)(x, y), Dy(th)(x, y)
    w = D2z(n)                                            # w = 2 d_z n, by finite differences
    s_def = Dx(nx)(x, y) + Dy(ny)(x, y)                   # div n
    b_def = Dx(ny)(x, y) - Dy(nx)(x, y)                   # curl n
    check('[%s] Eq.(2): w = 2 d_z n = s + i b with s = div n, b = curl n' % name, w(x, y) - (s_def + 1j*b_def), 1e-7)
    check('[%s] Eq.(2): s = nperp.grad(theta), b = n.grad(theta)' % name,
          np.abs(s_def - (-np.sin(t)*tx + np.cos(t)*ty)) + np.abs(b_def - (np.cos(t)*tx + np.sin(t)*ty)), 1e-7)
    s_f = lambda x, y, w=w: np.real(w(x, y)); b_f = lambda x, y, w=w: np.imag(w(x, y))
    ns = np.cos(t)*Dx(s_f)(x, y) + np.sin(t)*Dy(s_f)(x, y)          # n.grad s
    pb = -np.sin(t)*Dx(b_f)(x, y) + np.cos(t)*Dy(b_f)(x, y)         # nperp.grad b
    check('[%s] Eq.(1): b^2 + s^2 + n.grad s - nperp.grad b = 0' % name, s_def**2 + b_def**2 + ns - pb, 1e-6)
    W2zb = D2zb(w)(x, y)                                  # 2 w_zbar
    check('[%s] Re(nbar 2w_zbar) = n.grad s - nperp.grad b' % name, np.real(conj(n(x, y))*W2zb) - (ns - pb), 1e-6)
    check('[%s] Eq.(3): |w|^2 + Re(nbar 2 w_zbar) = 0' % name, np.abs(w(x, y))**2 + np.real(conj(n(x, y))*W2zb), 1e-6)

# Table I caption: "residual of Eq. (3) below 3e-12 on a 201 x 201 grid".  With exact
# (hand-differentiated) derivatives of theta, 2 w_zbar is obtained by the product rule from
# w = i n (theta_x - i theta_y), and the residual of Eq. (3) is pure round-off.
DERIVS = {   # theta_x, theta_y, theta_xx, theta_xy, theta_yy
    'linear': lambda x, y: (1 + 0*x, 1 + 0*x, 0*x, 0*x, 0*x),
    'cubic':  lambda x, y: (3*x**2 + 4*x*y, 5 + 2*x**2, 6*x + 4*y, 4*x, 0*x),
    'trig':   lambda x, y: (-np.sin(x), np.cos(y), -np.cos(x), 0*x, -np.sin(y)),
    'gauss':  lambda x, y: tuple(c*np.exp(-(x**2 + (y - .5)**2)/5) for c in
                                 (-0.4*x, -0.4*(y - .5), -0.4 + 0.16*x**2, 0.16*x*(y - .5), -0.4 + 0.16*(y - .5)**2)),
}
G201 = np.linspace(-1, 1, 201); GX, GY = np.meshgrid(G201, G201)
for name, d in DERIVS.items():
    th = ex.TABLE_I[name][0]
    x, y = box_points(20, -1, 1, -1, 1)              # first make sure the hand derivatives are right
    fd = (Dx(th)(x, y), Dy(th)(x, y), Dx(Dx(th))(x, y), Dx(Dy(th))(x, y), Dy(Dy(th))(x, y))
    check('[%s] hand-coded derivatives of theta agree with finite differences' % name,
          max(np.max(np.abs(a - b)) for a, b in zip(d(x, y), fd)), 1e-6)
    tx, ty, txx, txy, tyy = d(GX, GY); n = np.exp(1j*th(GX, GY)); g = tx - 1j*ty
    w = 1j*n*g                                          # 2 d_z e^{i theta} = i n (theta_x - i theta_y)
    wx = 1j*(1j*tx*n)*g + 1j*n*(txx - 1j*txy)           # d_x w by the product rule
    wy = 1j*(1j*ty*n)*g + 1j*n*(txy - 1j*tyy)           # d_y w
    C = np.abs(w)**2 + np.real(conj(n)*(wx + 1j*wy))
    check('[%s] Table I: residual of Eq.(3) on a 201x201 grid of [-1,1]^2 below 3e-12' % name, C, 3e-12)
    check('[%s] Table I: Laplacian column = theta_xx + theta_yy' % name, ex.TABLE_I[name][1](GX, GY) - (txx + tyy), 1e-12)

# =========================================================================================
section('2. Algebraic recovery and two branches: Eqs. (4)-(6), Table I, Fig. 1')
# =========================================================================================
for name, (th, lap_th) in TEXTURES.items():
    n = director(th); w = D2z(n); W = D2zb(w)
    x, y = box_points(40, -1.5, 1.5, -1.5, 1.5)
    L = laplacian(th)(x, y)
    check('[%s] Eq.(4): nbar 2w_zbar = -|w|^2 + i Lap(theta)' % name,
          conj(n(x, y))*W(x, y) - (-np.abs(w(x, y))**2 + 1j*L), 1e-6)
    check('[%s] Table I: Lap(theta) column equals the true Laplacian' % name, lap_th(x, y) - L, 1e-6)
    R2 = np.abs(W(x, y))**2 - np.abs(w(x, y))**4
    check('[%s] Eq.(5): R^2 = |2w_zbar|^2 - |w|^4 = (Lap theta)^2   (relative error)' % name,
          (R2 - L**2)/(1 + np.abs(w(x, y))**4), 1e-8)
    if name != 'linear':
        ok = np.abs(L) > 1e-2                     # away from the curves R = 0, where the sign is ambiguous
        R, ne, no = recovery(w(x[ok], y[ok]), W(x[ok], y[ok]))
        sig = -np.sign(L[ok])
        check('[%s] Eq.(6): n_sigma = n_e + sigma n_o with sigma = -sgn(Lap theta) gives back n' % name,
              ne + sig*no - n(x[ok], y[ok]), 1e-5)
    else:
        ne = -np.abs(w(x, y))**2/conj(W(x, y))
        check('[linear] Table I: R = 0, the branches coalesce and n = n_e', ne - n(x, y), 1e-6)
    s_f = lambda x, y, w=w: np.real(w(x, y)); b_f = lambda x, y, w=w: np.imag(w(x, y))
    gs = Dx(s_f)(x, y) + 1j*Dy(s_f)(x, y); Jgb = -Dy(b_f)(x, y) + 1j*Dx(b_f)(x, y)
    check('[%s] text after Eq.(6): 2w_zbar represents grad s + J grad b' % name, W(x, y) - (gs + Jgb), 1e-6)

# Fig. 1: theta = cos x + sin y has Lap(theta) = -theta; the two labels sit in the right regions
x, y = box_points(30, -3, 3, -3, 3)
check('Fig.1: Lap(theta) = -theta for theta = cos x + sin y', laplacian(ex.theta_fig1)(x, y) + ex.theta_fig1(x, y), 1e-6)
check_true('Fig.1: label "sigma=+1" at (0, 0.62) lies where -sgn(Lap theta) = +1', ex.theta_fig1(0.0, 0.62) > 0)
check_true('Fig.1: label "sigma=-1" at (-2.15, -0.75) lies where -sgn(Lap theta) = -1', ex.theta_fig1(-2.15, -0.75) < 0)

# The spurious second root of n = e^{i z zbar} (text before Eq. (7))
x, y = box_points(30, -1.5, 1.5, -1.5, 1.5)
nfun = lambda x, y: np.exp(1j*(x**2 + y**2))
n, w_cl, other, res_cl = ex.spurious_demo(x, y)
w = D2z(nfun); W = D2zb(w)
check('e^{i z zbar}: w = 2 i zbar e^{i z zbar}', w(x, y) - w_cl, 1e-9)
R, ne, no = recovery(w(x, y), W(x, y))
check('e^{i z zbar}: R = 4', R - 4, 1e-6)
check('e^{i z zbar}: second root = [(z zbar - i)/(z zbar + i)] e^{i z zbar}, unit modulus',
      np.abs(ne + no - other) + np.abs(np.abs(other) - 1), 1e-6)
other_f = lambda x, y: ex.spurious_demo(x, y)[2]
check('e^{i z zbar}: 2 d_z(second root) - w = 4 zbar e^{izz}(z zbar + 2i)/(z zbar + i)^2', D2z(other_f)(x, y) - w(x, y) - res_cl, 1e-8)

# =========================================================================================
section('3. A(w), B(w) and the closed equation A^2 = B^2: Eqs. (7)-(9)')
# =========================================================================================
def AB_both(wfun, x, y):
    """A, B from their definitions (7) [finite differences of n_e, n_o] and from Eqs. (8)-(9)."""
    wb = lambda x, y: conj(wfun(x, y))
    W2zb = D2zb(wfun); W2bz = D2z(wb)
    ne = lambda x, y: -np.abs(wfun(x, y))**2/W2bz(x, y)
    Rf = lambda x, y: np.sqrt(np.abs(W2zb(x, y))**2 - np.abs(wfun(x, y))**4)
    no = lambda x, y: 1j*Rf(x, y)/W2bz(x, y)
    A_def = wfun(x, y) - D2z(ne)(x, y); B_def = D2z(no)(x, y)
    A_ex, B_ex = A_B_explicit(wfun(x, y), D2z(wfun)(x, y), W2zb(x, y), W2bz(x, y), D2z(D2z(wb))(x, y), laplacian(wfun)(x, y))
    return A_def, B_def, A_ex, B_ex

cub = lambda x, y: np.exp(1j*ex.TABLE_I['cubic'][0](x, y))*1j*((3*x**2 + 4*x*y) - 1j*(5 + 2*x**2))   # w of the cubic texture
x, y = box_points(40, -0.4, 1.6, -0.4, 1.6)
keep = np.abs(6*x + 4*y) > 0.5                       # stay away from the curve R = |6x + 4y| = 0
x, y = x[keep][:16], y[keep][:16]
A_d, B_d, A_e, B_e = AB_both(cub, x, y)
check('[cubic] Eq.(8) explicit A equals the definition w - 2 d_z n_e', A_d - A_e, 1e-5)
check('[cubic] Eq.(9) explicit B equals the definition 2 d_z n_o', B_d - B_e, 1e-5)
check('[cubic] physical branch: A = sigma B with sigma = -sgn(6x + 4y)', A_d + np.sign(6*x + 4*y)*B_d, 1e-5)
check('[cubic] closed equation A^2 = B^2', A_d**2 - B_d**2, 1e-4)
check_true('[cubic] B != 0, so the director is unique (Fig. 5, test (iii))', np.abs(B_d) > 1e-2, 'min|B| = %.3f' % np.abs(B_d).min())

for name, wfun, box in [('pair f = e^{zbar}', ex.w_exp, (-3, 0.4, -3, 3)),
                        ('pair f = zbar/2', lambda x, y: ex.w_linear_polar(np.hypot(x, y), np.arctan2(y, x)), (0.6, 2.6, 0.6, 2.6))]:
    x, y = box_points(12, *box)
    A_d, B_d, A_e, B_e = AB_both(wfun, x, y)
    check('[%s] A = 0 and B = 0 (both roots are directors: a partner pair)' % name, np.abs(A_d) + np.abs(B_d), 1e-5)
    check('[%s] Eqs.(8)-(9) agree with the definitions' % name, np.abs(A_d - A_e) + np.abs(B_d - B_e), 1e-4)

# the no-partner texture: B != 0 and n = n_e + (A/B) n_o recovers n_1, with A/B = -1
th1 = lambda x, y: x + y**2/2
w1 = lambda x, y: (y + 1j)*np.exp(1j*th1(x, y))
x, y = box_points(12, -1.5, 1.5, -1.5, 1.5)
A_d, B_d, A_e, B_e = AB_both(w1, x, y)
W = D2zb(w1)(x, y); R, ne, no = recovery(w1(x, y), W)
check('[theta_1 = x + y^2/2] Fig. 5 test (iii): n = n_e + (A/B) n_o gives back n_1, with A/B = -1',
      np.abs(ne + (A_d/B_d)*no - np.exp(1j*th1(x, y))) + np.abs(A_d/B_d + 1), 1e-5)

# =========================================================================================
section('4. Partner directors: Eqs. (10)-(14), Fig. 2')
# =========================================================================================
GENS = {   # name: (f on grids, exact d_z(conj f), closed-form w used in the figures)
    'zbar/2':      (ex.f_linear, lambda x, y: 0.5 + 0*x, lambda x, y: ex.w_linear_polar(np.hypot(x, y), np.arctan2(y, x))),
    'e^{zbar}':    (ex.f_exp, lambda x, y: np.exp(x + 1j*y), ex.w_exp),
    'cos(zbar)/2': (ex.f_cos, lambda x, y: -0.5*np.sin(x + 1j*y), lambda x, y: ex.w_cos(x, y)[0]),
    '2/zbar':      (ex.f_annulus, lambda x, y: -2/(x + 1j*y)**2, lambda x, y: ex.annulus_pair(x, y)[2]),
}
def sample(name, k):
    if name == 'zbar/2':
        r = rng.uniform(0.3, 3.7, k); p = rng.uniform(0, 2*np.pi, k); return r*np.cos(p), r*np.sin(p)
    if name == 'e^{zbar}':
        return box_points(k, -4, 0.6, -np.pi, np.pi)
    if name == 'cos(zbar)/2':
        x, y = box_points(4*k, -2.5, 2.5, -2, 2); keep = np.abs(ex.f_cos(x, y)) > 0.1
        return x[keep][:k], y[keep][:k]
    r = rng.uniform(1.45, 2.2, k); p = rng.uniform(0, 2*np.pi, k); return r*np.cos(p), r*np.sin(p)

for name, (fgrid, dzfbar, wclosed) in GENS.items():
    x, y = sample(name, 30)
    F = fgrid(x, y); a = np.abs(F)
    check_true('[f = %s] sample points lie inside 0 < |f| < 2' % name, (a > 0) & (a < 2))
    n1f = lambda x, y, fgrid=fgrid: partner_pair(fgrid(x, y))[0]
    n2f = lambda x, y, fgrid=fgrid: partner_pair(fgrid(x, y))[1]
    n1, n2 = n1f(x, y), n2f(x, y)
    check('[f = %s] f is anti-holomorphic: 2 d_z f = 0' % name, D2z(fgrid)(x, y), 1e-8)
    check('[f = %s] d_z(conj f) (finite differences) equals its exact value' % name,
          0.5*D2z(lambda x, y, fgrid=fgrid: conj(fgrid(x, y)))(x, y) - dzfbar(x, y), 1e-9)
    check('[f = %s] Eq.(10): |n1| = |n2| = 1 and n1 - n2 = f' % name,
          np.abs(np.abs(n1) - 1) + np.abs(np.abs(n2) - 1) + np.abs(n1 - n2 - F), 1e-12)
    m = n1 + n2
    check('[f = %s] chord geometry: |m|^2 + |f|^2 = 4 and Re(mbar f) = 0 (m perpendicular to f)' % name,
          np.abs(np.abs(m)**2 + a**2 - 4) + np.abs(np.real(conj(m)*F)), 1e-12)
    check('[f = %s] text after Eq.(10): n2 = -(f/fbar) conj(n1)' % name, n2 + F/conj(F)*conj(n1), 1e-12)
    w1n, w2n = D2z(n1f)(x, y), D2z(n2f)(x, y)
    check('[f = %s] both directors have the same curvature: 2 d_z n1 = 2 d_z n2' % name, w1n - w2n, 1e-7)
    check('[f = %s] Eq.(11): w = -2i f^2 d_z(fbar)/(|f|^3 sqrt(4 - |f|^2))' % name,
          w1n - ex.w_general(F, 0.5*D2z(lambda x, y, fgrid=fgrid: conj(fgrid(x, y)))(x, y)), 1e-7)
    check('[f = %s] closed-form w used in the figures (Eqs. (15)-(17), annulus) equals 2 d_z n1' % name,
          w1n - wclosed(x, y), 1e-7)
    # Eq. (12): the candidate partner is the reflection of n1 about the axis of Lap n1
    Ln1 = laplacian(n1f)(x, y); alpha = np.angle(Ln1)
    check('[f = %s] Eq.(12): n2 = (w_zbar/wbar_z) conj(n1) = e^{2 i alpha} conj(n1), alpha = Arg(Lap n1)' % name,
          n2 - np.exp(2j*alpha)*conj(n1), 1e-6)
    d = np.mod(alpha - np.angle(m), np.pi); d = np.minimum(d, np.pi - d)
    check('[f = %s] Fig. 2: the axis alpha is parallel to m = n1 + n2' % name, d, 1e-6)
    # Eq. (13): the test expression reduces to f
    n1b = lambda x, y, n1f=n1f: conj(n1f(x, y))
    ratio = D2z(D2zb(n1f))(x, y)/D2z(D2zb(n1b))(x, y)
    check('[f = %s] Eq.(13): d_z d_zbar n1 / d_z d_zbar conj(n1) = -f/fbar, so the test expression = f' % name,
          np.abs(ratio + F/conj(F)) + np.abs(n1 - ratio*conj(n1) - F), 1e-5)
    # Eq. (14): theta_1 = phi + beta, theta_2 = phi + pi - beta, Lap theta_1 = -Lap theta_2 = Lap beta
    beta = np.arccos(a/2); phi = np.angle(F)
    check('[f = %s] Fig. 2 / Eq.(14): |f|/2 = cos(beta), theta1 = phi + beta, theta2 = phi + pi - beta' % name,
          np.abs(n1 - np.exp(1j*(phi + beta))) + np.abs(n2 - np.exp(1j*(phi + np.pi - beta))), 1e-12)
    lap1, lap2, lapb = [], [], []
    for xi, yi in zip(x[:12], y[:12]):
        ref1, ref2 = n1f(xi, yi), n2f(xi, yi)                # local continuous angles around the point
        lap1.append(laplacian(lambda X, Y: np.angle(n1f(X, Y)/ref1))(xi, yi))
        lap2.append(laplacian(lambda X, Y: np.angle(n2f(X, Y)/ref2))(xi, yi))
        lapb.append(laplacian(lambda X, Y: np.arccos(np.abs(fgrid(X, Y))/2))(xi, yi))
    lap1, lap2, lapb = map(np.array, (lap1, lap2, lapb))
    check('[f = %s] Eq.(14): Lap theta1 = -Lap theta2 = Lap beta' % name, np.abs(lap1 + lap2) + np.abs(lap1 - lapb), 1e-5)
    check_true('[f = %s] partners lie on opposite branches: sgn(Lap theta1) = -sgn(Lap theta2)' % name,
               np.sign(lap1) == -np.sign(lap2))
    wfun = lambda x, y, n1f=n1f: D2z(n1f)(x, y)
    xs_, ys_ = x[:12], y[:12]
    wv = wfun(xs_, ys_); Wzb = D2zb(wfun)(xs_, ys_)
    R, ne, no = recovery(wv, Wzb)
    n_plus = np.where(lap1 < 0, n1f(xs_, ys_), n2f(xs_, ys_)); n_minus = np.where(lap1 < 0, n2f(xs_, ys_), n1f(xs_, ys_))
    wbar_z = 0.5*conj(Wzb)
    check('[f = %s] Eq.(14): n_+ - n_- = 2 n_o = i R / wbar_z' % name, n_plus - n_minus - 1j*R/wbar_z, 1e-5)

# =========================================================================================
section('5. Examples: Eqs. (15)-(18), Figs. 3-4')
# =========================================================================================
# f = zbar/2
r = rng.uniform(0.2, 3.9, 30); p = rng.uniform(-np.pi, np.pi, 30); x, y = r*np.cos(p), r*np.sin(p)
n1, n2 = partner_pair(ex.f_linear(x, y))
check('Eq.(15): n_{1,2} = e^{-i phi}(+-r/4 + i sqrt(1 - r^2/16))',
      np.abs(n1 - np.exp(-1j*p)*(r/4 + 1j*np.sqrt(1 - r**2/16))) + np.abs(n2 - np.exp(-1j*p)*(-r/4 + 1j*np.sqrt(1 - r**2/16))), 1e-12)
wl = ex.w_linear_polar(r, p)
check('Eq.(15): s = -4 sin(2phi)/(r sqrt(16-r^2)), b = -4 cos(2phi)/(r sqrt(16-r^2))',
      np.abs(wl.real + 4*np.sin(2*p)/(r*np.sqrt(16 - r**2))) + np.abs(wl.imag + 4*np.cos(2*p)/(r*np.sqrt(16 - r**2))), 1e-12)
n1, n2 = partner_pair(ex.f_linear(2*np.sqrt(2)*np.cos(p), 2*np.sqrt(2)*np.sin(p)))
check('f = zbar/2: perpendicular on r = 2 sqrt2 (n1.n2 = 0)', np.real(n1*conj(n2)), 1e-12)
n1, n2 = partner_pair(ex.f_linear(3.999999*np.cos(p), 3.999999*np.sin(p)))
check('f = zbar/2: antiparallel as r -> 4 (n1.n2 -> -1)', np.real(n1*conj(n2)) + 1, 1e-5)
check('f = zbar/2: w diverges as 1/r at the origin (r|w| -> 1)', 1e-6*np.abs(ex.w_linear_polar(1e-6, p)) - 1, 1e-10)
# f = e^{zbar}
x, y = box_points(30, -4, 0.65, -np.pi, np.pi)
n1, n2 = partner_pair(ex.f_exp(x, y))
check('Eq.(16): n_{1,2} = (1/2) e^{-iy}(+-e^x + i sqrt(4 - e^{2x}))',
      np.abs(n1 - 0.5*np.exp(-1j*y)*(np.exp(x) + 1j*np.sqrt(4 - np.exp(2*x)))) +
      np.abs(n2 - 0.5*np.exp(-1j*y)*(-np.exp(x) + 1j*np.sqrt(4 - np.exp(2*x)))), 1e-12)
s_e, b_e = ex.sb_exp(x, y)
check('Eq.(16): s = Re w and b = Im w as used in Fig. 3(f),(g)', np.abs(s_e - ex.w_exp(x, y).real) + np.abs(b_e - ex.w_exp(x, y).imag), 1e-12)
check_true('f = e^{zbar}: |f| = e^x <= 0.14 for x <= -2 (text: "nearly coincide")', np.exp(-2) <= 0.14, '(e^-2 = %.4f)' % np.exp(-2))
n1, n2 = partner_pair(ex.f_exp(np.log(np.sqrt(2)) + 0*y, y))
check('f = e^{zbar}: perpendicular on the line x = ln sqrt2', np.real(n1*conj(n2)), 1e-12)
# f = cos(zbar)/2
x, y = box_points(40, -6, 6, -2, 2)
check('f = cos(zbar)/2: |f|^2 = (cos 2x + cosh 2y)/8', np.abs(ex.f_cos(x, y))**2 - (np.cos(2*x) + np.cosh(2*y))/8, 1e-12)
xs = np.linspace(-np.pi, np.pi, 20001)
yb = 0.5*np.arccosh(32 - np.cos(2*xs))                  # the curve |f| = 2
note('f = cos(zbar)/2: the edge |f| = 2 of the domain is the wavy curve cosh 2y = 32 - cos 2x, with |y| between '
     '%.4f and %.4f.  The paper writes "|y| <~ 2.08"; "the strip |y| < 2.06" would be exact.' % (yb.min(), yb.max()))
check_true('f = cos(zbar)/2: the window |y| <= 2 of Fig. 3 lies inside |f| < 2', 2.0 < yb.min(), '(max |f| on the window = %.4f)'
           % np.sqrt((1 + np.cosh(4))/8))
check('f = cos(zbar)/2: zeros of f at z = pi/2 + k pi', ex.f_cos(np.pi/2 + np.pi*np.arange(-3, 4), 0*np.arange(7)), 1e-15)
# windows of Fig. 3 inside the domains
XX, YY = np.meshgrid(np.linspace(-4, 4, 401), np.linspace(-4, 4, 401)); inside = np.hypot(XX, YY) < 4
check_true('Fig. 3 row 1: |f| < 2 on the drawn disk r < 4', np.abs(ex.f_linear(XX, YY))[inside].max() < 2)
XX, YY = np.meshgrid(np.linspace(-4, math.log(2) - 1e-4, 300), np.linspace(-np.pi, np.pi, 400))
check_true('Fig. 3 row 2: |f| < 2 on the window -4 <= x < ln 2', np.abs(ex.f_exp(XX, YY)).max() < 2)
XX, YY = np.meshgrid(np.linspace(-2.6, 2.6, 420), np.linspace(-2, 2, 330))
check_true('Fig. 3 row 3: |f| < 2 on the window |y| <= 2', np.abs(ex.f_cos(XX, YY)).max() < 2)
gamma = np.angle(partner_pair(ex.f_exp(x*0 - 1, y))[0]/partner_pair(ex.f_exp(x*0 - 1, y))[1])
check('Fig. 3 caption: |f| = |n1 - n2| = 2 sin(gamma/2), gamma = angle between n1 and n2',
      np.abs(ex.f_exp(x*0 - 1, y)) - 2*np.sin(np.abs(gamma)/2), 1e-12)

# no partner: theta_1 = x + y^2/2
x, y = box_points(40, -2, 2, -2, 2)
N1, W1, NALG, RES, CHORD = ex.no_partner(x, y)
n1f = lambda x, y: np.exp(1j*(x + y**2/2))
w1f = D2z(n1f)
check('No partner: w_1 = 2 d_z n_1 = (y + i) e^{i theta_1}', w1f(x, y) - W1, 1e-9)
R, ne, no = recovery(w1f(x, y), D2zb(w1f)(x, y))
check('No partner: R = 1 everywhere', R - 1, 1e-6)
check('No partner: n_1 is the sigma = -1 root, and the other root is n_alg = e^{i th}(1+y^2-i)/(1+y^2+i)',
      np.abs(ne - no - N1) + np.abs(ne + no - NALG), 1e-6)
check('No partner: |n_alg| = 1', np.abs(NALG) - 1, 1e-12)
nalg_f = lambda x, y: ex.no_partner(x, y)[2]
check('Eq.(18): 2 d_z n_alg - w_1 = 2 e^{i th}[(1+y^2+3y) + i(1-y-y^3)]/(1+y^2+i)^2', D2z(nalg_f)(x, y) - w1f(x, y) - RES, 1e-8)
check('Fig. 4(e): gray level |n_1 - n_alg| = 2/sqrt((1+y^2)^2 + 1)', np.abs(N1 - NALG) - CHORD, 1e-12)
roots = np.roots([1, 3, 1])                               # zeros of the real bracket y^2 + 3y + 1
check_true('Eq.(18): the two brackets have no common real zero (imaginary bracket at the real roots: %s)'
           % np.round(1 - roots - roots**3, 3), np.abs(1 - roots - roots**3) > 1)
yy = np.linspace(-2, 2, 400001)
check_true('Fig. 4: the residual vanishes nowhere on the window', np.abs(ex.no_partner(0*yy, yy)[3]).min() > 0.1,
           '(min |residual| = %.3f)' % np.abs(ex.no_partner(0*yy, yy)[3]).min())

# =========================================================================================
section('6. Classification (Fig. 5)')
# =========================================================================================
wuni = lambda x, y: (0.7 - 0.3j) + 0*x                  # uniform nonzero splay and bend
x, y = box_points(10, -1, 1, -1, 1)
R2 = np.abs(D2zb(wuni)(x, y))**2 - np.abs(wuni(x, y))**4
check_true('test (ii): uniform w != 0 has 2 w_zbar = 0, so R^2 = -|w|^4 < 0 and no director exists',
           np.allclose(R2, -abs(0.7 - 0.3j)**4), '(R^2 = %.4f)' % R2.max())

# =========================================================================================
section('7. Structure of the compatibility equations: the 1D example, Eq. (19)')
# =========================================================================================
a_, c_ = 1.0, 4.0
s = lambda x: 1/np.sqrt(a_ - 2*c_*x); sp = lambda x: c_*s(x)**3
Rr = lambda x: np.sqrt(sp(x)**2 - s(x)**4)
# five-point stencils: s varies on the scale (a/2c - x), which is only 0.01 near the right end
d1 = lambda F, x, h=1e-4: (-F(x + 2*h) + 8*F(x + h) - 8*F(x - h) + F(x - 2*h))/(12*h)
d2 = lambda F, x, h=1e-4: (-F(x + 2*h) + 16*F(x + h) - 30*F(x) + 16*F(x - h) - F(x - 2*h))/(12*h**2)
xl, xr = a_/(2*c_) - c_/2, a_/(2*c_)
xs = np.linspace(xl + 1e-2, xr - 1e-2, 9)
check('s = (a - 2cx)^{-1/2} solves s s\'\' = 3 s\'^2 and s\' = c s^3   (relative error)',
      np.abs(s(xs)*d2(s, xs)/(3*d1(s, xs)**2) - 1) + np.abs(d1(s, xs)/sp(xs) - 1), 1e-5)
check('F1 = d/dx(-s^2/s\') - s = 0 on this family   (relative error)', d1(lambda x: -s(x)**2/sp(x), xs)/s(xs) - 1, 1e-8)
check_true('R > 0 exactly on a/2c - c/2 < x < a/2c', (sp(xs)**2 - s(xs)**4 > 0).all() and abs(sp(xl)**2 - s(xl)**4) < 1e-9)
for sg in (+1, -1):
    check('sigma = %+d: F2 = sigma d/dx(R/s\') = sigma (c^2 - a + 2cx)^{-1/2}' % sg,
          sg*d1(lambda x: Rr(x)/sp(x), xs) - sg/np.sqrt(c_**2 - a_ + 2*c_*xs), 1e-6)
    nn = lambda x: (-s(x)**2 + 1j*sg*Rr(x))/sp(x)
    check('sigma = %+d: n = [-(a-2cx)^{1/2} + i sigma (c^2-a+2cx)^{1/2}]/c' % sg,
          nn(xs) - (-np.sqrt(a_ - 2*c_*xs) + 1j*sg*np.sqrt(c_**2 - a_ + 2*c_*xs))/c_, 1e-12)
    check('sigma = %+d: n turns from -1 to i sigma across the interval (a quarter turn)' % sg,
          np.abs(nn(xl + 1e-12) + 1) + np.abs(nn(xr - 1e-12) - 1j*sg), 1e-4)
kap, d0 = 1.5, 2.0
si = lambda x: 1/(d0 - kap*x); spi = lambda x: kap*si(x)**2; Ri = lambda x: np.sqrt(spi(x)**2 - si(x)**4)
xi = np.array([-3, -1, 0.5, 1.0])
mu = Ri(xi)/spi(xi)
check('simple-pole family s = (d - kappa x)^{-1}: R/s\' = mu is constant, so F2 = 0', d1(lambda x: Ri(x)/spi(x), xi), 1e-9)
check('simple-pole family: |kappa| = (1 - mu^2)^{-1/2}', kap - (1 - mu**2)**-0.5, 1e-12)
check('simple-pole family: F1 = d/dx(-1/kappa) - s = -s', d1(lambda x: -si(x)**2/spi(x), xi) - si(xi) + si(xi), 1e-8)

# =========================================================================================
section('8. The toy model: Eqs. (20)-(21)')
# =========================================================================================
yfun = lambda x, t: np.sin(1.3*x + 0.7*t) + 0.4*x**2*t - 0.2*t**3     # any displacement y(x, t)
x, t = box_points(20, -1, 1, -1, 1)
s_y = Dx(yfun); b_y = lambda x, t: Dy(yfun)(x, t) + x*yfun(x, t)           # s = y_x, b = (d_t + x) y
yrec = lambda x, t: Dx(b_y)(x, t) - Dy(s_y)(x, t) - x*s_y(x, t)
check('y_rec = b_x - s_t - x s reconstructs y', yrec(x, t) - yfun(x, t), 1e-6)
sA = lambda x, t: np.cos(x - 2*t) + x*t**2                                # an ARBITRARY pair (s, b),
bA = lambda x, t: np.sin(x*t) + 0.3*x**3                                  # not coming from any y
yr = lambda x, t: Dx(bA)(x, t) - Dy(sA)(x, t) - x*sA(x, t)
F1 = lambda x, t: Dx(yr)(x, t) - sA(x, t)                                 # D_x y_rec - s
F2 = lambda x, t: Dy(yr)(x, t) + x*yr(x, t) - bA(x, t)                    # D_t y_rec - b
bxx, stx = Dx(Dx(bA))(x, t), Dx(Dy(sA))(x, t)
bxt, stt = Dx(Dy(bA))(x, t), Dy(Dy(sA))(x, t)
check('Eq.(20): F1 = b_xx - s_tx - 2s - x s_x', F1(x, t) - (bxx - stx - 2*sA(x, t) - x*Dx(sA)(x, t)), 1e-6)
check('Eq.(20): F2 = b_xt + x b_x - s_tt - 2x s_t - x^2 s - b',
      F2(x, t) - (bxt + x*Dx(bA)(x, t) - stt - 2*x*Dy(sA)(x, t) - x**2*sA(x, t) - bA(x, t)), 1e-6)
DtF1 = lambda x, t: Dy(F1)(x, t) + x*F1(x, t)
check('identity D_x F2 - D_t F1 = 0 for an arbitrary (s, b)', Dx(F2)(x, t) - DtF1(x, t), 1e-4)
gfun = lambda x, t: np.exp(0.3*x)*np.cos(t + x**2)
check('[D_x, D_t] = 1, with D_t = d_t + x', Dx(lambda x, t: Dy(gfun)(x, t) + x*gfun(x, t))(x, t)
      - (Dy(Dx(gfun))(x, t) + x*Dx(gfun)(x, t)) - gfun(x, t), 1e-7)
xx = np.linspace(0.5, 2, 7)
F1p = (0 - 0 - 2/xx**2 - xx*(-2/xx**3)); F2p = -xx**2*(1/xx**2)          # b = 0, s = x^{-2}
check('independence: b = 0, s = x^{-2} gives F1 = 0 ...', F1p, 1e-14)
check_true('... but F2 = -1 != 0', np.allclose(F2p, -1))
xi_x, xi_t = 0.8, -1.7
sym = -np.array([[-xi_x*xi_t, xi_x**2], [-xi_t**2, xi_x*xi_t]])
direct = np.array([[-(1j*xi_t)*(1j*xi_x), (1j*xi_x)**2], [-(1j*xi_t)**2, (1j*xi_x)*(1j*xi_t)]]).real   # rows: F1, F2; columns: s, b
check('Eq.(21): principal symbol of (F1, F2) and det = 0', np.abs(sym - direct).max() + abs(np.linalg.det(sym)), 1e-12)

# =========================================================================================
section('9. Principal symbol of the director equations: Eqs. (22)-(25)')
# =========================================================================================
for _ in range(6):
    wv = rng.normal() + 1j*rng.normal(); W = 3*(rng.normal() + 1j*rng.normal())
    q, p = abs(wv)**2, abs(W)**2
    if p <= q**2: continue
    R = np.sqrt(p - q**2); Wbz = conj(W); w2z = rng.normal() + 1j*rng.normal()
    calA = 1j/(2*R); calB = W**2*(2*R*q - 1j*(p - 2*q**2))/(2*R*p**2)
    # Phi_+ = B - A is linear in (Lap w, (2 d_z)^2 wbar): read off the two coefficients
    phi = lambda lapw, wbzz: (lambda A, B: B - A)(*A_B_explicit(wv, w2z, W, Wbz, wbzz, lapw))
    cA = phi(1.0, 0.0) - phi(0.0, 0.0); cB = phi(0.0, 1.0) - phi(0.0, 0.0)
    check('Eq.(22): coefficients of Lap w and (2d_z)^2 wbar in Phi_+ = B - A are calA and calB',
          np.abs(cA - calA) + np.abs(cB - calB), 1e-12)
    check('Eq.(25): |calA|^2 = |calB|^2 = 1/(4 R^2), hence det sigma_2 = 0',
          np.abs(abs(calA)**2 - 1/(4*R**2)) + np.abs(abs(calB)**2 - 1/(4*R**2)), 1e-12)
# delta R = (P0 v + Q0 vbar)/(2 R0) for a real background solution and a perturbation v
w0 = cub; v = lambda x, y: 0.3*np.sin(x + 2j*y) + 0.2*x*y
x, y = box_points(10, 0.2, 1.2, 0.2, 1.2); eps = 1e-4
Rof = lambda wf: np.sqrt(np.abs(D2zb(wf)(x, y))**2 - np.abs(wf(x, y))**4)
Rat = lambda e: Rof(lambda x, y: w0(x, y) + e*v(x, y))
dR_fd = (-Rat(2*eps) + 8*Rat(eps) - 8*Rat(-eps) + Rat(-2*eps))/(12*eps)
W0 = w0(x, y); W0zb = D2zb(w0)(x, y); W0bz = conj(W0zb)
P0v = W0bz*D2zb(v)(x, y) - 2*np.abs(W0)**2*conj(W0)*v(x, y)
Q0vb = W0zb*D2z(lambda x, y: conj(v(x, y)))(x, y) - 2*np.abs(W0)**2*W0*conj(v(x, y))
dR_formula = (P0v + Q0vb)/(2*Rof(w0))
check('text after Eq.(22): delta R = (P0 v + Q0 vbar)/(2 R0)   (relative error; |delta R| ~ %.0f)' % np.abs(dR_formula).mean(),
      (dR_fd - dR_formula)/np.abs(dR_formula), 1e-7)
check('change of variables (ds, db) -> (v, vbar) has determinant -2i', np.linalg.det(np.array([[1, 1j], [1, -1j]])) + 2j, 1e-14)
xi = np.array([0.6, -1.1]); zeta = xi[0] + 1j*xi[1]
pw = lambda x, y: np.exp(1j*(xi[0]*x + xi[1]*y))
x, y = box_points(6, -1, 1, -1, 1)
check('Eq.(24): Lap -> -|zeta|^2, (2d_zbar)^2 -> -zeta^2, (2d_z)^2 -> -zetabar^2 on plane waves',
      np.abs(laplacian(pw)(x, y) + abs(zeta)**2*pw(x, y)) + np.abs(D2zb(D2zb(pw))(x, y) + zeta**2*pw(x, y))
      + np.abs(D2z(D2z(pw))(x, y) + conj(zeta)**2*pw(x, y)), 1e-7)

# =========================================================================================
section('10. Constraint propagation: Eq. (26)')
# =========================================================================================
thA = lambda x, y: 0.5*x**2 - np.sin(y) + 0.3*x*y; phA = lambda x, y: np.cos(x + y**2)
x, y = box_points(10, -1, 1, -1, 1); t = thA(x, y)
Dpar = lambda F, th: (lambda x, y: np.cos(th(x, y))*Dx(F)(x, y) + np.sin(th(x, y))*Dy(F)(x, y))
Dperp = lambda F, th: (lambda x, y: -np.sin(th(x, y))*Dx(F)(x, y) + np.cos(th(x, y))*Dy(F)(x, y))
lhs = Dpar(Dperp(phA, thA), thA)(x, y) - Dperp(Dpar(phA, thA), thA)(x, y)
rhs = -Dpar(thA, thA)(x, y)*Dpar(phA, thA)(x, y) - Dperp(thA, thA)(x, y)*Dperp(phA, thA)(x, y)
check('commutator [D_par, D_perp] phi = -(D_par theta) D_par phi - (D_perp theta) D_perp phi', lhs - rhs, 1e-6)
wA = lambda x, y: 0.4 + 0.3*x - 0.2j*y + 0.5j*x*y + 0.25*x**2 + 0.1j*(x + 1j*y)**3     # an ARBITRARY w
x, y = box_points(10, -0.5, 0.5, -0.5, 0.5)
Wf = D2zb(wA); Wbzf = D2z(lambda x, y: conj(wA(x, y)))
Rf = lambda x, y: np.sqrt(np.abs(Wf(x, y))**2 - np.abs(wA(x, y))**4)
for sg in (+1, -1):
    nrec = lambda x, y, sg=sg: (-np.abs(wA(x, y))**2 + 1j*sg*Rf(x, y))/Wbzf(x, y)
    th = lambda x, y, sg=sg: np.angle(nrec(x, y))
    s_ = lambda x, y: np.real(wA(x, y)); b_ = lambda x, y: np.imag(wA(x, y))
    F1 = lambda x, y, nrec=nrec: np.real(D2z(nrec)(x, y)) - s_(x, y)
    F2 = lambda x, y, nrec=nrec: np.imag(D2z(nrec)(x, y)) - b_(x, y)
    ident = Dpar(F1, th)(x, y) - Dperp(F2, th)(x, y) + 2*s_(x, y)*F1(x, y) + 2*b_(x, y)*F2(x, y) + F1(x, y)**2 + F2(x, y)**2
    check('Eq.(26) for an arbitrary w (F1, F2 of order %.1f), sigma = %+d' % (np.abs(F1(x, y)).mean(), sg), ident, 1e-4)

# =========================================================================================
section('11. Energetics: Eqs. (27)-(30), the three examples, Fig. 6')
# =========================================================================================
for _ in range(5):
    wv, wr = rng.normal(size=2) @ [1, 1j], rng.normal(size=2) @ [1, 1j]
    Ks, Kb = rng.uniform(0.1, 3, 2); lam = (Ks - Kb)/(Ks + Kb)
    check('Eq.(27): Ks(s-s0)^2 + Kb(b-b0)^2 = A_el[|w-wref|^2 + lam Re(w-wref)^2]',
          en.energy_density(wv.real, wv.imag, wr.real, wr.imag, Ks, Kb) - en.energy_density_complex(wv, wr, Ks, Kb), 1e-12)
    G = en.stress(wv, wr, lam)
    check('Eq.(29): G = conj(w-wref) + lam(w-wref) = (1+lam)(s-s0) - i(1-lam)(b-b0)',
          G - ((1 + lam)*(wv - wr).real - 1j*(1 - lam)*(wv - wr).imag), 1e-12)

# ---- the general variation formulas (28), on a generic texture with a VARYING reference
#      curvature and unequal moduli; D = unit square, eta vanishes on its boundary.
Ks, Kb = 1.7, 0.6; A_el, lam = (Ks + Kb)/2, (Ks - Kb)/(Ks + Kb)
thG = lambda x, y: 0.3 + 0.7*x**2 - 0.4*x*y + np.sin(y)
thGx = lambda x, y: 1.4*x - 0.4*y; thGy = lambda x, y: -0.4*x + np.cos(y)
etaG = lambda x, y: np.sin(np.pi*x)*np.sin(np.pi*y)*(1 + 0.5*x)
etaGx = lambda x, y: np.pi*np.cos(np.pi*x)*np.sin(np.pi*y)*(1 + 0.5*x) + 0.5*np.sin(np.pi*x)*np.sin(np.pi*y)
etaGy = lambda x, y: np.pi*np.sin(np.pi*x)*np.cos(np.pi*y)*(1 + 0.5*x)
s0G = lambda x, y: 0.5 + 0.3*np.sin(2*x + y); b0G = lambda x, y: -0.2 + 0.4*x*y**2
Xq, Wx = en.gauss_legendre(0, 1, 60); XQ, YQ = np.meshgrid(Xq, Xq, indexing='ij'); WQ = np.outer(Wx, Wx)

def sb_theta(th, tx, ty):
    return -np.sin(th)*tx + np.cos(th)*ty, np.cos(th)*tx + np.sin(th)*ty

def E_gen(e):
    th = thG(XQ, YQ) + e*etaG(XQ, YQ)
    s, b = sb_theta(th, thGx(XQ, YQ) + e*etaGx(XQ, YQ), thGy(XQ, YQ) + e*etaGy(XQ, YQ))
    return np.sum(WQ*(Ks*(s - s0G(XQ, YQ))**2 + Kb*(b - b0G(XQ, YQ))**2))

wG = lambda x, y: (lambda sb: sb[0] + 1j*sb[1])(sb_theta(thG(x, y), thGx(x, y), thGy(x, y)))
GG = lambda x, y: en.stress(wG(x, y), s0G(x, y) + 1j*b0G(x, y), lam)
nQ = np.exp(1j*thG(XQ, YQ)); dzG = 0.5*D2z(GG)(XQ, YQ); et = etaG(XQ, YQ)
dE_formula = 4*A_el*np.sum(WQ*np.imag(nQ*dzG)*et)
h = 1e-3
dE_fd = (-E_gen(2*h) + 8*E_gen(h) - 8*E_gen(-h) + E_gen(-2*h))/(12*h)
dsb = 1j*wG(XQ, YQ)*et + 1j*nQ*(etaGx(XQ, YQ) - 1j*etaGy(XQ, YQ))          # ds + i db = 2 d_z(i n eta)
half_d2E = np.sum(WQ*(Ks*dsb.real**2 + Kb*dsb.imag**2 + 2*A_el*np.real(nQ*dzG)*et**2))
d2E_fd = (-E_gen(2*h) + 16*E_gen(h) - 30*E_gen(0) + 16*E_gen(-h) - E_gen(-2*h))/(12*h**2)
check('Eq.(28), generic case: dE/deps = 4 A_el int Im(n d_z G) eta   (dE = %.6f)' % dE_fd, (dE_fd - dE_formula)/abs(dE_fd), 1e-7)
check('Eq.(28), generic case: (1/2) d2E/deps2 = int[Ks ds^2 + Kb db^2 + 2A_el Re(n d_z G) eta^2]', (0.5*d2E_fd - half_d2E)/half_d2E, 1e-6)
# exact w of the rotated director n e^{i eps eta}, minus w, minus 2 d_z[n(i eps eta - eps^2 eta^2/2)];
# expanding the bracket: 2 d_z[n i eps eta] = eps (ds + i db) and
# 2 d_z[n eps^2 eta^2/2] = (eps^2/2)(w eta^2 + 2 n eta (eta_x - i eta_y)).
wrot = lambda e: (lambda sb: sb[0] + 1j*sb[1])(sb_theta(thG(XQ, YQ) + e*et, thGx(XQ, YQ) + e*etaGx(XQ, YQ), thGy(XQ, YQ) + e*etaGy(XQ, YQ)))
second = wG(XQ, YQ)*et**2 + 2*nQ*et*(etaGx(XQ, YQ) - 1j*etaGy(XQ, YQ))
err = [np.abs(wrot(e) - wG(XQ, YQ) - (e*dsb - (e**2/2)*second)).max() for e in (1e-2, 5e-3)]
check('text before Eq.(28): w changes by 2 d_z[n(i deta - deta^2/2)] up to third order (error ratio ~8 when deta halves)',
      err[0]/err[1] - 8, 0.5)
lhs = np.sum(WQ*np.abs(dsb)**2); rhs = np.sum(WQ*((etaGx(XQ, YQ)**2 + etaGy(XQ, YQ)**2) + np.abs(wG(XQ, YQ))**2*et**2))
check('identity int|ds + i db|^2 = int(|grad deta|^2 + |w|^2 deta^2) for deta = 0 on the boundary', (lhs - rhs)/rhs, 1e-12)
# isotropic, constant reference: Im(n d_z G) = -Lap(theta)/2 and 2 Re(n d_z G) = -|w|^2
x, y = box_points(10, 0.1, 0.9, 0.1, 0.9)
Giso = lambda x, y: conj(wG(x, y) - (0.3 - 0.8j))
nn = np.exp(1j*thG(x, y)); dzGi = 0.5*D2z(Giso)(x, y)
check('isotropic moduli, constant w_ref: Im(n d_z G) = -Lap(theta)/2 and 2 Re(n d_z G) = -|w|^2',
      np.abs(np.imag(nn*dzGi) + laplacian(thG)(x, y)/2) + np.abs(2*np.real(nn*dzGi) + np.abs(wG(x, y))**2), 1e-6)

# ---- Example: annulus, f = 2/zbar, lambda = 0 (Ks = Kb = 1)   [Ex_1_2.nb, Example 1]
ANN = en.AnnulusExample(400)
r = rng.uniform(1.45, 2.2, 30); p = rng.uniform(0, 2*np.pi, 30); x, y = r*np.cos(p), r*np.sin(p)
n1f = lambda x, y: ex.annulus_pair(x, y)[0]; n2f = lambda x, y: ex.annulus_pair(x, y)[1]
check('annulus: Eq.(10) with f = 2/zbar gives n_{1,2} = e^{i phi}(+-1 + i sqrt(r^2-1))/r',
      np.abs(partner_pair(ex.f_annulus(x, y))[0] - n1f(x, y)) + np.abs(partner_pair(ex.f_annulus(x, y))[1] - n2f(x, y)), 1e-12)
check('annulus: s = 0 and b = 1/sqrt(r^2 - 1) for both partners',
      np.abs(D2z(n1f)(x, y) - 1j/np.sqrt(r**2 - 1)) + np.abs(D2z(n2f)(x, y) - 1j/np.sqrt(r**2 - 1)), 1e-9)
Gann = lambda x, y: (lambda r: (np.sqrt(r**2 - 1) - 1.5) - 0.5j*(r**2 - 3))(np.hypot(x, y))
s0 = lambda r: 1.5 - np.sqrt(r**2 - 1); b0 = lambda r: 1/np.sqrt(r**2 - 1) - (r**2 - 3)/2
check('annulus: G = sqrt(r^2-1) - 3/2 - (i/2)(r^2-3) equals conj(w - w_ref) for the reference s0, b0',
      Gann(x, y) - en.stress(1j/np.sqrt(r**2 - 1), s0(r) + 1j*b0(r), 0.0), 1e-12)
dzG = 0.5*D2z(Gann)(x, y)
check('annulus: n1 d_z G = r^2/(2 sqrt(r^2-1)) (real and positive: n1 is a strict local minimum)',
      n1f(x, y)*dzG - r**2/(2*np.sqrt(r**2 - 1)), 1e-9)
check('annulus: Im(n2 d_z G) = 1 (n2 is not stationary)', np.imag(n2f(x, y)*dzG) - 1, 1e-9)
ph = np.linspace(0, 2*np.pi, 25)
for rb, sgn in [(ANN.r1, -1), (ANN.r2, +1)]:                 # outward normal N = -e^{i phi} inside, +e^{i phi} outside
    xb, yb = rb*np.cos(ph), rb*np.sin(ph); N = sgn*np.exp(1j*ph)
    check('annulus: natural boundary condition Im(N conj(n1) conj(G)) = 0 holds on r = %.4f' % rb,
          np.imag(N*conj(n1f(xb, yb))*conj(Gann(xb, yb))), 1e-12)
    check_true('annulus: ... and fails for n2 on r = %.4f' % rb, np.abs(np.imag(N*conj(n2f(xb, yb))*conj(Gann(xb, yb)))).min() > 0.1)
def E_quad(k):
    """the same energy, written out independently and integrated with scipy's adaptive rule"""
    def integrand(rr):
        psi = np.arccos(1/rr) if k == 1 else np.pi - np.arccos(1/rr)
        psip = (1 if k == 1 else -1)/(rr*np.sqrt(rr**2 - 1))
        s = -np.sin(psi)*psip + np.cos(psi)/rr; b = np.cos(psi)*psip + np.sin(psi)/rr
        return 2*np.pi*rr*((s - s0(rr))**2 + (b - b0(rr))**2)
    return integrate.quad(integrand, ANN.r1, ANN.r2, epsabs=1e-13, epsrel=1e-13)[0]
check('annulus: E[n1] = E[n2] = pi (Gauss-Legendre)', np.array([ANN.energy(0, 1), ANN.energy(0, 2)]) - np.pi, 1e-12)
check('annulus: E[n1] = E[n2] = pi (scipy adaptive quadrature)', np.array([E_quad(1), E_quad(2)]) - np.pi, 1e-10)
e = 1e-4
slope = lambda k: (-ANN.energy(2*e, k) + 8*ANN.energy(e, k) - 8*ANN.energy(-e, k) + ANN.energy(-2*e, k))/(12*e)
check('annulus: dE/deps = 0 for n1', slope(1), 1e-8)
check('annulus: dE/deps = 4 int eta dA = 18 pi for n2', slope(2) - 18*np.pi, 1e-8)
check('annulus: int eta dA = 9 pi/2', 2*np.pi*np.sum(ANN.W*ANN.R*ANN.eta) - 4.5*np.pi, 1e-12)
check_true('annulus: E[theta2 + eps eta] < pi for small eps < 0', ANN.energy(-0.01, 2) < np.pi, '(E(-0.01) = %.4f)' % ANN.energy(-0.01, 2))
for k in (1, 2):
    psi = ANN.beta if k == 1 else np.pi - ANN.beta; psip = ANN.betap if k == 1 else -ANN.betap
    R_ = ANN.R; eta, etap = ANN.eta, ANN.etap
    ds = -np.cos(psi)*psip*eta - np.sin(psi)*etap - np.sin(psi)/R_*eta          # first-order change of s
    db = -np.sin(psi)*psip*eta + np.cos(psi)*etap + np.cos(psi)/R_*eta          # first-order change of b
    RenG = R_**2/(2*np.sqrt(R_**2 - 1)) if k == 1 else (R_**2 - 2)/(2*np.sqrt(R_**2 - 1))
    half = 2*np.pi*np.sum(ANN.W*R_*(ds**2 + db**2 + 2*RenG*eta**2))
    d2 = (-ANN.energy(2*e, k) + 16*ANN.energy(e, k) - 30*ANN.energy(0, k) + 16*ANN.energy(-e, k) - ANN.energy(-2*e, k))/(12*e**2)
    check('annulus: second variation of n%d matches Eq.(28)' % k, (0.5*d2 - half)/half, 1e-5)
grad2 = 2*np.pi*np.sum(ANN.W*ANN.R*ANN.etap**2)
check_true('annulus: coercivity (1/2) d2E[n1] >= min(Ks,Kb) int |grad eta|^2', 0.5*(ANN.energy(1e-3, 1) - 2*ANN.energy(0, 1) + ANN.energy(-1e-3, 1))/1e-6 >= grad2,
           '(%.2f >= %.2f)' % (0.5*(ANN.energy(1e-3, 1) - 2*ANN.energy(0, 1) + ANN.energy(-1e-3, 1))/1e-6, grad2))

# ---- Example: square, f = e^{zbar}, lambda = 0   [Ex_1_2.nb, Example 2]
SQ = en.SquareExample(100)
x, y = box_points(30, -0.5, 0.5, 0, 1)
n1 = 0.5*np.exp(-1j*y)*(np.exp(x) + 1j*np.sqrt(4 - np.exp(2*x))); n2 = 0.5*np.exp(-1j*y)*(-np.exp(x) + 1j*np.sqrt(4 - np.exp(2*x)))
dzG = 0.5*D2z(en.G_square_lambda0)(x, y)
check('square (lambda = 0): d_z G = 2 conj(n1)/sqrt(4 - e^{2x})', dzG - 2*conj(n1)/np.sqrt(4 - np.exp(2*x)), 1e-9)
check('square (lambda = 0): Im(n1 d_z G) = 0 and Im(n2 d_z G) = e^x', np.abs(np.imag(n1*dzG)) + np.abs(np.imag(n2*dzG) - np.exp(x)), 1e-9)
S0, B0 = SQ.reference_lambda0(en.G_square_lambda0(SQ.XX, SQ.YY))
E0 = SQ.energy(0, 1, S0, B0)
E0q = integrate.dblquad(lambda yy, xx: abs(en.G_square_lambda0(xx, yy))**2, -0.5, 0.5, 0, 1, epsabs=1e-12, epsrel=1e-12)[0]
check('square (lambda = 0): E[n1] = E[n2] = int|G|^2 dA (Gauss-Legendre vs scipy)', np.array([E0, SQ.energy(0, 2, S0, B0)]) - E0q, 1e-10)
note('square (lambda = 0): E0 = %.6f.  The energy document (and the plot title in Ex_1_2.nb) says "E0 ~ 0.825"; '
     'the correct value is 0.8213.  The paper does not quote this number.' % E0)
sl2 = (SQ.energy(1e-4, 2, S0, B0) - SQ.energy(-1e-4, 2, S0, B0))/2e-4
check('square (lambda = 0): dE/deps for n2 = 16 cosh(1/2)/(1 + pi^2), and 0 for n1',
      np.abs(sl2 - 16*np.cosh(0.5)/(1 + np.pi**2)) + np.abs((SQ.energy(1e-4, 1, S0, B0) - SQ.energy(-1e-4, 1, S0, B0))/2e-4), 1e-6)

# ---- Degenerate ground states: G = h(zbar), lambda = 1/2 (Ks = 3, Kb = 1)   [EX3_4.nb, Example 2]
lam, Ks, Kb = 0.5, 3.0, 1.0
check_true('Ks = 3, Kb = 1 gives lambda = 1/2 and A_el = 2', (Ks - Kb)/(Ks + Kb) == 0.5 and (Ks + Kb)/2 == 2)
for hname, H in [('h = 0', 0*SQ.XX), ('h = e^{zbar}/2', 0.5*np.exp(SQ.XX - 1j*SQ.YY))]:
    S0, B0 = SQ.reference_antiholomorphic(H, lam)
    Gv = en.stress(SQ.S + 1j*SQ.B, S0 + 1j*B0, lam)
    check('[%s] w_ref = w - (conj h - lam h)/(1 - lam^2) makes the stress G = h exactly' % hname, Gv - H, 1e-13)
    Eform = 2*np.sum(SQ.WW*(np.abs(H)**2 - lam*np.real(H**2))/(1 - lam**2))
    vals = np.array([SQ.energy(0, 1, S0, B0, Ks, Kb), SQ.energy(0, 2, S0, B0, Ks, Kb)])
    check('[%s] E[n1] = E[n2] = A_el int(|h|^2 - lam Re h^2)/(1 - lam^2)' % hname, vals - Eform, 1e-12)
    for k in (1, 2):
        Ek = lambda e: SQ.energy(e, k, S0, B0, Ks, Kb)
        sl = (-Ek(2e-4) + 8*Ek(1e-4) - 8*Ek(-1e-4) + Ek(-2e-4))/12e-4
        cv = (SQ.energy(1e-3, k, S0, B0, Ks, Kb) - 2*SQ.energy(0, k, S0, B0, Ks, Kb) + SQ.energy(-1e-3, k, S0, B0, Ks, Kb))/1e-6
        check_true('[%s] n%d is stationary (slope %.0e) with positive curvature (E\'\' = %.3f)' % (hname, k, sl, cv), abs(sl) < 1e-8 and cv > 0)
check('[h = e^{zbar}/2] E = sinh(1)(2/3 - sin(2)/6) = 0.605366', Eform - np.sinh(1)*(2/3 - np.sin(2)/6), 1e-12)
# lambda = +1 (Kb = 0), s0 = 0: the annulus pair has s = 0, so both partners have E = 0  [EX3_4.nb, Example 1]
check('[lambda = 1, Kb = 0, s0 = 0] annulus pair: E[n1] = E[n2] = 0',
      np.array([ANN.energy(0, k, Ks=1.0, Kb=0.0, s0=0.0) for k in (1, 2)]), 1e-13)

# =========================================================================================
section('12. The drawn integral curves are tangent to the directors (Figs. 3, 4, 6)')
# =========================================================================================
from core import partner_field
# exactly the same calls as in make_figures.py (same fields, spacing and seeds), so the curves
# tested here are the curves drawn in the paper; panel width 0.906 in (Figs. 3-4), 0.84 in (Fig. 6)
def ann_only(fld):
    return lambda x, y: fld(x, y) if math.sqrt(2) < math.hypot(x, y) < math.sqrt(5) else None
FIELDS = []
for row, (fA, fB, xl, yl, seed) in {
        'Fig.3 row 1': (partner_field(ex.F_LINEAR, +1), partner_field(ex.F_LINEAR, -1), (-4.0, 4.0), (-4.0, 4.0), (1.3, 0.6)),
        'Fig.3 row 2': (partner_field(ex.F_EXP, +1), partner_field(ex.F_EXP, -1), (-4.0, math.log(2)), (-math.pi, math.pi), None),
        'Fig.3 row 3': (partner_field(ex.F_COS, +1), partner_field(ex.F_COS, -1), (-2.6, 2.6), (-2.0, 2.0), None),
        'Fig.4': (ex.n1_no_partner_point, ex.nalg_point, (-2.0, 2.0), (-2.0, 2.0), None)}.items():
    chord = {'Fig.3 row 1': ex.f_linear, 'Fig.3 row 2': ex.f_exp, 'Fig.3 row 3': ex.f_cos}.get(row, lambda x, y: 0.0)
    dsep = 0.066*(xl[1] - xl[0])/((6.1 - 0.47 - 0.42 - 3*0.07 - 0.47)/5)
    cx, cy = seed if seed else (0.5*(xl[0] + xl[1]), 0.5*(yl[0] + yl[1]))
    FIELDS.append((row + ', n1', fA, xl, yl, dsep, np.array([cx, cy + 1e-3]), chord))
    FIELDS.append((row + (', n_alg' if row == 'Fig.4' else ', n2'), fB, xl, yl, dsep, np.array([cx + 0.5*dsep, cy + 0.37*dsep]), chord))
d6 = 0.066*4.6/0.84
FIELDS.append(('Fig.6(a), n1', ann_only(partner_field(ex.F_ANNULUS, +1)), (-2.3, 2.3), (-2.3, 2.3), d6, np.array([1.8, 0.01]), ex.f_annulus))
FIELDS.append(('Fig.6(a), n2', ann_only(partner_field(ex.F_ANNULUS, -1)), (-2.3, 2.3), (-2.3, 2.3), d6, np.array([1.8 + 0.5*d6, 0.37*d6]), ex.f_annulus))
# Accuracy of the drawn curves: each drawn curve is compared with an accurate integral curve
# started at its first point (RK4 with a 20 times smaller step).  The largest distance between
# the two is reported as a fraction of the drawn line width (0.5 pt for Figs. 3-4, 0.45 pt for
# Fig. 6, converted to plot units with the panel width).  A curve following the wrong field would
# leave its integral curve by O(1) line widths almost immediately.
def fine_curve(fld, p0, length, h):
    """an accurate integral curve of fld from p0 (RK4, small step h), up to the given arclength"""
    def vel(q):
        n = fld(q[0], q[1])
        return None if n is None else np.array([n.real, n.imag])
    pts, p, L = [p0], p0, 0.0
    while L < length:
        k1 = vel(p)
        if k1 is None: break
        k2 = vel(p + 0.5*h*k1)
        if k2 is None: break
        k3 = vel(p + 0.5*h*k2)
        if k3 is None: break
        k4 = vel(p + h*k3)
        if k4 is None: break
        q = p + h*(k1 + 2*k2 + 2*k3 + k4)/6
        L += np.hypot(*(q - p)); pts.append(q); p = q
    return np.array(pts)

for name, fld, xl, yl, dsep, seed, chord in FIELDS:
    lines = even_streamlines(fld, xl, yl, dsep, seeds=[seed])
    panel_in = 0.84 if 'Fig.6' in name else (6.1 - 0.47 - 0.42 - 3*0.07 - 0.47)/5
    lw = (0.45 if 'Fig.6' in name else 0.5)/72*(xl[1] - xl[0])/panel_in      # line width in plot units
    worst, backwards = 0.0, 0
    for Ln in lines:
        seg = np.diff(Ln, axis=0); mid = 0.5*(Ln[1:] + Ln[:-1])
        for d, m in zip(seg, mid):                       # every segment points along +n
            nv = fld(m[0], m[1])
            if nv is not None and d[0]*nv.real + d[1]*nv.imag < 0: backwards += 1
        length = np.sum(np.hypot(seg[:, 0], seg[:, 1]))
        ref = fine_curve(fld, Ln[0], length, 0.12*dsep/20)
        dist = np.sqrt(((Ln[:, None, :] - ref[None, :, :])**2).sum(-1)).min(1)
        worst = max(worst, dist.max())
    check_true('%-16s: %3d curves, all along +n; max distance from the exact integral curve = %.4f line widths'
               % (name, len(lines), worst/lw), worst < 0.1*lw and backwards == 0)

# =========================================================================================
npass = sum(r[0] for r in RESULTS); nfail = len(RESULTS) - npass
print('\n' + '=' * 110)
print('SUMMARY: %d tests, %d passed, %d failed' % (len(RESULTS), npass, nfail))
for r in RESULTS:
    if not r[0]: print('  FAILED:', r[1], ' err = %.2e' % r[2])
sys.exit(1 if nfail else 0)
