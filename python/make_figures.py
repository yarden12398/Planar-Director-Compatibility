"""
make_figures.py -- draws the data figures of the paper:

    Fig. 1  fig_branch.pdf     recovery branches of theta = cos x + sin y
    Fig. 3  fig_partners.pdf   three partner pairs (f = zbar/2, e^{zbar}, cos(zbar)/2)
    Fig. 4  fig_nopartner.pdf  a director without a partner (theta_1 = x + y^2/2)
    Fig. 6  fig_energy.pdf     energetics of partners

(Figs. 2 and 5 are diagrams drawn directly in LaTeX/TikZ inside the .tex file.)

Usage:   python make_figures.py [output_folder]        (default: ../figures)
Run time: a few seconds.  Every formula drawn here comes from examples.py / energy.py and is
checked independently by verify_paper.py.
"""
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')                      # draw to files, no window
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, Normalize
from matplotlib.offsetbox import TextArea, HPacker, AnchoredOffsetbox
from matplotlib.patches import Circle

import examples as ex
import energy as en
from core import partner_pair, partner_field
from streamlines import even_streamlines, draw_streamlines

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
os.makedirs(OUT, exist_ok=True)

# ---- common style: Times-like fonts (STIX), small sizes for a two-column journal page ----
plt.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'pdf.fonttype': 42,                                   # embed TrueType fonts in the PDF
})
BLUE, RED = '#1f4e9c', '#c0392b'                          # n_1 is always blue, n_2 always red


def save(fig, name, png_dpi=200):
    fig.savefig(os.path.join(OUT, name + '.pdf'), dpi=300)
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=png_dpi)
    plt.close(fig)


# =========================================================================================
# Fig. 1 -- recovery branches for theta = cos x + sin y
# =========================================================================================
# For this texture Laplacian(theta) = -cos x - sin y = -theta.  The physical branch of
# Eq. (6) is sigma = -sgn(Laplacian theta): the background colour shows sigma (blue = +1,
# orange = -1), the black curve is R = |Laplacian theta| = 0, where the branch switches, and
# the arrows show n = (cos theta, sin theta) on a 9 x 9 grid.

def quiver_fig1(ax, X, Y, U, V, color, scale, width=0.006, zorder=3):
    ax.quiver(X, Y, U, V, color=color, pivot='mid', angles='xy', scale_units='xy',
              scale=scale, width=width, headwidth=3.2, headlength=3.6, headaxislength=3.2, zorder=zorder)


fig, ax = plt.subplots(figsize=(1.78, 1.70))
L = np.pi
xs = np.linspace(-L, L, 401); X, Y = np.meshgrid(xs, xs)
lap = -(np.cos(X) + np.sin(Y))                            # Laplacian of theta (Table I)
sig = -np.sign(lap)                                       # sigma = -sgn(Laplacian theta)
cmap = ListedColormap(['#f6d7b0', '#cfe0f3'])             # value -1 -> orange, +1 -> blue
ax.pcolormesh(X, Y, sig, cmap=cmap, vmin=-1, vmax=1, shading='auto', rasterized=True)
ax.contour(X, Y, lap, levels=[0], colors='k', linewidths=0.9)    # the curves R = 0
g = np.linspace(-L + L/9, L - L/9, 9); GX, GY = np.meshgrid(g, g)
th = ex.theta_fig1(GX, GY)
# arrows of length 0.55 x (grid spacing): 'scale' = data units per arrow length
quiver_fig1(ax, GX, GY, np.cos(th), np.sin(th), '0.15', scale=1.0/(0.55*(g[1] - g[0])), width=0.009)
ax.set_xlim(-L, L); ax.set_ylim(-L, L); ax.set_aspect('equal')
ax.set_xticks([-3, 0, 3]); ax.set_yticks([-3, 0, 3])
ax.set_xlabel('$x$', labelpad=1); ax.set_ylabel('$y$', labelpad=0)
bb = dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.85)
# labels placed inside a sigma = +1 region and a sigma = -1 region (checked in verify_paper.py)
ax.text(0.0, 0.62, r'$\sigma=+1$', ha='center', va='center', fontsize=7, bbox=bb)
ax.text(-2.15, -0.75, r'$\sigma=-1$', ha='center', va='center', fontsize=7, bbox=bb)
fig.subplots_adjust(left=0.2, right=0.98, bottom=0.17, top=0.98)
save(fig, 'fig_branch')


# =========================================================================================
# Figs. 3 and 4 -- partner pairs, and a director without a partner
# =========================================================================================
# Each row has five panels:
#   (1) splay s and (2) bend b  -- common to both directors (closed forms, Eqs. (15)-(17));
#   (3) n_1 and (4) n_2 as arrows -- from Eq. (10) applied to the generator f;
#   (5) the integral curves of n_1 (blue) and n_2 (red) over the gray level |f| = |n_1 - n_2|.
# Every window lies inside the domain |f| < 2 of the pair:
#   f = zbar/2 on the disk r < 4, e^{zbar} on x < ln 2, cos(zbar)/2 on |y| <= 2.
# For Fig. 4 the second director is the spurious root n_alg, and panel (2) shows ITS splay,
# Re 2 d_z n_alg = Re(w_1 + residual), which differs from the prescribed splay in panel (1).

GREY = LinearSegmentedColormap.from_list('chord', ['#ffffff', '#b4b4b4'])   # |f| from 0 to 2
VS = 2.5                                                   # colour range of s and b: [-2.5, 2.5]
NORM_S, NORM_F = Normalize(-VS, VS), Normalize(0, 2)
W_FIG = 6.1                                                # figure width in inches

# ---- row 1: f = zbar/2 on the disk r < 4 (zero of f at the origin)
xl = yl = (-4.0, 4.0)
xs = np.linspace(*xl, 400); X, Y = np.meshgrid(xs, xs); Rr = np.hypot(X, Y); PH = np.arctan2(Y, X)
inside = Rr < 4
with np.errstate(invalid='ignore', divide='ignore'):
    Wl = np.where(inside, ex.w_linear_polar(Rr, PH), np.nan)                 # Eq. (15)
row_lin = dict(name=r'$f=\bar z/2$', xl=xl, yl=yl, X=X, Y=Y,
               s=np.where(inside, Wl.real, np.nan), b=np.where(inside, Wl.imag, np.nan),
               chord=np.where(inside, Rr/2, np.nan),                          # |f| = r/2
               fgrid=ex.f_linear, fA=partner_field(ex.F_LINEAR, +1), fB=partner_field(ex.F_LINEAR, -1),
               nq=(7, 7), xt=([-2, 0, 2], None), yt=[-4, -2, 0, 2, 4], seed=(1.3, 0.6),
               zeros=np.array([0.0]), circle=4.0, labs=[r'$s_1=s_2$', r'$b_1=b_2$'], nopartner=False)

# ---- row 2: f = e^{zbar} on x < ln 2 (no zeros: the pair is smooth)
xl, yl = (-4.0, math.log(2)), (-math.pi, math.pi)
xs = np.linspace(xl[0], xl[1] - 1e-4, 300); ys = np.linspace(*yl, 400); X, Y = np.meshgrid(xs, ys)
s_e, b_e = ex.sb_exp(X, Y)                                                    # Eq. (16)
row_exp = dict(name=r'$f=e^{\bar z}$', xl=xl, yl=yl, X=X, Y=Y, s=s_e, b=b_e,
               chord=np.exp(X),                                               # |f| = e^x
               fgrid=ex.f_exp, fA=partner_field(ex.F_EXP, +1), fB=partner_field(ex.F_EXP, -1),
               nq=(6, 8), xt=([-3, -2, -1, 0], None), yt=[-3, 0, 3], seed=None, zeros=None, circle=None,
               labs=[r'$s_1=s_2$', r'$b_1=b_2$'], nopartner=False)

# ---- row 3: f = cos(zbar)/2 on |y| <= 2 (zeros of f at x = +-pi/2 inside the window)
xl, yl = (-2.6, 2.6), (-2.0, 2.0)
xs = np.linspace(*xl, 420); ys = np.linspace(*yl, 330); X, Y = np.meshgrid(xs, ys)
Wc, A = ex.w_cos(X, Y)                                                        # Eq. (17), A = |f|
row_cos = dict(name=r'$f=\frac{1}{2}\cos\bar z$', xl=xl, yl=yl, X=X, Y=Y, s=Wc.real, b=Wc.imag, chord=A,
               fgrid=ex.f_cos, fA=partner_field(ex.F_COS, +1), fB=partner_field(ex.F_COS, -1),
               nq=(7, 5), xt=([-2, 0, 2], None), yt=[-2, 0, 2], seed=None,
               zeros=np.array([-np.pi/2, np.pi/2]), circle=None,
               labs=[r'$s_1=s_2$', r'$b_1=b_2$'], nopartner=False)

# ---- Fig. 4: theta_1 = x + y^2/2 and the spurious root n_alg
xl, yl = (-2.0, 2.0), (-2.0, 2.0)
xs = np.linspace(*xl, 360); ys = np.linspace(*yl, 360); X, Y = np.meshgrid(xs, ys)
N1, W1, NALG, RES, CHORD = ex.no_partner(X, Y)                                # Eq. (18)
row_np = dict(name=r'$\theta_1=x+y^2/2$', xl=xl, yl=yl, X=X, Y=Y,
              s=W1.real,                      # prescribed splay  s_1 = Re w_1
              b=(W1 + RES).real,              # splay of n_alg: Re 2 d_z n_alg = Re(w_1 + residual)
              chord=CHORD, fA=ex.n1_no_partner_point, fB=ex.nalg_point,
              nq=(6, 6), xt=([-1, 0, 1], None), yt=[-2, 0, 2], seed=None, zeros=None, circle=None,
              labs=[r'$s_1=\mathrm{Re}\,w_1$', r'$s_{\rm alg}=\mathrm{Re}\,2\partial_z n_{\rm alg}$'], nopartner=True)


def ctitle(ax, parts):
    """panel title made of several coloured pieces of text, e.g. '(e)  n_1, n_2'."""
    boxes = [TextArea(t, textprops=dict(color=c, fontsize=7.6)) for t, c in parts]
    ab = AnchoredOffsetbox(loc='lower left', child=HPacker(children=boxes, align='baseline', pad=0, sep=-1.2),
                           pad=0, frameon=False, bbox_to_anchor=(0, 1.0), bbox_transform=ax.transAxes, borderpad=0.1)
    ax.add_artist(ab)


def frame(ax, r, ylabel, xlabel=True):
    """axis limits, equal aspect ratio and ticks of one panel."""
    ax.set_xlim(*r['xl']); ax.set_ylim(*r['yl']); ax.set_aspect('equal')
    ax.set_xticks(r['xt'][0])
    if r['xt'][1]: ax.set_xticklabels(r['xt'][1])
    ax.set_yticks(r['yt'])
    if not ylabel: ax.set_yticklabels([])
    else: ax.set_ylabel('$y$', labelpad=0)
    if xlabel: ax.set_xlabel('$x$', labelpad=0.5)
    ax.tick_params(pad=1.5, labelsize=6.5)


def quiv(ax, GX, GY, U, V, color, scale, width):
    """arrows (U, V) centred at the grid points (GX, GY)."""
    ax.quiver(GX, GY, U, V, color=color, pivot='mid', angles='xy', scale_units='xy', scale=scale, width=width,
              headwidth=3.2, headlength=3.6, headaxislength=3.2, minlength=0.3, zorder=3)


def marks(ax, r):
    """dots at the zeros of f (singular points of the pair) and the boundary circle |f| = 2."""
    if r['zeros'] is not None:
        ax.plot(r['zeros'], 0*r['zeros'], 'o', ms=2.6, mfc='k', mec='white', mew=0.4, zorder=5)
    if r['circle']:
        ax.add_patch(Circle((0, 0), r['circle'], fill=False, lw=0.6, color='k', zorder=4))


def colorbar(fig, cax, cmap, norm, ticks, lab, horizontal):
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), cax=cax, orientation='horizontal' if horizontal else 'vertical',
                      extend='both' if cmap == 'RdBu_r' else 'neither', extendfrac=0.05)
    cb.set_ticks(ticks)
    if horizontal:
        cb.ax.xaxis.set_ticks_position('top'); cb.ax.xaxis.set_label_position('top')
    cb.set_label(lab, labelpad=1.5, fontsize=7.5)
    cb.ax.tick_params(labelsize=6.3, width=0.5, length=2, pad=1); cb.outline.set_linewidth(0.5)


def draw(rows, fname, side_bars=False):
    """Lay out the rows (5 panels each) and save the figure."""
    # --- horizontal layout in inches: left margin, gaps, wider gap after the s and b panels
    LEFT, GAP, RIGHT = 0.47, 0.07, 0.03
    if side_bars:      # vertical colour bars after the curvature panels and after the last panel
        GAPMID, RIGHT = 0.47, 0.42
    else:
        GAPMID = 0.15
    PW = (W_FIG - LEFT - RIGHT - 3*GAP - GAPMID)/5                # panel width
    COLX = [LEFT]
    for k in range(1, 5):
        COLX.append(COLX[-1] + PW + (GAPMID if k == 2 else GAP))
    for r in rows:                                                # panel height keeps aspect ratio 1
        r['h'] = PW*(r['yl'][1] - r['yl'][0])/(r['xl'][1] - r['xl'][0])
    TITLE = 0.17
    for k, r in enumerate(rows):                                  # 'x' label only under the bottom row
        r['xlab'] = (k == len(rows) - 1); r['XLAB'] = 0.31 if r['xlab'] else 0.19
    CBAR = 0.03 if side_bars else 0.43
    H = 0.02 + sum(r['h'] + TITLE + r['XLAB'] for r in rows) + CBAR
    fig = plt.figure(figsize=(W_FIG, H))
    axes_in = lambda l, b, w, h: fig.add_axes([l/W_FIG, b/H, w/W_FIG, h/H])
    letters = iter('abcdefghijklmno')
    top = H - CBAR
    for r in rows:
        b0 = top - TITLE - r['h']; top = b0 - r['XLAB']; r['b0'] = b0
        X, Y = r['X'], r['Y']; h = r['h']
        # --- arrow grid for panels (3)-(4): cell centres of an nx x ny grid
        nx, ny = r['nq']
        sx = (r['xl'][1] - r['xl'][0])/nx; sy = (r['yl'][1] - r['yl'][0])/ny
        gx = r['xl'][0] + sx*(np.arange(nx) + 0.5); gy = r['yl'][0] + sy*(np.arange(ny) + 0.5)
        GX, GY = np.meshgrid(gx, gy); sp = min(sx, sy)
        if r['nopartner']:
            m1 = np.exp(1j*(GX + GY**2/2)); m2 = m1*(1 + GY**2 - 1j)/(1 + GY**2 + 1j)    # n_1, n_alg
        else:
            m1, m2 = partner_pair(r['fgrid'](GX, GY))                                     # Eq. (10)
        # --- panels (1)-(2): splay and bend, with thin contour lines every 0.5
        for k, F in enumerate([r['s'], r['b']]):
            ax = axes_in(COLX[k], b0, PW, h)
            ax.pcolormesh(X, Y, F, cmap='RdBu_r', norm=NORM_S, shading='auto', rasterized=True)
            ax.contour(X, Y, np.clip(F, -VS, VS), levels=np.linspace(-2.25, 2.25, 10),
                       colors='k', linewidths=0.2, alpha=0.45)
            marks(ax, r); frame(ax, r, ylabel=(k == 0), xlabel=r['xlab'])
            ctitle(ax, [('(%s)  ' % next(letters), 'k'), (r['labs'][k], 'k')])
            if k == 0 and len(rows) > 1:
                fig.text(0.10/W_FIG, (b0 + h/2)/H, r['name'], rotation=90, ha='center', va='center', fontsize=8.2)
        # --- panels (3)-(4): the two directors as arrows of length 0.78 x (grid spacing)
        for k, (m, c) in enumerate([(m1, BLUE), (m2, RED)]):
            ax = axes_in(COLX[2 + k], b0, PW, h)
            quiv(ax, GX, GY, m.real, m.imag, c, scale=1/(0.78*sp), width=0.012)
            marks(ax, r); frame(ax, r, False, xlabel=r['xlab'])
            L = next(letters)
            if r['nopartner']:
                ctitle(ax, [('(%s)  ' % L, 'k'), (r'$n_1=e^{i\theta_1}$', BLUE)] if k == 0 else [('(%s)  ' % L, 'k'), (r'$n_{\rm alg}$', RED)])
            else:
                ctitle(ax, [('(%s)  ' % L, 'k'), ('$n_1$', BLUE)] if k == 0 else [('(%s)  ' % L, 'k'), ('$n_2$', RED), (r'$\,=n_1-f$', 'k')])
        # --- panel (5): integral curves over the gray level |n_1 - n_2|
        ax = axes_in(COLX[4], b0, PW, h)
        ax.pcolormesh(X, Y, r['chord'], cmap=GREY, norm=NORM_F, shading='auto', rasterized=True, zorder=0)
        dsep = 0.066*(r['xl'][1] - r['xl'][0])/PW                  # line spacing = 0.066 inch on paper
        cx, cy = r['seed'] if r['seed'] else (0.5*(r['xl'][0] + r['xl'][1]), 0.5*(r['yl'][0] + r['yl'][1]))
        LA = even_streamlines(r['fA'], r['xl'], r['yl'], dsep, seeds=[np.array([cx, cy + 1e-3])])
        LB = even_streamlines(r['fB'], r['xl'], r['yl'], dsep, seeds=[np.array([cx + 0.5*dsep, cy + 0.37*dsep])])
        for Ls, c in [(LA, BLUE), (LB, RED)]:
            draw_streamlines(ax, Ls, c, lw=0.5, arrow_every=5.5*dsep, arrow_size=4.2)
        marks(ax, r); frame(ax, r, False, xlabel=r['xlab'])
        ctitle(ax, [('(%s)  ' % next(letters), 'k'), ('$n_1$', BLUE), (r'$,\;$', 'k'),
                    (r'$n_{\rm alg}$' if r['nopartner'] else '$n_2$', RED)])
        print(fname, r['name'], 'panel %.2f x %.2f in, dsep = %.3f, streamlines %d / %d' % (PW, h, dsep, len(LA), len(LB)))
    gl = r'$|n_1-n_{\rm alg}|$' if rows[0]['nopartner'] else r'$|f|=|n_1-n_2|$'
    if side_bars:
        r = rows[0]; b0 = r['b0']
        colorbar(fig, axes_in(COLX[1] + PW + 0.07, b0, 0.065, r['h']), 'RdBu_r', NORM_S, [-2, -1, 0, 1, 2], '', False)
        colorbar(fig, axes_in(COLX[4] + PW + 0.07, b0, 0.065, r['h']), GREY, NORM_F, [0, 1, 2], gl, False)
    else:
        colorbar(fig, axes_in(COLX[0] + 0.15, H - CBAR + 0.12, 2*PW + GAP - 0.30, 0.065), 'RdBu_r', NORM_S,
                 [-2, -1, 0, 1, 2], r'$s,\ b$', True)
        colorbar(fig, axes_in(COLX[4] + 0.10, H - CBAR + 0.12, PW - 0.20, 0.065), GREY, NORM_F, [0, 1, 2], gl, True)
    print(fname, 'figure %.2f x %.2f in' % (W_FIG, H))
    save(fig, fname)


draw([row_lin, row_exp, row_cos], 'fig_partners', side_bars=True)
draw([row_np], 'fig_nopartner', side_bars=True)


# =========================================================================================
# Fig. 6 -- energetics of partners
# =========================================================================================
# (a) the radial pair of f = 2/zbar on the annulus sqrt2 < r < sqrt5 (gray level |f| = 2/r);
# (b) lambda = 0 (Ks = Kb = 1) with the stress of the energy document: E[theta_k + eps*eta]
#     for k = 1 (blue) and k = 2 (red, dashed).  n_1 is a minimum at E = pi; n_2 has the same
#     energy but slope 18 pi, so it is not stationary;
# (c) lambda = 1/2 (Ks = 3, Kb = 1) on the square, pair of f = e^{zbar}, with an anti-
#     holomorphic stress G = h(zbar): h = 0 (E = 0) and h = e^{zbar}/2
#     (E = sinh(1)(2/3 - sin(2)/6) = 0.605).  Both partners are minima.

ANN = en.AnnulusExample(400)
SQ = en.SquareExample(100)
XX, YY = SQ.XX, SQ.YY


def E_square_h(eps, k, H, lam=0.5, Ks=3.0, Kb=1.0):
    """E[theta_k + eps*eta] on the square when the stress is G = h(zbar) (values H at the nodes)."""
    S0, B0 = SQ.reference_antiholomorphic(H, lam)
    return SQ.energy(eps, k, S0, B0, Ks, Kb)


W6, H6 = 3.40, 1.30
fig = plt.figure(figsize=(W6, H6))
ax6 = lambda l, b, w, h: fig.add_axes([l/W6, b/H6, w/W6, h/H6])

# (a) annulus pair
ax = ax6(0.26, 0.27, 0.84, 0.84)
xs = np.linspace(-2.3, 2.3, 300); X, Y = np.meshgrid(xs, xs); Rr = np.hypot(X, Y)
ins = (Rr > ANN.r1) & (Rr < ANN.r2)
ax.pcolormesh(X, Y, np.where(ins, 2/Rr, np.nan), cmap=GREY, norm=NORM_F, shading='auto', rasterized=True, zorder=0)
fa = partner_field(ex.F_ANNULUS, +1); fb = partner_field(ex.F_ANNULUS, -1)


def annulus_only(fld):
    """restrict a director field to the annulus (None outside)."""
    def g(x, y):
        r = math.hypot(x, y)
        return fld(x, y) if ANN.r1 < r < ANN.r2 else None
    return g


d6 = 0.066*4.6/0.84
LA = even_streamlines(annulus_only(fa), (-2.3, 2.3), (-2.3, 2.3), d6, seeds=[np.array([1.8, 0.01])])
LB = even_streamlines(annulus_only(fb), (-2.3, 2.3), (-2.3, 2.3), d6, seeds=[np.array([1.8 + 0.5*d6, 0.37*d6])])
for Ls, c in [(LA, BLUE), (LB, RED)]:
    draw_streamlines(ax, Ls, c, lw=0.45, arrow_every=5.5*d6, arrow_size=3.6)
for rr in (ANN.r1, ANN.r2):
    ax.add_patch(Circle((0, 0), rr, fill=False, lw=0.6, color='k', zorder=4))
ax.set_xlim(-2.3, 2.3); ax.set_ylim(-2.3, 2.3); ax.set_aspect('equal')
ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2]); ax.tick_params(labelsize=6, pad=1.2, length=2)
ax.set_xlabel('$x$', labelpad=0.2, fontsize=7); ax.set_ylabel('$y$', labelpad=0, fontsize=7)
ctitle(ax, [('(a)  ', 'k'), ('$n_1$', BLUE), (r'$,\;$', 'k'), ('$n_2$', RED)])

# (b) lambda = 0 on the annulus
ax = ax6(1.43, 0.27, 0.86, 0.84)
eps = np.linspace(-0.13, 0.07, 81)
ax.plot(eps, [ANN.energy(e, 1) for e in eps], color=BLUE, lw=1.0)
ax.plot(eps, [ANN.energy(e, 2) for e in eps], color=RED, lw=1.0, ls=(0, (3.5, 1.6)))
ax.axhline(np.pi, color='0.55', lw=0.5, ls=':'); ax.plot([0], [np.pi], 'o', ms=2.6, color='k', zorder=5)
ax.set_xlim(-0.13, 0.07); ax.set_ylim(1.0, 5.5); ax.set_xticks([-0.1, 0, 0.05]); ax.set_xticklabels(['$-0.1$', '$0$', '$0.05$'])
ax.set_yticks([np.pi]); ax.set_yticklabels([r'$\pi$'])
ax.tick_params(labelsize=6, pad=1.2, length=2)
ax.set_xlabel(r'$\epsilon$', labelpad=0.2, fontsize=7); ax.set_ylabel(r'$E[\theta_k+\epsilon\eta]$', labelpad=0.5, fontsize=7)
ax.text(0.058, 3.55, '$n_1$', color=BLUE, fontsize=7, ha='center'); ax.text(-0.104, 3.35, '$n_2$', color=RED, fontsize=7, ha='center')
ctitle(ax, [('(b)  ', 'k'), (r'$\partial_z\mathcal{G}\neq0$', 'k')])

# (c) lambda = 1/2 on the square, G = h(zbar)
ax = ax6(2.50, 0.27, 0.86, 0.84)
eps = np.linspace(-0.22, 0.22, 45)
for H, lab in [(0*XX, r'$h=0$'), (0.5*np.exp(XX - 1j*YY), r'$h=\frac{1}{2}e^{\bar z}$')]:
    ax.plot(eps, [E_square_h(e, 1, H) for e in eps], color=BLUE, lw=1.0)
    ax.plot(eps, [E_square_h(e, 2, H) for e in eps], color=RED, lw=1.0, ls=(0, (3.5, 1.6)))
    E0 = E_square_h(0, 1, H); ax.plot([0], [E0], 'o', ms=2.6, color='k', zorder=5)
    ax.text(0.0, E0 + 0.07, lab, fontsize=6.3, ha='center', va='bottom')
ax.set_xlim(-0.22, 0.22); ax.set_ylim(-0.08, 1.25); ax.set_xticks([-0.2, 0, 0.2]); ax.set_xticklabels(['$-0.2$', '$0$', '$0.2$'])
ax.set_yticks([0, 0.6, 1.2]); ax.tick_params(labelsize=6, pad=1.2, length=2)
ax.set_xlabel(r'$\epsilon$', labelpad=0.2, fontsize=7)
ctitle(ax, [('(c)  ', 'k'), (r'$\partial_z\mathcal{G}=0$', 'k')])
save(fig, 'fig_energy', png_dpi=250)
print('fig_energy: annulus E0 = %.6f (pi = %.6f), square h=e^zbar/2 E0 = %.6f'
      % (ANN.energy(0, 1), np.pi, E_square_h(0, 1, 0.5*np.exp(XX - 1j*YY))))
print('figures written to', os.path.abspath(OUT))
