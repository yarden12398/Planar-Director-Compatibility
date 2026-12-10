"""
streamlines.py -- evenly spaced integral curves ("streamlines") of a planar director field.

What is drawn
-------------
An integral curve of the director is a curve r(t) that is everywhere tangent to n:
        dr/dt = n(r) = (cos theta, sin theta).
Because |n| = 1, the parameter t is the arclength.  The last column of Figs. 3-4 and
Fig. 6(a) shows such curves for n_1 (blue) and n_2 (red); small arrowheads point along +n.

How the curves are placed (Jobard & Lefer, 1997)
------------------------------------------------
1. Start a curve at a seed point and integrate forward (+n) and backward (-n) with RK4.
2. Stop when the curve leaves the plot window, reaches a point where the director is not
   defined (the field function returns None there, e.g. |f| >= 2 or at a zero of f),
   turns by more than ~60 degrees within one step (a singular point), or comes closer than
   d_test = 0.5 d_sep to an already accepted curve.
3. Accept the curve if it is long enough, then queue new seed points at distance d_sep on
   both sides of it.  Repeat until no seed is left.  A coarse lattice of extra seeds fills
   regions that are not reached from the first seed.
This gives curves roughly d_sep apart, so the density of lines is uniform and carries no
meaning -- only the direction of the curves does.

Accuracy: RK4 with step h = 0.12 d_sep has a local error ~h^5 |n''|; verify_paper.py checks
that every drawn segment is tangent to n to better than 0.1 degree.
"""
import numpy as np


class _Grid:
    """A uniform 'hash grid' of the points of accepted curves.  Each point is stored in the
    square cell that contains it, so 'is there a point within distance d of p?' only needs
    the 3 x 3 neighbouring cells (valid because d <= cell size)."""

    def __init__(self, xl, yl, cell):
        self.x0, self.y0, self.c = xl[0], yl[0], cell
        self.cells = {}

    def _key(self, p):
        return int((p[0] - self.x0)//self.c), int((p[1] - self.y0)//self.c)

    def add(self, pts, tag):
        for p in pts:
            self.cells.setdefault(self._key(p), []).append((p[0], p[1], tag))

    def near(self, p, d, ignore_tag=None):
        i, j = self._key(p); d2 = d*d
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for (qx, qy, t) in self.cells.get((i + di, j + dj), ()):
                    if t != ignore_tag and (qx - p[0])**2 + (qy - p[1])**2 < d2:
                        return True
        return False


def even_streamlines(field, xl, yl, d_sep, d_test=0.5, h=None, seeds=None, min_len=None, max_steps=4000):
    """Compute evenly spaced integral curves.

    field   : function (x, y) -> complex unit number n = n_x + i n_y, or None where the
              director is undefined;
    xl, yl  : the plot window (xmin, xmax), (ymin, ymax);
    d_sep   : target distance between neighbouring curves;
    d_test  : a curve stops when it comes within d_test*d_sep of another curve;
    h       : RK4 step (default 0.12 d_sep);
    seeds   : list of starting points (default: the centre of the window).
    Returns a list of (N, 2) arrays of points, each ordered along +n."""
    h = h or 0.12*d_sep
    dt = d_test*d_sep
    min_len = min_len or 1.5*d_sep
    grid = _Grid(xl, yl, d_sep)
    inside = lambda p: xl[0] <= p[0] <= xl[1] and yl[0] <= p[1] <= yl[1]

    def vel(p):
        """the director at p as a real 2-vector, or None."""
        n = field(p[0], p[1])
        return None if n is None else np.array([n.real, n.imag])

    def rk4(p, sgn):
        """one classical Runge-Kutta step of dr/dt = sgn * n(r); None if it cannot be taken."""
        k1 = vel(p)
        if k1 is None: return None
        k2 = vel(p + 0.5*sgn*h*k1)
        if k2 is None: return None
        k3 = vel(p + 0.5*sgn*h*k2)
        if k3 is None: return None
        k4 = vel(p + sgn*h*k3)
        if k4 is None: return None
        # k1, k4 are unit vectors: k1.k4 < 0.5 means the director turned by more than 60 deg
        # within one step, which happens only next to a singular point -> stop the curve there
        if k1 @ k4 < 0.5: return None
        return p + sgn*h*(k1 + 2*k2 + 2*k3 + k4)/6

    lag = int(3*d_sep/h)          # when testing self-approach, ignore the last 3 d_sep of the curve

    def trace(seed, tag):
        halves = []
        for sgn in (+1, -1):                       # forward (+n) and backward (-n) halves
            pts = [seed]; p = seed
            for k in range(max_steps):
                q = rk4(p, sgn)
                if q is None or not inside(q) or grid.near(q, dt):
                    break
                # stop when the curve comes back to itself (closed orbits), tested every 4 steps
                if k % 4 == 0 and len(pts) > lag:
                    old = np.asarray(pts[:-lag])
                    if np.min((old[:, 0] - q[0])**2 + (old[:, 1] - q[1])**2) < dt*dt:
                        break
                pts.append(q); p = q
            halves.append(pts)
        fwd, bwd = halves
        return np.array(bwd[::-1] + fwd[1:])        # one curve ordered along +n

    lines, queue, tag = [], [], 0
    if seeds is None:
        seeds = [np.array([0.5*(xl[0] + xl[1]), 0.5*(yl[0] + yl[1]) + 1e-3])]
    queue.extend(np.asarray(s, float) for s in seeds)
    # fall-back seeds on a coarse lattice, so that disconnected regions are also filled
    lat = [np.array([x, y]) for x in np.arange(xl[0] + 0.5*d_sep, xl[1], 2*d_sep)
           for y in np.arange(yl[0] + 0.5*d_sep, yl[1], 2*d_sep)]
    li = 0
    while queue or li < len(lat):
        if queue:
            s = queue.pop(0)
        else:
            s = lat[li]; li += 1
        if not inside(s) or vel(s) is None or grid.near(s, d_sep):
            continue                                # seed outside, undefined, or too crowded
        line = trace(s, tag)
        seg = np.diff(line, axis=0)
        L = np.sum(np.hypot(seg[:, 0], seg[:, 1])) if len(line) > 1 else 0.0
        if L < min_len:
            continue                                # too short to be useful
        lines.append(line); grid.add(line, tag); tag += 1
        # new candidate seeds at distance d_sep on both sides of the accepted curve
        step = max(1, int(0.5*d_sep/h))
        for k in range(0, len(line) - 1, step):
            t = line[min(k + 1, len(line) - 1)] - line[k]; nt = np.hypot(*t)
            if nt == 0: continue
            nrm = np.array([-t[1], t[0]])/nt        # unit normal to the curve
            queue.append(line[k] + d_sep*nrm); queue.append(line[k] - d_sep*nrm)
    return lines


def draw_streamlines(ax, lines, color, lw=0.55, arrow_every=None, arrow_size=3.2, zorder=3, alpha=1.0):
    """Draw the curves on a matplotlib axis, with an arrowhead (pointing along +n) every
    `arrow_every` units of arclength, centred along each curve."""
    from matplotlib.collections import LineCollection
    ax.add_collection(LineCollection(lines, colors=color, linewidths=lw, zorder=zorder, alpha=alpha,
                                     capstyle='round', joinstyle='round'))
    if not arrow_every:
        return
    for line in lines:
        seg = np.diff(line, axis=0); ds = np.hypot(seg[:, 0], seg[:, 1]); s = np.concatenate([[0], np.cumsum(ds)])
        L = s[-1]                                   # total length of this curve
        if L < 0.6*arrow_every:
            continue
        marks = np.arange(0.5*(L % arrow_every) + 0.5*arrow_every if L > arrow_every else 0.5*L, L, arrow_every)
        for m in marks:
            k = min(np.searchsorted(s, m), len(line) - 1); k0 = max(k - 1, 0)
            p, q = line[k0], line[k]                # the arrow points from p to q, i.e. along +n
            if np.allclose(p, q): continue
            ax.annotate('', xy=q, xytext=p, zorder=zorder + 0.1,
                        arrowprops=dict(arrowstyle='-|>', color=color, lw=0, shrinkA=0, shrinkB=0,
                                        mutation_scale=arrow_size, alpha=alpha))
