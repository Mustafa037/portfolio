"""Sub-pixel edge localisation and robust line fitting.

All measurements in this package start here: an intensity profile is sampled across an
edge, the edge is located to a fraction of a pixel, and many such points are combined
into a line (or circle) with outlier rejection.
"""
import cv2
import numpy as np


def sample_line(img, p, d, ts):
    """Bilinear samples of `img` at p + t*d for every t in `ts`."""
    xs = (p[0] + ts * d[0]).astype(np.float32)[None]
    ys = (p[1] + ts * d[1]).astype(np.float32)[None]
    return cv2.remap(img, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]


def parabolic_peak(v, i):
    """Sub-sample position of the extremum at index i (3-point parabola)."""
    if i <= 0 or i >= len(v) - 1:
        return float(i)
    a, b, c = float(v[i - 1]), float(v[i]), float(v[i + 1])
    den = a - 2.0 * b + c
    return i + (0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0)


def gradient_edge(profile, smooth=1.0):
    """Sub-sample index of the strongest intensity step (either polarity).

    For a straight edge blurred by a symmetric point-spread function the gradient peak is the
    geometric edge, independent of contrast and threshold."""
    v = np.asarray(profile, np.float32)
    g = np.abs(np.gradient(cv2.GaussianBlur(v[None], (0, 0), smooth)[0]))
    i = int(np.argmax(g[2:-2])) + 2
    return parabolic_peak(g, i)


def first_dark_edge(profile, drop=28.0, n_bg=10):
    """Profile runs from a bright background INTO a dark object (back-lit silhouette).

    Returns the sub-sample index of the first significant darkening, refined at its local
    gradient peak, or NaN. Specular highlights on metal can only make the object look smaller,
    never larger, so the first darkening seen from outside is the robust boundary."""
    v = np.asarray(profile, np.float32)
    if len(v) < n_bg + 6:
        return np.nan
    bg = float(np.median(v[:n_bg]))
    k = np.flatnonzero(v < bg - drop)
    if not len(k):
        return np.nan
    k = int(k[0])
    d = -np.gradient(v)
    a, b = max(k - 8, 1), min(k + 4, len(v) - 2)
    if b <= a:
        return np.nan
    j = int(np.argmax(d[a:b])) + a
    return parabolic_peak(d, j)


def edge_points_along(img, p0, p1, outward, n=120, half=20.0, step=0.25, span=(0.1, 0.9), finder=None):
    """Sub-pixel edge points along the segment p0 -> p1.

    Profiles are sampled perpendicular to the segment, from outside (direction `outward`) to
    inside, so that `finder` always sees background first. Returns an (N, 2) array."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    t = (p1 - p0) / np.linalg.norm(p1 - p0)
    nrm = np.array([-t[1], t[0]])
    if nrm @ np.asarray(outward, float) < 0:
        nrm = -nrm
    ts = np.arange(half, -half, -step)                 # outside -> inside
    finder = finder or gradient_edge
    pts = []
    for s in np.linspace(span[0], span[1], n):
        o = p0 + (p1 - p0) * s
        e = finder(sample_line(img, o, nrm, ts))
        if np.isfinite(e):
            pts.append(o + nrm * (half - e * step))
    return np.array(pts, float).reshape(-1, 2)


def fit_line_robust(points, iters=6, k=2.5, floor=0.3):
    """Least-squares line with iterative outlier rejection.

    Returns (point, unit_direction, rms_of_inliers, n_inliers)."""
    P = np.asarray(points, np.float32).reshape(-1, 2)
    P = P[np.isfinite(P).all(1)]
    if len(P) < 3:
        raise ValueError("not enough edge points for a line fit")
    m = np.ones(len(P), bool)
    for _ in range(iters):
        vx, vy, x0, y0 = cv2.fitLine(P[m], cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        e = (P[:, 0] - x0) * vy - (P[:, 1] - y0) * vx
        m = np.abs(e) < max(k * 1.4826 * np.median(np.abs(e[m])), floor)
    return np.array([x0, y0], float), np.array([vx, vy], float), float(e[m].std()), int(m.sum())


def ransac_line(points, thr=0.6, iters=400, seed=0):
    """RANSAC line (largest set of points within `thr` px), refined by least squares.
    Used where a large share of the edge points can be wrong, e.g. a polished surface whose
    reflection pushes a whole stretch of the edge inwards."""
    P = np.asarray(points, float).reshape(-1, 2)
    P = P[np.isfinite(P).all(1)]
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        i, j = rng.choice(len(P), 2, replace=False)
        d = P[j] - P[i]
        if np.hypot(*d) < 1e-6:
            continue
        n = np.array([-d[1], d[0]]) / np.hypot(*d)
        inl = np.abs((P - P[i]) @ n) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    vx, vy, x0, y0 = cv2.fitLine(P[best].astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    return np.array([x0, y0], float), np.array([vx, vy], float), int(best.sum()), len(P)


def intersect(line_a, line_b):
    """Intersection of two lines given as (point, direction)."""
    (p, u), (q, v) = line_a[:2], line_b[:2]
    s = np.linalg.solve(np.array([u, -v]).T, q - p)
    return p + u * s[0]
