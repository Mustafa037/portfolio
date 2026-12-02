"""Turned (rotational) part on a back-lit panel: axial lengths from the silhouette.

Pipeline
  1. scale from the light panel's known width (the panel is the background *and* the ruler)
  2. silhouette with a locally normalised threshold (panel brightness is not uniform)
  3. shaft axis from sub-pixel top / bottom edges near the tip
  4. radius profile on both sides of the axis, read from OUTSIDE in: shiny metal can only make
     the silhouette look smaller, so short dips are reflections and are removed with a
     running maximum; plateaus are taken from upper percentiles for the same reason
  5. each step (flat end, groove, collar, body) is located coarsely on the profile, then the
     face itself is re-measured with sub-pixel horizontal edge profiles at several heights
  6. plausibility checks - a wrong number is worse than no number
"""
import cv2
import numpy as np

from .kenar import fit_line_robust, first_dark_edge, gradient_edge, ransac_line, sample_line


class MeasurementError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- scale
def panel_scale(gray, short_side_mm):
    """px/mm from the bright panel's short side (distance between its two long edges)."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 2)
    p99 = float(np.percentile(g[::4, ::4], 99))
    m = (g > 0.6 * p99).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(m)
    i = 1 + int(np.argmax(st[1:, 4]))
    panel = (lb == i).astype(np.uint8)
    cs, _ = cv2.findContours(panel, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    panel = np.zeros_like(panel)
    cv2.fillConvexPoly(panel, hull, 1)                 # the part lying on the panel must stay inside
    box = cv2.boxPoints(cv2.minAreaRect(hull))
    L = [np.linalg.norm(box[(k + 1) % 4] - box[k]) for k in range(4)]
    k0 = int(np.argmax(L[:2]))
    c0, lines = box.mean(0), []
    for k in (k0, k0 + 2):                             # the two long sides
        p, q = box[k % 4], box[(k + 1) % 4]
        t = (q - p) / np.linalg.norm(q - p)
        nrm = np.array([-t[1], t[0]])
        nrm = nrm if nrm @ ((p + q) / 2 - c0) > 0 else -nrm
        pts = []
        for s in np.linspace(0.1, 0.9, 150):
            o = p + (q - p) * s
            ts = np.arange(-60, 30, 0.25)              # inside (bright) -> outside (dark)
            v = sample_line(g, o, nrm, ts)
            if np.median(v[:40]) < 0.8 * p99:
                continue                               # the part covers the panel edge here
            pts.append(o + nrm * ts[0] + nrm * gradient_edge(v) * 0.25)
        lines.append(fit_line_robust(np.array(pts)))
    (a, u), (b, _) = lines[0][:2], lines[1][:2]
    width_px = abs((b - a) @ np.array([-u[1], u[0]]))
    return width_px / short_side_mm, cv2.erode(panel, np.ones((41, 41), np.uint8)) > 0


# ----------------------------------------------------------------------------- helpers
def running_max(x, w):
    x = np.nan_to_num(np.asarray(x, float), nan=-1e9)
    pad = np.pad(x, (w // 2, w // 2), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(pad, w).max(axis=1)


def upper(s, r, a, b, q=90):
    """Plateau value between s=a and s=b; upper percentile because reflections only lower r."""
    v = r[(s >= a) & (s <= b)]
    v = v[np.isfinite(v) & (v > -1e8)]
    if not len(v):
        raise MeasurementError(f"no profile data between {a:.1f} and {b:.1f} mm")
    return float(np.percentile(v, q))


def persistent_crossing(s, r, level, start, end, persist_mm, rising=True):
    """First s in [start, end] after which r stays beyond `level` for persist_mm."""
    idx = np.flatnonzero((s >= start) & (s <= end))
    n = max(int(round(persist_mm / max(np.median(np.diff(s)), 1e-6))), 2)
    for i in idx:
        w = r[i:i + n]
        if len(w) == n and ((w >= level).all() if rising else (w < level).all()):
            return float(s[i])
    raise MeasurementError(f"step at level {level:.2f} mm not found between {start:.1f} and {end:.1f} mm")


# ----------------------------------------------------------------------------- main
def measure_turned_part(bgr, panel_short_mm, search_mm=8.0, step_px=1):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    px, panel = panel_scale(gray, panel_short_mm)

    # 2. silhouette, threshold relative to the local panel brightness
    # panel brightness = smooth quadratic surface fitted to the clearly bright panel pixels
    small = cv2.resize(gray, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA)
    pm = cv2.resize(panel.astype(np.uint8), small.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    sel = pm & (small > 0.8 * np.percentile(small[pm], 95))
    yy, xx = np.nonzero(sel)
    A = lambda x, y: np.c_[np.ones_like(x), x, y, x * x, x * y, y * y].astype(np.float64)
    coef = np.linalg.lstsq(A(xx / 100, yy / 100), small[sel].astype(np.float64), rcond=None)[0]
    Yg, Xg = np.mgrid[0:gray.shape[0], 0:gray.shape[1]].astype(np.float64) / 800
    bg = (coef[0] + coef[1] * Xg + coef[2] * Yg + coef[3] * Xg ** 2 + coef[4] * Xg * Yg + coef[5] * Yg ** 2).astype(np.float32)
    m = ((gray < 0.72 * bg) & panel).astype(np.uint8)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2 or st[1:, 4].max() < 2000:
        raise MeasurementError("no part on the panel")
    m = lb == 1 + int(np.argmax(st[1:, 4]))

    # 3. which end is the thin shaft tip? flip so that the tip is on the left
    xs = np.flatnonzero(m.any(0))
    thick = lambda x: m[:, x].sum()
    left = np.median([thick(x) for x in range(xs[0] + 5, xs[0] + int(6 * px), 3)])
    right = np.median([thick(x) for x in range(xs[-1] - int(6 * px), xs[-1] - 5, 3)])
    flip = right < left
    if flip:
        gray, m = gray[:, ::-1].copy(), m[:, ::-1].copy()
        xs = np.flatnonzero(m.any(0))
    x_tip0 = xs[0]
    ys = [np.flatnonzero(m[:, x]) for x in range(x_tip0 + int(px), x_tip0 + int(8 * px), 3)]
    ym = float(np.median([(c.min() + c.max()) / 2 for c in ys if len(c)]))
    G = cv2.GaussianBlur(gray, (0, 0), 1.0)
    W = int(search_mm * px)
    top, bot = [], []
    for x in range(x_tip0 + int(1.0 * px), x_tip0 + int(8.0 * px), 2):
        col = G[:, x]
        e = first_dark_edge(col[int(ym) - W:int(ym) + 1])
        top.append((x, int(ym) - W + e))
        e = first_dark_edge(col[int(ym):int(ym) + W + 1][::-1])
        bot.append((x, int(ym) + W - e))
    lt, lb_ = ransac_line(top), ransac_line(bot)          # reflections shift whole stretches inwards
    u = (lt[1] if lt[1][0] > 0 else -lt[1]) + (lb_[1] if lb_[1][0] > 0 else -lb_[1])
    u /= np.linalg.norm(u)
    xc = x_tip0 + 4 * px
    y_top = lt[0][1] + (xc - lt[0][0]) * lt[1][1] / lt[1][0]
    y_bot = lb_[0][1] + (xc - lb_[0][0]) * lb_[1][1] / lb_[1][0]
    yc = (y_top + y_bot) / 2
    angle = float(np.degrees(np.arctan2(u[1], u[0])))
    R = cv2.getRotationMatrix2D((float(xc), float(yc)), angle, 1.0)
    Gr = cv2.warpAffine(G, R, gray.shape[::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    yi = int(round(yc))

    # 4. radius profiles (mm), both sides, read from outside in
    x_lo, x_hi = int(x_tip0 - 1.0 * px), int(min(x_tip0 + 36 * px, gray.shape[1] - 2))
    xr = np.arange(x_lo, x_hi, step_px)
    ru = np.array([W - first_dark_edge(Gr[yi - W:yi + 1, x]) for x in xr]) / px
    ra = np.array([W - first_dark_edge(Gr[yi:yi + W + 1, x][::-1]) for x in xr]) / px
    # tip: horizontal profile along the axis, from the left
    row = Gr[yi - 2:yi + 3].mean(0)
    xb = int(x_tip0 - 3 * px)
    s0 = xb + first_dark_edge(row[xb:int(x_tip0 + 2 * px)])
    s = (xr - s0) / px                                 # axial coordinate, 0 = tip
    ruf, raf = running_max(ru, 11), running_max(ra, 11)

    def face(s_coarse, offsets_mm, half_mm=0.6):
        """Sub-pixel position (mm from tip) of a face, median of horizontal gradient edges."""
        x0 = s0 + s_coarse * px
        ts = np.arange(-half_mm * px, half_mm * px, 0.25)
        e = [x0 + ts[0] + gradient_edge(sample_line(Gr, (x0, yi + o * px), (1.0, 0.0), ts)) * 0.25
             for o in offsets_mm]
        return (float(np.median(e)) - s0) / px

    between = lambda r1, r2, sign: [sign * (r1 + f * (r2 - r1)) for f in (0.3, 0.45, 0.6, 0.75)]

    # 5a. flat: the side whose profile rises first (the other side first rises at the collar)
    rise = {}
    for name, r in (("top", ruf), ("bottom", raf)):
        base = upper(s, r, 2.0, 5.0)
        try:
            rise[name] = persistent_crossing(s, r, base + 0.5, 5.0, 30.0, 0.5)
        except MeasurementError:
            rise[name] = np.inf
    side = min(rise, key=rise.get)
    rd, rdf, sign = (ru, ruf, -1) if side == "top" else (ra, raf, 1)
    r_flat = upper(s, rdf, 2.0, rise[side] - 1.0)
    r_full = upper(s, rdf, rise[side] + 0.6, rise[side] + 2.0)
    flat_end = face(persistent_crossing(s, rdf, (r_flat + r_full) / 2, 3.0, 30.0, 0.5), between(r_flat, r_full, sign))

    # 5b. groove: both sides dip below their plateau
    pu, pa = upper(s, ru, flat_end + 0.5, flat_end + 1.8), upper(s, ra, flat_end + 0.5, flat_end + 1.8)
    dip = (pu - ruf > 0.15) & (pa - raf > 0.15) & (s > flat_end + 1.0) & (s < flat_end + 9.0)
    idx = np.flatnonzero(dip)
    if not len(idx):
        raise MeasurementError("groove not found")
    run = max(np.split(idx, np.flatnonzero(np.diff(idx) > 2) + 1), key=len)
    g_lo, g_hi = s[run[0]], s[run[-1]]
    r_groove = float(np.median(((ru + ra) / 2)[run]))
    r_round = (pu + pa) / 2
    rows = between(r_groove + (pu - r_round), pu, -1) + between(r_groove + (pa - r_round), pa, 1)
    groove_a, groove_b = face(g_lo, rows), face(g_hi, rows)

    # 5c. collar and body faces on the mean profile (independent of the axis offset)
    rm = (ru + ra) / 2
    rmf = running_max(rm, 11)
    r_shaft = upper(s, rm, groove_b + 0.5, groove_b + 2.5)
    collar_c = persistent_crossing(s, rmf, r_shaft + 0.6, groove_b + 1.0, 30.0, 1.0)
    r_collar = upper(s, rm, collar_c + 0.8, collar_c + 3.0)
    body_c = persistent_crossing(s, rmf, r_collar + 0.6, collar_c + 1.5, 34.0, 1.0)
    r_body = upper(s, rm, body_c + 0.6, body_c + 1.5, q=50)
    # the axis was taken half-way between the flat and the round edge, so true radii sit `off`
    # further out on one side and `off` closer on the other
    off = (pu - pa) / 2
    rows_for = lambda r1, r2: between(r1 + off, r2 + off, -1) + between(r1 - off, r2 - off, 1)
    collar = face(collar_c, rows_for(r_shaft, r_collar))
    body = face(body_c, rows_for(r_collar, min(r_body, r_collar + 1.5)))
    diameter = float(np.median((ru + ra)[(s > flat_end + 0.6) & (s < groove_a - 0.4)]))

    f = {"flat_end": flat_end, "groove_start": groove_a, "groove_end": groove_b, "collar": collar, "body": body}
    dims = {
        "L1 tip -> flat end": flat_end,
        "L2 flat end -> groove": groove_a - flat_end,
        "L3 groove width": groove_b - groove_a,
        "L4 tip -> collar": collar,
        "L5 collar length": body - collar,
        "L6 groove -> body": body - groove_a,
        "D  shaft diameter": diameter,
    }
    order = [0, flat_end, groove_a, groove_b, collar, body]
    if any(b <= a for a, b in zip(order, order[1:])) or not 0.3 < dims["L3 groove width"] < 3.0:
        raise MeasurementError("implausible step sequence - check that the shaft is horizontal and the flat faces sideways")
    geo = {"profile": (s, ru, ra), "px_per_mm": px, "flip": flip, "rotation": R, "tip_x": s0, "axis_y": yc, "side": side,
           "radii": {"flat": r_flat, "shaft": r_round, "groove": r_groove, "collar": r_collar, "body": r_body}}
    return dims, f, geo
