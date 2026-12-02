"""Wire harness: colour identification, tracing and centre-line length.

Colours are classified in CIE Lab with a down-weighted lightness term (shading on a round wire
changes L* far more than a*/b*). Striped insulation is recognised structurally: a thin coloured
band running alongside a white band is a stripe, not a separate wire.
"""
import cv2
import numpy as np

# nominal insulation colours (sRGB) -> Lab prototypes; teach once from a reference shot in practice
COLOURS = {
    "kırmızı": (200, 35, 40), "mavi": (40, 90, 200), "sarı": (230, 200, 30), "yeşil": (40, 150, 60),
    "beyaz": (236, 236, 232), "kahverengi": (120, 75, 40), "siyah": (35, 35, 38), "turuncu": (235, 120, 30),
}
FAMILY = {"sarı": "sy", "yeşil": "sy", "beyaz": "bm", "mavi": "bm"}


def to_lab(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255
    lab[..., 1:] -= 128
    return lab


def prototypes(colours=COLOURS):
    names = list(colours)
    rgb = np.uint8([[colours[n][::-1] for n in names]])            # to BGR for OpenCV
    return names, to_lab(rgb)[0]


def classify(bgr, colours=COLOURS, bg_delta=8.0, w_light=0.3, max_dist=45.0):
    """Label image: 0 = background, k = index into names (1-based).
    The background test mostly ignores lightness, so cast shadows stay background."""
    names, P = prototypes(colours)
    lab = to_lab(cv2.GaussianBlur(bgr, (5, 5), 0))
    bg = np.median(lab.reshape(-1, 3), axis=0)
    d_bg = np.sqrt(0.05 * (lab[..., 0] - bg[0]) ** 2 + ((lab[..., 1:] - bg[1:]) ** 2).sum(-1))
    w = np.array([w_light, 1.0, 1.0], np.float32)
    d = np.sqrt((((lab[..., None, :] - P[None, None]) ** 2) * w).sum(-1))
    lab_idx = np.argmin(d, axis=2) + 1
    lab_idx[(d_bg < bg_delta) | (d.min(axis=2) > max_dist)] = 0
    return lab_idx.astype(np.uint8), names


def bands(labels, names, x, y0, y1, half=3, min_px=6):
    """Wires crossing column x: list of (y_start, y_end, name), top to bottom.
    Adjacent runs of the same colour family are merged; yellow+green -> 'sarı/yeşil',
    white + thin blue alongside -> 'beyaz/mavi'."""
    col = labels[y0:y1, x - half:x + half + 1]
    lab = np.array([np.bincount(r[r > 0], minlength=len(names) + 1)[1:].argmax() + 1 if (r > 0).sum() > half else 0 for r in col])
    fam = lambda k: FAMILY.get(names[k - 1], names[k - 1])
    runs, y = [], 0
    while y < len(lab):
        if lab[y] == 0:
            y += 1
            continue
        e = y
        while e < len(lab) and lab[e] > 0 and fam(lab[e]) == fam(lab[y]):
            e += 1
        runs.append([y0 + y, y0 + e, lab[y:e]])
        y = e
    out = []
    for a, b, ll in runs:
        if b - a < min_px:
            continue
        cnt = np.bincount(ll, minlength=len(names) + 1)[1:]
        name = names[int(cnt.argmax())]
        frac = lambda n: cnt[names.index(n)] / cnt.sum()
        if name in ("sarı", "yeşil"):
            name = "sarı/yeşil" if min(frac("sarı"), frac("yeşil")) > 0.08 else name
        if name in ("beyaz", "mavi") and min(frac("beyaz"), frac("mavi")) > 0.08:
            name = "beyaz/mavi"
        out.append([a, b, name])
    return out


def trace(labels, names, y_start, name, x_ref, x_from, x_to, step=8, window=30):
    """Follow one wire from (x_ref, y_start) column by column; returns [(x, y), ...]."""
    allowed = {k + 1 for k, n in enumerate(names) if n in name.split("/")}
    pts, y = [], float(y_start)
    for direction in (-1, 1):
        y, end = float(y_start), (x_from if direction < 0 else x_to)
        for x in range(x_ref, end, direction * step):
            col = labels[max(int(y) - window, 0):int(y) + window, x]
            hit = np.flatnonzero(np.isin(col, list(allowed)))
            if len(hit) < 4:
                continue
            parts = np.split(hit, np.flatnonzero(np.diff(hit) > 2) + 1)
            best = min(parts, key=lambda q: abs(q.mean() - window))
            y = max(int(y) - window, 0) + best.mean()
            pts.append((x, y))
    return sorted(set(pts))


def wire_mask(bgr, labels, names, name, min_chroma=12.0):
    """Mask of the wire with colour `name`. Shape comes from 'any coloured foreground' so the
    darker edges of a round wire are not lost; grey metal terminals (low chroma) are excluded."""
    lab = to_lab(cv2.GaussianBlur(bgr, (5, 5), 0))
    fg = ((labels > 0) & (np.hypot(lab[..., 1], lab[..., 2]) > min_chroma)).astype(np.uint8)
    n, lb, _, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    k = np.bincount(lb[labels == names.index(name) + 1], minlength=n)[1:].argmax() + 1
    return lb == k


# ----------------------------------------------------------------------------- length
def thin(mask):
    """Zhang-Suen thinning (vectorised)."""
    img = (mask > 0).astype(np.uint8)
    img = np.pad(img, 1)
    while True:
        changed = False
        for it in (0, 1):
            P = [np.roll(np.roll(img, -dy, 0), -dx, 1) for dy, dx in
                 ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))]
            B = sum(P)
            A = sum(((P[i] == 0) & (P[(i + 1) % 8] == 1)) for i in range(8))
            c1 = (P[0] * P[2] * P[4] == 0) if it == 0 else (P[0] * P[2] * P[6] == 0)
            c2 = (P[2] * P[4] * P[6] == 0) if it == 0 else (P[0] * P[4] * P[6] == 0)
            rm = (img == 1) & (B >= 2) & (B <= 6) & (A == 1) & c1 & c2
            if rm.any():
                img[rm] = 0
                changed = True
        if not changed:
            return img[1:-1, 1:-1].astype(bool)


def longest_path(skel):
    """Longest geodesic path through a skeleton (two breadth-first searches). (N, 2) as (x, y)."""
    from collections import deque
    ys, xs = np.nonzero(skel)
    pix = set(zip(ys.tolist(), xs.tolist()))
    nb = lambda p: [(p[0] + dy, p[1] + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy or dx) and (p[0] + dy, p[1] + dx) in pix]

    def bfs(src):
        prev, q, last = {src: None}, deque([src]), src
        while q:
            last = q.popleft()
            for n in nb(last):
                if n not in prev:
                    prev[n] = last
                    q.append(n)
        return last, prev
    a, _ = bfs(next(iter(pix)))
    b, prev = bfs(a)
    path = [b]
    while prev[path[-1]] is not None:
        path.append(prev[path[-1]])
    return np.array([(x, y) for y, x in path], float)


def centre_line(mask, smooth=15, step=2.0):
    """Smooth, evenly resampled centre line of one wire, extended to the true insulation ends
    (a skeleton stops roughly half a wire width short of each end)."""
    ys, xs = np.nonzero(mask)
    y0, x0 = max(ys.min() - 3, 0), max(xs.min() - 3, 0)
    sub = mask[y0:ys.max() + 4, x0:xs.max() + 4]
    p = longest_path(thin(sub)) + [x0, y0]
    k = smooth
    pad = np.pad(p, ((k, k), (0, 0)), mode="edge")
    p = np.c_[np.convolve(pad[:, 0], np.ones(2 * k + 1) / (2 * k + 1), "valid"),
              np.convolve(pad[:, 1], np.ones(2 * k + 1) / (2 * k + 1), "valid")]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.arange(0, s[-1], step)
    p = np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]
    trim = int(np.ceil(1.5 * k / step))
    p = p[trim:-trim]                                  # drop the forked skeleton ends
    fm = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.7)
    ends = []
    for a, b in ((p[0], p[min(10, len(p) - 1)]), (p[-1], p[-min(11, len(p))])):
        d = (a - b) / np.linalg.norm(a - b)
        q = a.copy()
        while fm[int(round(q[1])), int(round(q[0]))] > 0.5:
            q = q + 0.25 * d
        ends.append(q)
    return np.vstack([ends[0], p, ends[1]])


def polyline_length(points):
    return float(np.hypot(*np.diff(np.asarray(points, float), axis=0).T).sum())
