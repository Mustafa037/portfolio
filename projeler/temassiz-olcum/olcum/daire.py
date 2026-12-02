"""Flat panel: calibration from the part itself, then circle (zone ring) measurement.

The panel's nominal width x height is known from the drawing, so its four corners define a
homography that removes perspective and fixes the scale - no calibration board needed.
Printed ring marks are then located on radial profiles and fitted with a circle.
"""
import cv2
import numpy as np

from .kenar import edge_points_along, fit_line_robust, intersect, parabolic_peak, sample_line


def order_corners(pts):
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, float)
    c = pts.mean(0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    start = int(np.argmin(pts.sum(1)))
    return np.roll(pts, -start, axis=0)


def find_dark_panel(gray):
    """Rough corners of the largest dark quadrilateral (the panel)."""
    g = cv2.GaussianBlur(gray, (0, 0), 2)
    _, m = cv2.threshold(g.astype(np.uint8), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea)
    quad = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True).reshape(-1, 2)
    if len(quad) != 4:
        quad = cv2.boxPoints(cv2.minAreaRect(c))
    return order_corners(quad)


def refine_quad(gray, quad, n=160):
    """Sub-pixel corners: robust line on each side, then side intersections."""
    gray = gray.astype(np.float32)
    c0 = quad.mean(0)
    lines = []
    for i in range(4):
        p, q = quad[i], quad[(i + 1) % 4]
        pts = edge_points_along(gray, p, q, outward=(p + q) / 2 - c0, n=n, half=25, span=(0.08, 0.92))
        lines.append(fit_line_robust(pts))
    return np.array([intersect(lines[i - 1], lines[i]) for i in range(4)]), [l[2] for l in lines]


def rectify(img, corners, size_mm, px_per_mm):
    """Top view of the panel: 1 mm = px_per_mm pixels, origin at the top-left corner."""
    w, h = size_mm
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) * px_per_mm
    H = cv2.getPerspectiveTransform(np.float32(corners), dst)
    size = (int(round(w * px_per_mm)), int(round(h * px_per_mm)))
    return cv2.warpPerspective(img, H, size, flags=cv2.INTER_CUBIC), H


def fit_circle(points, iters=10):
    """Algebraic (Kasa) circle fit refined by Gauss-Newton on geometric distances."""
    P = np.asarray(points, float)
    x, y = P[:, 0], P[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones(len(P))]
    cx, cy, c = np.linalg.lstsq(A, x * x + y * y, rcond=None)[0]
    r = np.sqrt(c + cx * cx + cy * cy)
    for _ in range(iters):
        dx, dy = x - cx, y - cy
        d = np.hypot(dx, dy)
        J = np.c_[-dx / d, -dy / d, -np.ones(len(P))]
        step = np.linalg.lstsq(J, -(d - r), rcond=None)[0]
        cx, cy, r = cx + step[0], cy + step[1], r + step[2]
        if np.abs(step).max() < 1e-7:
            break
    res = np.hypot(x - cx, y - cy) - r
    return np.array([cx, cy]), float(r), float(res.std())


def ring_points(img, center, radius, n_rays=360, search=12.0, step=0.25, min_contrast=12.0):
    """Points on a thin bright printed ring: intensity peak along each ray (sub-pixel).
    Rays that miss the mark (dashed print, scratches) are skipped by the contrast test."""
    img = img.astype(np.float32)
    ts = np.arange(radius - search, radius + search, step)
    pts = []
    for a in np.linspace(0, 2 * np.pi, n_rays, endpoint=False):
        d = np.array([np.cos(a), np.sin(a)])
        v = cv2.GaussianBlur(sample_line(img, center, d, ts)[None], (0, 0), 1.5)[0]
        i = int(np.argmax(v))
        if v[i] - np.median(v) < min_contrast or i in (0, len(v) - 1):
            continue
        pts.append(np.asarray(center) + d * ts[0] + d * parabolic_peak(v, i) * step)
    return np.array(pts, float).reshape(-1, 2)


def measure_ring(img, center_guess, radius_guess, **kw):
    """Fit a circle to a printed ring; two passes so the second search is centred on the first fit."""
    c, r = np.asarray(center_guess, float), float(radius_guess)
    for search in (kw.pop("search", 12.0), 4.0):
        pts = ring_points(img, c, r, search=search, **kw)
        c, r, rms = fit_circle(pts)
        keep = np.abs(np.hypot(*(pts - c).T) - r) < max(3 * rms, 0.5)
        c, r, rms = fit_circle(pts[keep])
    return c, r, rms, int(keep.sum())
