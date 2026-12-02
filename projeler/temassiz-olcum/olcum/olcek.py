"""Scale and plane pose from a reference rectangle of known size.

A credit-card-sized object (ISO/IEC 7810 ID-1, 85.60 x 53.98 mm) is flat, thin and has sharp
corners: from its four corners alone the camera's tilt and distance to the table plane follow,
so lengths can be measured anywhere on that plane - no printed calibration board required.
Coins were tried first and rejected: their rounded, reflective rim biases the diameter by ~2 %.
"""
import cv2
import numpy as np

from .daire import order_corners
from .kenar import edge_points_along, first_dark_edge, fit_line_robust, intersect

ISO_ID1_MM = (85.60, 53.98)


def background_distance(img_bgr, bg_lab=None):
    """Per-pixel colour distance (CIE Lab, Delta E 76) to the background colour."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img_bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255
    lab[..., 1:] -= 128
    if bg_lab is None:
        bg_lab = np.median(lab.reshape(-1, 3), axis=0)
    return np.linalg.norm(lab - bg_lab, axis=2), bg_lab


def find_reference_rect(img_bgr, size_mm=ISO_ID1_MM, tol=0.12, min_area=5000):
    """Rough corners of the most rectangular blob with the right aspect ratio."""
    D, _ = background_distance(img_bgr)
    m = cv2.morphologyEx((D > 12).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    want = max(size_mm) / min(size_mm)
    best = None
    for c in cs:
        area = cv2.contourArea(c)
        (_, _), (w, h), _ = rect = cv2.minAreaRect(c)
        if area < min_area or min(w, h) == 0:
            continue
        aspect, fill = max(w, h) / min(w, h), area / (w * h)
        if abs(aspect - want) / want < tol and fill > 0.9 and (best is None or area > best[0]):
            best = (area, rect)
    if best is None:
        raise RuntimeError("reference rectangle not found")
    return order_corners(cv2.boxPoints(best[1]))


def refine_rect(img_bgr, quad):
    """Sub-pixel corners from robust side lines, on the colour-distance image."""
    D, _ = background_distance(img_bgr)
    inv = -D                                           # background bright, card dark
    c0 = quad.mean(0)
    lines = []
    for i in range(4):
        p, q = quad[i], quad[(i + 1) % 4]
        pts = edge_points_along(inv, p, q, outward=(p + q) / 2 - c0, n=120, half=20, span=(0.12, 0.88),
                                finder=lambda v: first_dark_edge(v, drop=8.0))
        lines.append(fit_line_robust(pts))
    return np.array([intersect(lines[i - 1], lines[i]) for i in range(4)])


def plane_pose(corners, K, size_mm=ISO_ID1_MM):
    """Rotation / translation of the reference plane (IPPE) and corner reprojection error (px)."""
    c = order_corners(corners)
    top, left = np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[3] - c[0])
    w, h = (max(size_mm), min(size_mm)) if top >= left else (min(size_mm), max(size_mm))
    obj = np.float32([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]])
    ok, rvec, tvec = cv2.solvePnP(obj, np.float32(c), K, None, flags=cv2.SOLVEPNP_IPPE)
    proj = cv2.projectPoints(obj, rvec, tvec, K, None)[0][:, 0]
    return rvec, tvec, float(np.abs(proj - c).max())


def image_to_plane(points, K, rvec, tvec, height=0.0):
    """Back-project image points onto the reference plane (mm). `height` lifts the plane towards
    the camera, e.g. to the centre line of a wire lying on the table."""
    R = cv2.Rodrigues(rvec)[0]
    C = (-R.T @ tvec).ravel()
    p = np.atleast_2d(np.asarray(points, float))
    d = (R.T @ (np.linalg.inv(K) @ np.c_[p, np.ones(len(p))].T)).T
    z = np.sign(C[2]) * height
    return (C + d * ((z - C[2]) / d[:, 2])[:, None])[:, :2]


def tilt_deg(rvec):
    """Angle between the optical axis and the plane normal."""
    return float(np.degrees(np.arccos(abs(cv2.Rodrigues(rvec)[0][2, 2]))))


def mask_inside(img, corners, shrink_px=25, value=(128, 128, 128)):
    """Grey out the inside of the reference card before anything is saved (privacy):
    only the outer edge is needed for the measurement."""
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, np.int32(np.round(corners)), 1)
    m = cv2.erode(m, np.ones((2 * shrink_px + 1,) * 2, np.uint8))
    out = img.copy()
    out[m > 0] = value
    return out
