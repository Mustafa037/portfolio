"""Synthetic test scenes with known ground truth (no customer data).

Each renderer returns (image_bgr, truth). Geometry is drawn in metric units first and then
projected through a pinhole camera, blurred and noised, so the measurement code faces the same
problems as on real images: perspective, optical blur, sensor noise, uneven lighting and
specular reflections.
"""
import cv2
import numpy as np


def _camera(f, size, target, height, tilt_deg):
    """Pinhole camera looking down at the table plane (z = 0) from `height` mm above `target`."""
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])
    R = cv2.Rodrigues(np.radians(np.array(tilt_deg, float)))[0]
    axis = R.T @ np.array([0, 0, 1.0])                 # optical axis in plane coordinates
    C = np.array([target[0], target[1], 0.0]) - axis * (height / axis[2])
    t = -R @ C
    return K, R, t


def _warp_plane(canvas, s, origin, K, R, t, size, border):
    """Project a top-view canvas (s px/mm, origin = plane coords of pixel (0,0)) into the camera."""
    H = K @ np.c_[R[:, :2], t]
    A_inv = np.array([[1 / s, 0, origin[0]], [0, 1 / s, origin[1]], [0, 0, 1.0]])
    return cv2.warpPerspective(canvas, H @ A_inv, size, flags=cv2.INTER_AREA, borderValue=border)


def _finish(img, rng, blur=1.0, noise=2.0):
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), blur)
    img += rng.normal(0, noise, img.shape)
    return np.clip(img + 0.5, 0, 255).astype(np.uint8)


def _texture(shape, rng, amp, scale):
    n = cv2.resize(rng.normal(0, 1, (shape[0] // scale + 2, shape[1] // scale + 2)).astype(np.float32),
                   (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    return amp * n


# ----------------------------------------------------------------------------- 1. flat panel
PANEL_MM = (400.0, 300.0)
PANEL_ZONES = {   # name: (nominal centre, nominal diameters, actual centre, actual diameters)
    "A": ((105, 150), (180, 120), (105.25, 149.80), (180.15, 119.90)),
    "B": ((295, 80), (130,), (294.70, 80.20), (130.72,)),
    "C": ((300, 220), (140, 90), (300.10, 220.30), (140.10, 90.05)),
}


def render_panel(seed=1):
    rng = np.random.default_rng(seed)
    s, origin = 8.0, (-40.0, -40.0)
    w, h = int((PANEL_MM[0] + 80) * s), int((PANEL_MM[1] + 80) * s)
    vv, uu = np.mgrid[0:h, 0:w].astype(np.float32)
    X, Y = uu / s + origin[0], vv / s + origin[1]                  # plane mm of each pixel centre
    canvas = np.full((h, w), 168, np.float32) + _texture((h, w), rng, 6, 40)
    # exact anti-aliased coverage from signed distances (drawing primitives are off by ~0.5 px)
    d_out = np.maximum(np.maximum(-X, X - PANEL_MM[0]), np.maximum(-Y, Y - PANEL_MM[1]))
    plate = np.clip(0.5 - d_out * s, 0, 1)
    canvas = canvas * (1 - plate) + (26 + _texture((h, w), rng, 2.5, 60)) * plate
    marks = np.zeros((h, w), np.float32)
    for _, _, c, ds in PANEL_ZONES.values():
        rho = np.hypot(X - c[0], Y - c[1])
        ang = np.degrees(np.arctan2(Y - c[1], X - c[0])) % 12.0
        for d in ds:
            on = np.clip(np.minimum(ang, 9.0 - ang) * rho * np.pi / 180 * s + 0.5, 0, 1)   # dashed print
            marks = np.maximum(marks, np.clip(0.6 * s - np.abs(rho - d / 2) * s + 0.5, 0, 1) * on)
    canvas = canvas * (1 - marks) + 150 * marks
    K, R, t = _camera(2500, (2400, 1800), (200, 150), 520, (6.0, -3.0, 0.8))
    img = _warp_plane(canvas, s, origin, K, R, t, (2400, 1800), 168)
    img = _finish(img, rng, 1.1, 2.0)
    truth = {"size_mm": PANEL_MM, "zones": PANEL_ZONES}
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), truth


# ----------------------------------------------------------------------------- 2. turned part
TURNED = {"r": 2.5, "flat": 1.2, "tip_r": 1.9, "chamfer": 0.5, "L1": 10.0, "groove": (12.5, 13.7), "r_groove": 2.15,
          "collar": 20.0, "r_collar": 4.0, "body": 24.0, "r_body": 6.0, "block": (30.0, 48.0, -12.0, 14.0)}
TURNED_TRUTH = {"L1 tip -> flat end": 10.0, "L2 flat end -> groove": 2.5, "L3 groove width": 1.2,
                "L4 tip -> collar": 20.0, "L5 collar length": 4.0, "L6 groove -> body": 11.5, "D  shaft diameter": 5.0}
PANEL_SHORT_MM = 70.0


def _radius(sv):
    T = TURNED
    r = np.full_like(sv, T["r"])
    r = np.where(sv < T["chamfer"], T["tip_r"] + (T["r"] - T["tip_r"]) * sv / T["chamfer"], r)
    r = np.where((sv >= T["groove"][0]) & (sv < T["groove"][1]), T["r_groove"], r)
    r = np.where((sv >= T["collar"]) & (sv < T["body"]), T["r_collar"], r)
    r = np.where(sv >= T["body"], T["r_body"], r)
    return r


def render_turned(seed=2, px_mm=18.0, size=(2400, 1500), angle_deg=1.5):
    """Back-lit shaft on a light panel 120 x 70 mm. Tip on the left, flat facing up, a few
    specular highlights on the flat that make the edge look up to 0.45 mm too far inside."""
    rng = np.random.default_rng(seed)
    T = TURNED
    W, H = size
    panel = (110, 115, 110 + int(120 * px_mm), 115 + int(PANEL_SHORT_MM * px_mm))
    tip = np.array([panel[0] + 22 * px_mm, panel[1] + 35 * px_mm])
    a = np.radians(angle_deg)
    ax, nx = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    ss = 4                                                  # supersampling
    cov = np.zeros((H, W), np.float32)
    refl = np.zeros((H, W), np.float32)
    for y0 in range(0, H, 250):
        yy, xx = np.mgrid[y0:min(y0 + 250, H), 0:W].astype(np.float32)
        c_acc, r_acc = 0, 0
        for oy in range(ss):
            for ox in range(ss):
                px_ = xx + (ox + 0.5) / ss - 0.5 - tip[0]
                py_ = yy + (oy + 0.5) / ss - 0.5 - tip[1]
                sv = (px_ * ax[0] + py_ * ax[1]) / px_mm          # along the axis, mm
                dv = (px_ * nx[0] + py_ * nx[1]) / px_mm          # across, + = down
                r = _radius(sv)
                rtop = np.where(sv < T["L1"], np.minimum(r, T["flat"]), r)
                shaft = (sv >= 0) & (sv < T["block"][0]) & (dv <= r) & (-dv <= rtop)
                b0, b1, d0, d1 = T["block"]
                block = (sv >= b0) & (sv < b1) & (dv >= d0) & (dv <= d1)
                inside = shaft | block
                c_acc = c_acc + inside
                # specular highlights hugging the top edge (flat) and one on the bottom edge
                glint = ((((sv > 3.0) & (sv < 3.3)) | ((sv > 5.5) & (sv < 8.0))) & (-dv > rtop - 0.45)) | \
                        ((sv > 16.0) & (sv < 16.3) & (dv > r - 0.35))
                r_acc = r_acc + (inside & glint & shaft)
        cov[y0:y0 + 250] = c_acc / ss ** 2
        refl[y0:y0 + 250] = r_acc / ss ** 2
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    in_panel = (xx >= panel[0]) & (xx < panel[2]) & (yy >= panel[1]) & (yy < panel[3])
    bright = 214 * (1 - 0.07 * (((xx - W / 2) / W) ** 2 * 4 + ((yy - H / 2) / H) ** 2 * 3))
    bg = np.where(in_panel, bright, 22.0)
    metal = 48 + _texture((H, W), rng, 9, 12) + 25 * np.exp(-((yy - tip[1]) / (1.2 * px_mm)) ** 2)
    img = bg * (1 - cov) + metal * cov
    img = img * (1 - refl) + 0.92 * bg * refl
    img = _finish(img, rng, 1.1, 2.0)
    bgr = cv2.merge([img, img, np.clip(img.astype(np.int16) + 4, 0, 255).astype(np.uint8)])
    return bgr, {"dims": TURNED_TRUTH, "panel_short_mm": PANEL_SHORT_MM, "px_mm": px_mm}


# ----------------------------------------------------------------------------- 3. wire colours
WIRES = [("kırmızı", None), ("mavi", None), ("sarı", "yeşil"), ("beyaz", None), ("beyaz", "mavi"),
         ("kahverengi", None), ("siyah", None), ("turuncu", None)]
RGB = {"kırmızı": (196, 38, 42), "mavi": (44, 96, 196), "sarı": (226, 196, 40), "yeşil": (46, 146, 70),
       "beyaz": (232, 232, 228), "kahverengi": (118, 76, 44), "siyah": (40, 40, 44), "turuncu": (230, 122, 36)}


def render_wires(seed=3, size=(2000, 1300), px_mm=16.0):
    rng = np.random.default_rng(seed)
    W, H = size
    ss = 2
    yy, xx = np.mgrid[0:H * ss, 0:W * ss].astype(np.float32) / ss
    beige = np.array([175, 204, 222], np.float32)                   # BGR
    img = np.ones((H * ss, W * ss, 3), np.float32) * beige
    img *= (1 + _texture((H * ss, W * ss), rng, 0.025, 30))[..., None]
    w = 2.6 * px_mm
    names = []
    for i, (base, stripe) in enumerate(WIRES):
        y0 = 150 + i * 138
        amp, ph = 14 + 3 * i, rng.uniform(0, 6.28)
        yc = y0 + amp * np.sin(xx / 520 + ph)
        slope = amp / 520 * np.cos(xx / 520 + ph)
        d = (yy - yc) / np.sqrt(1 + slope ** 2)                    # signed distance to centre line
        x_on = (xx > 120 + 25 * i) & (xx < W - 140 + 15 * i)
        shadow = x_on & (d > -w / 2) & (d < w / 2 + 0.6 * px_mm)
        img[shadow] *= 0.80
        wire = x_on & (np.abs(d) < w / 2)
        col = np.array(RGB[base][::-1], np.float32)
        shade = (0.72 + 0.38 * np.cos(np.clip(d / (w / 2), -1, 1) * 1.35))[..., None]
        layer = col * shade
        if stripe:
            st = (d > -0.05 * w) & (d < 0.25 * w)
            layer = np.where(st[..., None], np.array(RGB[stripe][::-1], np.float32) * shade, layer)
        spec = np.exp(-((d + 0.22 * w) / (0.07 * w)) ** 2)[..., None] * 38
        img = np.where(wire[..., None], np.clip(layer + spec, 0, 255), img)
        names.append(base + ("/" + stripe if stripe else ""))
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    img = np.stack([_finish(img[..., k], rng, 0.9, 2.0) for k in range(3)], axis=2)
    return img, {"names": names}


# ----------------------------------------------------------------------------- 4. wire length
ISO_ID1 = (85.60, 53.98)


def _curve(p0, p1, bulge, n=400):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1 = np.array(p0, float), np.array(p1, float)
    m = (p0 + p1) / 2 + np.array(bulge, float)
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * m + t ** 2 * p1


def render_length(seed=4):
    rng = np.random.default_rng(seed)
    s, origin = 10.0, (-10.0, -10.0)
    w, h = 2600, 2000
    canvas = np.ones((h, w, 3), np.float32) * np.array([175, 204, 222], np.float32)
    canvas *= (1 + _texture((h, w), rng, 0.02, 40))[..., None]
    toc = lambda p: np.int32(np.round((np.asarray(p) - origin) * s * 16))
    # reference card: blank white with a grey border, slightly rotated
    ang = np.radians(4.0)
    Rm = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    corners = np.array([[0, 0], [ISO_ID1[0], 0], [ISO_ID1[0], ISO_ID1[1]], [0, ISO_ID1[1]]]) @ Rm.T + [125, 60]
    vv, uu = np.mgrid[0:h, 0:w].astype(np.float32)
    q = np.stack([uu / s + origin[0], vv / s + origin[1]], -1) - corners.mean(0)
    q = q @ Rm                                                       # card frame, centred
    box = lambda a, b: np.clip(0.5 - np.maximum(np.abs(q[..., 0]) - a, np.abs(q[..., 1]) - b) * s, 0, 1)[..., None]
    outer, inner = box(ISO_ID1[0] / 2, ISO_ID1[1] / 2), box(ISO_ID1[0] / 2 - 2.5, ISO_ID1[1] / 2 - 2.5)
    canvas = canvas * (1 - outer) + np.array([70, 72, 74], np.float32) * (outer - inner) + np.array([238, 238, 236], np.float32) * inner
    del vv, uu, q
    truths = {}
    for name, bgr, (p0, p1, bulge) in (("kırmızı", (42, 38, 196), ((15, 25), (205, 30), (5, 32))),
                                       ("mavi", (196, 96, 44), ((20, 165), (215, 150), (-8, -40)))):
        c = _curve(p0, p1, bulge)
        cv2.polylines(canvas, [toc(c + [0, 0.5])], False, (130, 155, 170), int(3.0 * s), cv2.LINE_AA, 4)   # shadow
        cv2.polylines(canvas, [toc(c)], False, bgr, int(2.4 * s), cv2.LINE_AA, 4)
        cv2.polylines(canvas, [toc(c - [0, 0.45])], False, tuple(min(255, v + 45) for v in bgr), int(0.5 * s), cv2.LINE_AA, 4)
        seg = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
        for end, sgn in ((0, 1), (-1, -1)):                          # crimp terminals over both ends
            i = 0 if end == 0 else len(c) - 1
            k = np.searchsorted(seg, 1.5) if end == 0 else np.searchsorted(seg, seg[-1] - 1.5)
            q = c[k]
            d = c[min(i + 5, len(c) - 1)] - c[i] if end == 0 else c[i] - c[i - 5]
            d = d / np.linalg.norm(d)
            nrm = np.array([-d[1], d[0]])
            back = -sgn * d
            box = np.array([q + nrm * 2.2, q + nrm * 2.2 + back * 13, q - nrm * 2.2 + back * 13, q - nrm * 2.2])
            cv2.fillConvexPoly(canvas, toc(box), (150, 152, 155), cv2.LINE_AA, 4)
        truths[name] = float(seg[-1] - 3.0)                           # visible insulation between terminals
    K, R, t = _camera(2900, (2400, 1800), (115, 97), 335, (4.0, -2.5, 1.0))
    img = np.stack([_warp_plane(canvas[..., k], s, origin, K, R, t, (2400, 1800), float([175, 204, 222][k]))
                    for k in range(3)], axis=2)
    img = np.stack([_finish(img[..., k], rng, 0.9, 2.0) for k in range(3)], axis=2)
    return img, {"lengths_mm": truths, "K": K, "card_corners_mm": corners}
