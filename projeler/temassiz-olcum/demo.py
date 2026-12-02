"""Runs the four measurements on synthetic scenes with known ground truth.

    python demo.py            -> prints measured vs true values, writes ornek_cikti/*.jpg and sonuclar.md
                                 exit code 1 if any error exceeds its limit (doubles as a test)
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import sentetik as S
from olcum import daire, kablo, olcek, profil

OUT = Path(__file__).with_name("ornek_cikti")
OK, NOK, BLUE, INK = (40, 160, 80), (210, 60, 50), (40, 110, 210), (25, 28, 32)


def font(size, bold=False):
    for name in ("arialbd.ttf" if bold else "arial.ttf", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def label(D, xy, text, colour, size=30, anchor="mm"):
    f = font(size, True)
    x0, y0, x1, y1 = D.textbbox(xy, text, font=f, anchor=anchor)
    D.rounded_rectangle([x0 - 10, y0 - 6, x1 + 10, y1 + 6], 8, fill=(255, 255, 255), outline=colour, width=3)
    D.text(xy, text, font=f, fill=colour, anchor=anchor)


def pil(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def save(im, name, width):
    im = im.resize((width, int(im.height * width / im.width)), Image.LANCZOS)
    im.convert("RGB").save(OUT / name, quality=88)


# ----------------------------------------------------------------------------- 1. panel
def demo_panel():
    img, truth = S.render_panel()
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    corners, side_rms = daire.refine_quad(g, daire.find_dark_panel(g))
    px = 5.0
    top, _ = daire.rectify(g, corners, S.PANEL_MM, px)
    rows = []
    for zone, (nc, nd, ac, ad) in S.PANEL_ZONES.items():
        for k, (d0, da) in enumerate(zip(nd, ad)):
            c, r, rms, n = daire.measure_ring(top, np.array(nc) * px, d0 / 2 * px)
            rows.append({"zone": f"{zone}{k + 1}", "nominal": d0, "true": da, "measured": 2 * r / px,
                         "centre_err": float(np.hypot(*(c / px - np.array(ac)))), "c": c, "r": r})
    # picture: camera view with the refined outline | rectified top view with fitted rings
    left = pil(img)
    D = ImageDraw.Draw(left)
    D.line([tuple(p) for p in corners] + [tuple(corners[0])], fill=OK, width=7)
    for p in corners:
        D.ellipse([p[0] - 16, p[1] - 16, p[0] + 16, p[1] + 16], outline=(255, 200, 0), width=6)
    right = pil(cv2.cvtColor(np.clip(top * 1.6, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR))
    D = ImageDraw.Draw(right)
    for r in rows:
        dev = r["measured"] - r["nominal"]
        col = OK if abs(dev) <= 0.5 else NOK
        (cx, cy), rr = r["c"], r["r"]
        D.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=col, width=7)
        D.line([(cx - 25, cy), (cx + 25, cy)], fill=(255, 255, 255), width=4)
        D.line([(cx, cy - 25), (cx, cy + 25)], fill=(255, 255, 255), width=4)
        label(D, (cx, cy - rr + 45), f"{r['zone']}  Ø {dev:+.2f}", col, 34)
    W = 1800
    a = left.resize((W // 2, int(left.height * (W // 2) / left.width)))
    b = right.resize((W // 2, int(right.height * (W // 2) / right.width)))
    canvas = Image.new("RGB", (W + 30, max(a.height, b.height) + 70), (250, 250, 248))
    canvas.paste(a, (0, 70)), canvas.paste(b, (W // 2 + 30, 70))
    D = ImageDraw.Draw(canvas)
    D.text((10, 18), "Kamera görüntüsü: perspektif, alt-piksel kenarlar ve köşeler", font=font(28, True), fill=INK)
    D.text((W // 2 + 40, 18), "Parçanın kendisiyle kalibre edilmiş üstten görünüş", font=font(28, True), fill=INK)
    save(canvas, "panel.jpg", 1600)
    return rows


# ----------------------------------------------------------------------------- 2. turned part
def demo_profil():
    img, truth = S.render_turned()
    dims, faces, geo = profil.measure_turned_part(img, truth["panel_short_mm"])
    px, s0, yc = geo["px_per_mm"], geo["tip_x"], geo["axis_y"]
    src = img[:, ::-1] if geo["flip"] else img
    rot = cv2.warpAffine(src, geo["rotation"], (src.shape[1], src.shape[0]), flags=cv2.INTER_LINEAR)
    k = 2.0                                                   # drawing scale
    x0, y0 = int(s0 - 3 * px), int(yc - 14 * px)
    crop = rot[y0:int(yc + 14 * px), x0:int(s0 + 33 * px)]
    im = pil(cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC))
    D = ImageDraw.Draw(im)
    X = lambda s: (s0 + s * px - x0) * k
    Y = lambda d: (yc + d * px - y0) * k
    for s in [0.0] + list(faces.values()):
        D.line([(X(s), Y(-7.0)), (X(s), Y(7.0))], fill=BLUE, width=3)

    def dim(a, b, d, key):
        v = dims[key]
        col = OK if abs(v - truth["dims"][key]) < 0.05 else NOK
        D.line([(X(a), Y(d)), (X(b), Y(d))], fill=col, width=5)
        for s in (a, b):
            D.ellipse([X(s) - 7, Y(d) - 7, X(s) + 7, Y(d) + 7], fill=col)
        label(D, ((X(a) + X(b)) / 2, Y(d) + (-26 if d < 0 else 26)), f"{key.split()[0]}  {v:.2f}", col, 22)
    f = faces
    dim(0, f["flat_end"], -5.5, "L1 tip -> flat end")
    dim(f["flat_end"], f["groove_start"], -8.5, "L2 flat end -> groove")
    dim(f["collar"], f["body"], -8.5, "L5 collar length")
    dim(f["groove_start"], f["groove_end"], 5.0, "L3 groove width")
    dim(0, f["collar"], 8.5, "L4 tip -> collar")
    dim(f["groove_start"], f["body"], 11.8, "L6 groove -> body")
    save(im, "profil.jpg", 1300)
    return dims, truth["dims"]


# ----------------------------------------------------------------------------- 3. wire colours
def demo_renk():
    img, truth = S.render_wires()
    lab, names = kablo.classify(img)
    x_ref = img.shape[1] // 2
    found = kablo.bands(lab, names, x_ref, 40, img.shape[0] - 40)
    paths = [kablo.trace(lab, names, (a + b) / 2, n, x_ref, 140, img.shape[1] - 160) for a, b, n in found]
    grey = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    faded = (grey * 0.45 + 255 * 0.55).astype(np.uint8)
    mask = np.zeros(img.shape[:2], np.uint8)
    for (a, b, n), p in zip(found, paths):
        cv2.polylines(mask, [np.int32(p)], False, 255, int((b - a) * 0.8))
    m3 = (cv2.GaussianBlur(mask, (9, 9), 0) / 255.0)[..., None]
    im = pil((img * m3 + faded * (1 - m3)).astype(np.uint8))
    D = ImageDraw.Draw(im)
    for i, ((a, b, n), p) in enumerate(zip(found, paths), 1):
        x, y = p[0]
        D.ellipse([x - 80 - 26, y - 26, x - 80 + 26, y + 26], fill=(255, 255, 255), outline=INK, width=3)
        D.text((x - 80, y), str(i), font=font(30, True), fill=INK, anchor="mm")
        D.line([(x - 54, y), (x - 6, y)], fill=INK, width=3)
    PW = 560
    out = Image.new("RGB", (im.width + PW, im.height), (250, 250, 248))
    out.paste(im, (0, 0))
    D = ImageDraw.Draw(out)
    D.text((im.width + 40, 40), "Bulunan renkler", font=font(40, True), fill=INK)
    row = (im.height - 160) / len(found)
    for i, (a, b, n) in enumerate(found, 1):
        y = 150 + (i - 0.5) * row
        x = im.width + 40
        D.ellipse([x, y - 24, x + 48, y + 24], outline=INK, width=3)
        D.text((x + 24, y), str(i), font=font(28), fill=INK, anchor="mm")
        base, *stripe = n.split("/")
        D.rounded_rectangle([x + 70, y - 22, x + 170, y + 22], 8, fill=S.RGB[base], outline=(90, 90, 90), width=2)
        if stripe:
            D.rectangle([x + 72, y - 4, x + 168, y + 8], fill=S.RGB[stripe[0]])
        D.text((x + 195, y), n, font=font(34), fill=INK, anchor="lm")
        ok = i <= len(truth["names"]) and n == truth["names"][i - 1]
        cx = im.width + PW - 70
        if ok:
            D.line([(cx - 16, y), (cx - 4, y + 13), (cx + 18, y - 15)], fill=OK, width=7, joint="curve")
        else:
            D.line([(cx - 14, y - 14), (cx + 14, y + 14)], fill=NOK, width=7)
            D.line([(cx - 14, y + 14), (cx + 14, y - 14)], fill=NOK, width=7)
    save(out, "kablo_renk.jpg", 1500)
    return [n for _, _, n in found], truth["names"]


# ----------------------------------------------------------------------------- 4. wire length
def demo_boy():
    img, truth = S.render_length()
    K = truth["K"]
    corners = olcek.refine_rect(img, olcek.find_reference_rect(img))
    rvec, tvec, reproj = olcek.plane_pose(corners, K)
    lab, names = kablo.classify(img)
    res = {}
    for n in truth["lengths_mm"]:
        line = kablo.centre_line(kablo.wire_mask(img, lab, names, n))
        res[n] = (kablo.polyline_length(olcek.image_to_plane(line, K, rvec, tvec)), line)
    shown = olcek.mask_inside(img, corners)                 # the card's face is never stored
    im = pil(shown)
    D = ImageDraw.Draw(im)
    D.line([tuple(p) for p in corners] + [tuple(corners[0])], fill=OK, width=6)
    label(D, tuple(corners.mean(0)), "ölçek: kart 85,60 × 53,98 mm", OK, 34)
    for n, (L, line) in res.items():
        D.line([tuple(p) for p in line[::3]], fill=(255, 255, 255), width=14)
        D.line([tuple(p) for p in line[::3]], fill=BLUE if n == "mavi" else NOK, width=7)
        for p in (line[0], line[-1]):
            D.ellipse([p[0] - 14, p[1] - 14, p[0] + 14, p[1] + 14], fill=(255, 255, 255), outline=INK, width=4)
        mid = line[len(line) // 2]
        label(D, (mid[0], mid[1] + (70 if n == "kırmızı" else -70)), f"{L:.1f} mm  (gerçek {truth['lengths_mm'][n]:.1f})", INK, 34)
    save(im, "kablo_boy.jpg", 1300)
    return {n: v[0] for n, v in res.items()}, truth["lengths_mm"], reproj, olcek.tilt_deg(rvec)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    md, bad = ["# Sentetik doğrulama sonuçları", ""], []

    rows = demo_panel()
    md += ["## 1. Düz panel: parçanın kendisiyle kalibrasyon, halka çapları", "",
           "| Halka | Nominal | Gerçek | Ölçülen | Hata | Merkez hatası |", "|---|---|---|---|---|---|"]
    for r in rows:
        e = r["measured"] - r["true"]
        md.append(f"| {r['zone']} | Ø{r['nominal']:.0f} | {r['true']:.2f} | {r['measured']:.3f} | {e:+.3f} | {r['centre_err']:.3f} |")
        bad += [f"panel {r['zone']}"] if abs(e) > 0.05 or r["centre_err"] > 0.05 else []
    md += [""]

    dims, true = demo_profil()
    md += ["## 2. Döner parça: siluetten eksenel ölçüler (parlamalı yüzey)", "",
           "| Ölçü | Gerçek (mm) | Ölçülen (mm) | Hata |", "|---|---|---|---|"]
    for k, v in dims.items():
        md.append(f"| {k} | {true[k]:.2f} | {v:.3f} | {v - true[k]:+.3f} |")
        bad += [f"profil {k}"] if abs(v - true[k]) > 0.05 else []
    md += [""]

    got, want = demo_renk()
    hit = sum(a == b for a, b in zip(got, want))
    md += ["## 3. Kablo demeti: renk tanıma", "", f"{hit} / {len(want)} kablo doğru renkte (şeritli 'sarı/yeşil' ve 'beyaz/mavi' dahil).", ""]
    bad += [] if hit == len(want) and len(got) == len(want) else ["renk"]

    L, T, reproj, tilt = demo_boy()
    md += ["## 4. Kablo boyu: ölçek ve eğim referans karttan", "", "| Kablo | Gerçek (mm) | Ölçülen (mm) | Hata |", "|---|---|---|---|"]
    for n in T:
        md.append(f"| {n} | {T[n]:.2f} | {L[n]:.2f} | {L[n] - T[n]:+.2f} |")
        bad += [f"boy {n}"] if abs(L[n] - T[n]) > 0.6 else []
    md += ["", f"Kamera eğimi {tilt:.1f}°, kart köşelerinde geri izdüşüm hatası {reproj:.2f} px.", ""]

    (OUT / "sonuclar.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    if bad:
        print("SINIR AŞILDI:", ", ".join(bad))
        sys.exit(1)
