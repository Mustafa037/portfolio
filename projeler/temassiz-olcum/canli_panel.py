"""Minimal live measurement panel: browser preview, MEASURE button, MP4 recording of the screen.

    python canli_panel.py --sentetik           # no camera needed: noisy, slightly moving synthetic shaft
    python canli_panel.py --kamera 0           # any camera OpenCV can open (USB / RTSP / file)
    python canli_panel.py --sentetik --ekran   # one measurement, save ornek_cikti/arayuz.jpg and exit

Open http://127.0.0.1:8780 - the page shows exactly what the recorder writes, so a demo video
for a customer is one click away. Space = measure.
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from demo import BLUE, INK, NOK, OK, font
from olcum import profil

W, H, FPS = 1600, 900, 10
STATE = {"durum": "hazır", "adim": "ÖLÇ'e basın", "ilerleme": 0.0, "sonuc": None, "kayit": None}
LOCK = threading.Lock()
NOMINAL = {"L1 tip -> flat end": (10.0, 0.2), "L2 flat end -> groove": (2.5, 0.1), "L3 groove width": (1.2, 0.1),
           "L4 tip -> collar": (20.0, 0.2), "L5 collar length": (4.0, 0.1), "L6 groove -> body": (11.5, 0.2)}


class Source:
    def __init__(self, camera=None):
        if camera is None:
            import sentetik
            self.base, _ = sentetik.render_turned()
            self.cap = None
        else:
            self.cap = cv2.VideoCapture(int(camera) if str(camera).isdigit() else camera)
        self.t0 = time.time()

    def read(self):
        if self.cap is not None:
            ok, f = self.cap.read()
            return f if ok else None
        t = time.time() - self.t0                       # gentle drift + sensor noise
        M = np.float32([[1, 0, 2.0 * np.sin(t / 3)], [0, 1, 1.5 * np.cos(t / 4)]])
        f = cv2.warpAffine(self.base, M, (self.base.shape[1], self.base.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        return np.clip(f + np.random.normal(0, 2, f.shape), 0, 255).astype(np.uint8)


def measure(frame):
    with LOCK:
        STATE.update(durum="ölçülüyor", adim="Kenarlar ve basamaklar bulunuyor", ilerleme=0.4)
    try:
        dims, faces, geo = profil.measure_turned_part(frame, 70.0)
        rows = []
        for k, v in dims.items():
            nom, tol = NOMINAL.get(k, (None, None))
            res = "BILGI" if nom is None else "OK" if abs(v - nom) <= tol else "NOK"
            rows.append((k.split()[0], f"{nom:g} ±{tol:g}" if nom else "bilgi", v, res))
        thumb = result_thumbnail(frame, faces, geo)
        with LOCK:
            STATE.update(durum="tamam", adim="Tamamlandı", ilerleme=1.0,
                         sonuc={"rows": rows, "thumb": thumb, "zaman": time.strftime("%H:%M:%S")})
    except Exception as e:                              # a clear message instead of a wrong number
        with LOCK:
            STATE.update(durum="hata", adim=f"Ölçülemedi: {e}", ilerleme=0.0)


def result_thumbnail(frame, faces, geo):
    px, s0, yc = geo["px_per_mm"], geo["tip_x"], geo["axis_y"]
    src = frame[:, ::-1] if geo["flip"] else frame
    rot = cv2.warpAffine(src, geo["rotation"], (src.shape[1], src.shape[0]))
    x0, y0 = int(s0 - 2 * px), int(yc - 9 * px)
    crop = rot[y0:int(yc + 9 * px), x0:int(s0 + 30 * px)].copy()
    for s in [0.0] + list(faces.values()):
        x = int(round(s0 + s * px - x0))
        cv2.line(crop, (x, 0), (x, crop.shape[0]), (210, 110, 40), 2, cv2.LINE_AA)
    return crop


def compose(frame):
    """The dashboard frame: live camera on the left, status, annotated result and table on the right."""
    with LOCK:
        s = dict(STATE)
    c = Image.new("RGB", (W, H), (247, 248, 250))
    D = ImageDraw.Draw(c)
    D.text((30, 22), "Temassız ölçüm · döner parça", font=font(30, True), fill=INK)
    D.text((W - 30, 28), time.strftime("%d.%m.%Y  %H:%M:%S"), font=font(20), fill=(90, 98, 110), anchor="ra")
    D.line([(30, 70), (W - 30, 70)], fill=(29, 90, 130), width=3)
    if frame is not None:
        fw = 930
        f = cv2.resize(frame, (fw, int(frame.shape[0] * fw / frame.shape[1])), interpolation=cv2.INTER_AREA)
        c.paste(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), (30, 90))
    tag, col = {"ölçülüyor": ("ÖLÇÜLÜYOR", (214, 120, 20)), "tamam": ("TAMAMLANDI", OK), "hata": ("HATA", NOK)}.get(s["durum"], ("CANLI", (29, 90, 130)))
    D.rounded_rectangle([46, 106, 60 + D.textlength(tag, font=font(20, True)) + 14, 140], 7, fill=col)
    D.text((60, 112), tag, font=font(20, True), fill=(255, 255, 255))
    if s["kayit"]:
        D.ellipse([W - 360, 96, W - 340, 116], fill=NOK)
        D.text((W - 330, 96), f"KAYIT {time.time() - s['kayit']['t0']:.0f} sn", font=font(18, True), fill=NOK)
    x0 = 990
    D.text((x0, 90), "Durum", font=font(22, True), fill=(29, 90, 130))
    D.text((x0, 122), s["adim"][:58], font=font(19), fill=INK)
    D.rounded_rectangle([x0, 156, W - 30, 166], 5, fill=(223, 227, 232))
    D.rounded_rectangle([x0, 156, x0 + int((W - 30 - x0) * s["ilerleme"]), 166], 5, fill=col)
    r = s["sonuc"]
    if r:
        th = r["thumb"]
        tw = W - 30 - x0
        t = cv2.resize(th, (tw, int(th.shape[0] * tw / th.shape[1])))
        c.paste(Image.fromarray(cv2.cvtColor(t, cv2.COLOR_BGR2RGB)), (x0, 186))
        y = 200 + t.shape[0]
        ok = sum(row[3] == "OK" for row in r["rows"] if row[1] != "bilgi")
        n = sum(row[1] != "bilgi" for row in r["rows"])
        D.text((x0, y), f"{ok} / {n}", font=font(38, True), fill=INK)
        D.text((x0 + 110, y + 14), "ölçü tolerans içinde", font=font(20), fill=(90, 98, 110))
        y += 64
        for i, h in enumerate(("Ölçü", "Teknik resim", "Ölçülen", "Sonuç")):
            D.text((x0 + (0, 120, 290, 430)[i], y), h, font=font(17, True), fill=(90, 98, 110))
        y += 28
        for name, nom, v, res in r["rows"]:
            D.text((x0, y), name, font=font(18), fill=INK)
            D.text((x0 + 120, y), nom, font=font(18), fill=(90, 98, 110))
            D.text((x0 + 290, y), f"{v:.3f}", font=font(18, True), fill=INK)
            D.text((x0 + 430, y), {"OK": "tolerans içinde", "NOK": "fark var", "BILGI": "bilgi"}[res], font=font(18, True),
                   fill={"OK": OK, "NOK": NOK, "BILGI": (120, 128, 138)}[res])
            y += 27
    return cv2.cvtColor(np.asarray(c), cv2.COLOR_RGB2BGR)


class Recorder:
    def __init__(self, get_frame):
        self.get_frame, self.on, self.vw = get_frame, False, None

    def toggle(self):
        if not self.on:
            Path("kayitlar").mkdir(exist_ok=True)
            path = f"kayitlar/kayit_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
            self.vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
            self.on = True
            with LOCK:
                STATE["kayit"] = {"t0": time.time(), "dosya": path}
            threading.Thread(target=self._loop, daemon=True).start()
        else:
            self.on = False
            time.sleep(0.3)
            self.vw.release()
            with LOCK:
                STATE["kayit"] = None

    def _loop(self):
        nxt = time.time()
        while self.on:
            self.vw.write(self.get_frame())
            nxt += 1 / FPS
            time.sleep(max(0, nxt - time.time()))


PAGE = """<!doctype html><html lang="tr"><meta charset="utf-8"><title>Canlı ölçüm</title>
<style>body{margin:0;background:#e9ecef;font:16px Segoe UI,sans-serif}img{display:block;width:100%;max-width:1600px;margin:auto}
.bar{text-align:center;padding:10px}button{font:600 18px Segoe UI;padding:10px 26px;margin:0 6px;border-radius:8px;border:0;color:#fff;background:#1d5a82;cursor:pointer}
#rec{background:#c0392b}</style><div class="bar"><button id="olc">ÖLÇ</button><button id="rec">● KAYIT</button></div><img src="/akis.mjpg" alt="Canlı ölçüm ekranı">
<script>const p=u=>fetch(u,{method:"POST"});document.getElementById("olc").onclick=()=>p("/api/olc");
document.getElementById("rec").onclick=()=>p("/api/kayit");addEventListener("keydown",e=>{if(e.code==="Space"){e.preventDefault();p("/api/olc")}});</script>"""


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sentetik", action="store_true")
    g.add_argument("--kamera")
    ap.add_argument("--ekran", action="store_true", help="measure once, save ornek_cikti/arayuz.jpg, exit")
    ap.add_argument("--port", type=int, default=8780)
    a = ap.parse_args()
    src = Source(None if a.sentetik else a.kamera)
    last = {"f": src.read()}
    if a.ekran:
        measure(last["f"])
        Path("ornek_cikti").mkdir(exist_ok=True)
        cv2.imwrite("ornek_cikti/arayuz.jpg", compose(last["f"]), [cv2.IMWRITE_JPEG_QUALITY, 88])
        return
    threading.Thread(target=lambda: [last.update(f=src.read()) or time.sleep(1 / FPS) for _ in iter(int, 1)], daemon=True).start()
    rec = Recorder(lambda: compose(last["f"]))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path.startswith("/akis.mjpg"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
                self.end_headers()
                try:
                    while True:
                        j = cv2.imencode(".jpg", compose(last["f"]), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n")
                        time.sleep(1 / FPS)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
            body = PAGE.encode() if self.path == "/" else json.dumps({k: v for k, v in STATE.items() if k != "sonuc"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8" if self.path == "/" else "application/json")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path == "/api/olc" and STATE["durum"] != "ölçülüyor":
                threading.Thread(target=measure, args=(last["f"].copy(),), daemon=True).start()
            elif self.path == "/api/kayit":
                rec.toggle()
            self.send_response(204)
            self.end_headers()

    print(f"http://127.0.0.1:{a.port}")
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
