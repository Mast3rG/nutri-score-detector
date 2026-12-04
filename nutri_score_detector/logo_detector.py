"""Erkennung und Einordnung fester Siegel/Zertifikate (klassisch, ohne ML).

Ansatz: Multi-Skalen-Template-Matching (normalisierte Kreuzkorrelation) auf
Graustufen. Jede Referenzdatei im Referenzordner (PNG/JPG, Dateiname ohne
Endung = Logo-Name) wird in mehreren Groessen und bis zu vier 90-Grad-
Drehungen ueber das Foto geschoben; der hoechste Treffer wird als Kandidat
gemeldet. Danach Nicht-Maximum-Suppression, damit ein Fund nur einmal zaehlt.

Einordnung:
  - Name       = Dateiname der Referenz (z. B. "eu-organic")
  - Kategorie  = Zuordnung aus KATEGORIEN bzw. optional einer
                 logos_meta.json im Referenzordner
  - Konfidenz  = Korrelationswert 0..1 (Template-Matching-Score)
  - Position   = Bounding Box in Pixeln und relativ zum Bild

Grenzen (klassisches Verfahren, bewusst ohne Training):
  - Logos muessen weitgehend gerade und unverzerrt sein (kleine Drehungen
    bis ~10 Grad und leichter Skalenunterschied werden durch die Skalen-
    stufen abgedeckt, starke Perspektive nicht).
  - Beleuchtungs-/Kontrastunterschiede kosten Korrelationswert.
"""

from __future__ import annotations

import json
import os

import cv2
import numpy as np

# Standard-Kategorien; kann per logos_meta.json im Referenzordner
# ueberschrieben/erweitert werden ({"<name>": {"kategorie": "...", ...}}).
KATEGORIEN = {
    "eu-organic": "Bio",
    "demeter": "Bio",
    "bio-suisse": "Bio",
    "bioland": "Bio",
    "naturland": "Bio",
    "naturland-fair": "Bio",
    "fairtrade": "Fairer Handel",
    "fsc": "Forst/Papier",
    "rainforest-alliance": "Nachhaltigkeit",
    "utz-certified": "Nachhaltigkeit",
    "v-label-vegan": "Vegan/Vegetarisch",
    "vegan-society": "Vegan/Vegetarisch",
    "the-vegan-society": "Vegan/Vegetarisch",
}

BILD_ENDUNGEN = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class LogoDetector:
    """Erkennt Referenzlogos in Fotos per Multi-Skalen-Template-Matching."""

    def __init__(self, ref_dir: str,
                 min_confidence: float = 0.65,
                 scales: tuple | None = None,
                 rotations: tuple = (0, 90, 180, 270),
                 max_dim: int = 1600,
                 nms_overlap: float = 0.30):
        # feine Skalenleiter: Faktor 1.12 pro Stufe, Bereich 0.25x - 3.0x
        if scales is None:
            scales = tuple(round(0.25 * 1.12 ** k, 3) for k in range(19))
        self.ref_dir = ref_dir
        self.min_confidence = min_confidence
        self.scales = scales
        self.rotations = rotations
        self.max_dim = max_dim
        self.nms_overlap = nms_overlap
        self.meta = self._load_meta(ref_dir)
        self.refs = self._load_refs(ref_dir)

    # ---------- Laden ----------

    @staticmethod
    def _load_meta(ref_dir: str) -> dict:
        path = os.path.join(ref_dir, "logos_meta.json")
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        return {}

    @staticmethod
    def _load_refs(ref_dir: str) -> list:
        refs = []
        if not os.path.isdir(ref_dir):
            return refs
        for fn in sorted(os.listdir(ref_dir)):
            if os.path.splitext(fn)[1].lower() not in BILD_ENDUNGEN:
                continue
            img = cv2.imdecode(
                np.fromfile(os.path.join(ref_dir, fn), dtype=np.uint8),
                cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            if img.ndim == 3 and img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            name = os.path.splitext(fn)[0]
            refs.append({"name": name, "gray": gray, "bgr": img})
        return refs

    def _kategorie(self, name: str) -> str:
        entry = self.meta.get(name)
        if isinstance(entry, dict) and entry.get("kategorie"):
            return str(entry["kategorie"])
        if isinstance(entry, str):
            return entry
        base = name.split("__")[0]          # variante__name -> Gruppe
        for key in (name, base):
            if key in KATEGORIEN:
                return KATEGORIEN[key]
        return "Sonstiges"

    # ---------- Erkennung ----------

    def detect(self, image_bgr: np.ndarray) -> list:
        """Liefert eine Liste von Funds: name, kategorie, confidence, bbox.

        Zweistufig: Grober Multi-Skalen-Lauf auf verkleinertem Bild (schnell),
        dann Feinverfeinerung (Drehung/Skalierung/Position) in Vollauflösung.
        """
        if not self.refs:
            return []
        scene = image_bgr
        back = 1.0
        h, w = scene.shape[:2]
        if max(h, w) > self.max_dim:        # Grosse Fotos erst verkleinern
            back = max(h, w) / self.max_dim
            scene = cv2.resize(scene, (round(w / back), round(h / back)),
                               interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
        sh, sw = gray.shape

        # ---- Grob-Match auf verkleinerter Kopie (Geschwindigkeit) ----
        grob_k = max(1.0, max(sh, sw) / 900.0)
        if grob_k > 1.0:
            klein = cv2.resize(gray, (round(sw / grob_k), round(sh / grob_k)),
                               interpolation=cv2.INTER_AREA)
        else:
            klein = gray
        kh, kw = klein.shape

        hits = []
        for ref in self.refs:
            best = None
            for rot in self.rotations:
                tpl = self._rotated(ref["gray"], rot)
                th, tw = tpl.shape[:2]
                for s in self.scales:
                    nw, nh = round(tw * s / grob_k), round(th * s / grob_k)
                    if nw < 10 or nh < 10 or nw > kw or nh > kh:
                        continue
                    small = cv2.resize(tpl, (nw, nh),
                                       interpolation=cv2.INTER_AREA)
                    res = cv2.matchTemplate(klein, small,
                                            cv2.TM_CCOEFF_NORMED)
                    _, mx, _, loc = cv2.minMaxLoc(res)
                    if best is None or mx > best[0]:
                        best = (mx, loc[0], loc[1], nw, nh, rot)
            if best is None or best[0] < self.min_confidence * 0.7:
                continue
            conf, x, y, nw, nh, rot = best
            # ---- Feinverfeinerung in Vollauflösung ----
            x, y, nw, nh = round(x * grob_k), round(y * grob_k), \
                round(nw * grob_k), round(nh * grob_k)
            x = min(max(0, x), sw - 2)
            y = min(max(0, y), sh - 2)
            tpl = self._rotated(ref["gray"], rot)
            tpl_c = self._rotated(ref["bgr"], rot)
            conf, x, y, nw, nh, rot, tpl_c = self._verfeinern(
                gray, tpl, tpl_c, conf, x, y, nw, nh, rot, scene, grob_k)
            # Farb-Verifikation: Korrelation der Region mit der Farbreferenz;
            # hebt echte Funde (aehnliche Farben) und drueckt Zufallstreffer
            # in Graustufen-Kontrastmustern.
            small_c = cv2.resize(tpl_c, (nw, nh),
                                 interpolation=cv2.INTER_AREA)
            region = scene[y:y + nh, x:x + nw]
            color_sim = self._color_correlation(region, small_c)
            combined = 0.5 * conf + 0.5 * color_sim
            if combined < self.min_confidence:
                continue
            hits.append({
                "name": ref["name"],
                "kategorie": self._kategorie(ref["name"]),
                "confidence": round(float(combined), 3),
                "bbox": {
                    "x": int(round(x * back)), "y": int(round(y * back)),
                    "w": int(round(nw * back)), "h": int(round(nh * back)),
                },
                "rotation_deg": rot,
            })

        hits.sort(key=lambda d: d["confidence"], reverse=True)
        return self._nms(hits)

    def _verfeinern(self, gray, tpl, tpl_c, conf, x, y, nw, nh, rot, scene,
                    grob_k: float = 1.0):
        """Sucht um den Grob-Treffer kleine Dreh-/Skalierungsabweichungen und
        eine leicht verschobene Position; liefert verbesserte Werte plus den
        passenden Farbtemplate (für die Farb-Verifikation)."""
        th, tw = tpl.shape[:2]
        fenster = max(12, round(8 * grob_k))     # Suchradius um (x, y)
        x0 = max(0, x - fenster)
        y0 = max(0, y - fenster)
        x1 = min(gray.shape[1], x + nw + fenster)
        y1 = min(gray.shape[0], y + nh + fenster)
        region = gray[y0:y1, x0:x1]
        if region.shape[0] < nh + 4 or region.shape[1] < nw + 4:
            return conf, x, y, nw, nh, rot, tpl_c
        best = (conf, x, y, nw, nh, rot, tpl_c)
        for dgrad in (-14, -10, -6, -3, 0, 3, 6, 10, 14):
            for dscale in (0.92, 0.96, 1.0, 1.04, 1.08):
                w2 = max(12, round(nw * dscale))
                h2 = max(12, round(nh * dscale))
                M = cv2.getRotationMatrix2D((w2 / 2, h2 / 2), dgrad, 1.0)
                cos, sin = abs(M[0, 0]), abs(M[0, 1])
                rw, rh = int(h2 * sin + w2 * cos), int(h2 * cos + w2 * sin)
                if rw >= region.shape[1] or rh >= region.shape[0]:
                    continue
                M[0, 2] += rw / 2 - w2 / 2
                M[1, 2] += rh / 2 - h2 / 2
                t = cv2.warpAffine(
                    cv2.resize(tpl, (w2, h2), interpolation=cv2.INTER_AREA),
                    M, (rw, rh), borderValue=255)
                res = cv2.matchTemplate(region, t, cv2.TM_CCOEFF_NORMED)
                _, mx, _, loc = cv2.minMaxLoc(res)
                if mx > best[0]:
                    tc = cv2.warpAffine(
                        cv2.resize(tpl_c, (w2, h2),
                                   interpolation=cv2.INTER_AREA),
                        M, (rw, rh), borderValue=255)
                    best = (float(mx), x0 + loc[0], y0 + loc[1], rw, rh,
                            rot + dgrad, tc)
        return best

    # ---------- Hilfen ----------

    @staticmethod
    def _color_correlation(region: np.ndarray, tpl: np.ndarray) -> float:
        """Mittlere normalisierte Kreuzkorrelation ueber B/Kanal-Farben.
        Beide Bilder muessen gleich gross sein."""
        if region.shape[:2] != tpl.shape[:2]:
            return 0.0
        vals = []
        for c in range(min(region.shape[2] if region.ndim == 3 else 1,
                           tpl.shape[2] if tpl.ndim == 3 else 1)):
            a = region[:, :, c].astype(np.float32)
            b = tpl[:, :, c].astype(np.float32)
            a -= a.mean()
            b -= b.mean()
            denom = np.sqrt((a * a).sum() * (b * b).sum())
            if denom > 1e-6:
                vals.append(float((a * b).sum() / denom))
        return float(np.mean(vals)) if vals else 0.0

    @staticmethod
    def _rotated(tpl: np.ndarray, rot: int) -> np.ndarray:
        if rot == 0:
            return tpl
        if rot == 90:
            return cv2.rotate(tpl, cv2.ROTATE_90_CLOCKWISE)
        if rot == 180:
            return cv2.rotate(tpl, cv2.ROTATE_180)
        return cv2.rotate(tpl, cv2.ROTATE_90_COUNTERCLOCKWISE)

    def _nms(self, hits: list) -> list:
        """Behalte pro Referenz und ueber Referenzen den besten Treffer;
        stark ueberlappende (gleiche Stelle) niedrigere werden verworfen."""
        kept = []
        for hit in hits:
            box = hit["bbox"]
            area = box["w"] * box["h"]
            drop = False
            for k in kept:
                kb = k["bbox"]
                ix = max(0, min(box["x"] + box["w"], kb["x"] + kb["w"])
                         - max(box["x"], kb["x"]))
                iy = max(0, min(box["y"] + box["h"], kb["y"] + kb["h"])
                         - max(box["y"], kb["y"]))
                inter = ix * iy
                if inter / min(area, kb["w"] * kb["h"]) >= self.nms_overlap:
                    drop = True
                    break
            if not drop:
                kept.append(hit)
        return kept


def detect_logos_file(path: str, ref_dir: str, **kwargs) -> dict:
    """Komfortfunktion: Bild laden, Logos erkennen, Ergebnis + Dateiname."""
    from .detector import load_image
    det = LogoDetector(ref_dir, **kwargs)
    logos = det.detect(load_image(path))
    return {"logos": logos, "logo_anzahl": len(logos), "file": path}


def annotate_logos(image: np.ndarray, logos: list,
                   color=(200, 60, 0)) -> np.ndarray:
    """Zeichnet Logo-Funds (blaue Boxen + Name/Konfidenz) ins Bild ein;
   Nutri-Score-Boxen (rot) bleiben unberuehrt -> kombinierbar."""
    out = image.copy()
    for hit in logos:
        b = hit["bbox"]
        p1 = (b["x"], b["y"])
        p2 = (b["x"] + b["w"], b["y"] + b["h"])
        cv2.rectangle(out, p1, p2, color, 2)
        label = f"{hit['name']} {hit['confidence']:.2f}"
        ty = b["y"] - 5 if b["y"] - 5 > 14 else b["y"] + b["h"] + 16
        cv2.putText(out, label, (b["x"], ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out
