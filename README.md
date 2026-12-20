# Nutri-Score-Detektor

Analysiert Bilder von Verpackungsvorderseiten und beantwortet drei Fragen:

1. **Ist ein Nutri-Score vorhanden?**
2. **Welcher Score (A–E) ist es?**
3. **Wo auf der Vorderseite** (Bounding Box, Pixel + relative Koordinaten) **und in welcher Größe** (px, Anteil an Bildbreite/-höhe)?

## Funktionsweise

- **Farbsegmentierung**: Die fünf offiziellen Nutri-Score-Farben (`#038141`, `#85BB2F`, `#FECB02`, `#EE8100`, `#E63E11`) werden im HSV-Raum segmentiert (`nutri_score_detector/colors.py`). Kleine Bilder (< 400 px) werden zunächst hochskaliert.
- **Anker-basierte Kandidatensuche**: Um jede Farbkomponente werden die nächsten Nachbarn der anderen Farben gesucht, auch mit einer ausgelassenen Farbe (dann 4 Baender) und in 4 Orientierungen (0/90/180/270 Grad, für gedreht gestapelte Logos).
- **Verifikation über die offizielle Logo-Geometrie** (aus der Charta-SVG gemessen): 5 Farbbaender gleicher Höhe in einer Reihe; das **Score-Band ist eine Kapsel** – ca. 1,2-fache Breite und 1,25-fache Höhe der übrigen Baender und ragt oben/unten über die Bandreihe hinaus. Alle Nicht-Kapsel-Baender sind gleich hoch.
- **Score-Bestimmung**: Primärsignal ist die **Kapsel** (Breite/Höhe-Verhältnisse je Farbe). Rückfallebene: Größe der weißen Buchstaben-Aussparungen (`letter_margin` ≥ 2.0). Kandidaten ohne Kapsel- oder Buchstaben-Hinweis werden abgelehnt (Schutz vor zufällig bunten Grafiken).
- **Reinheit**: Stark überlappende Komponentenpaare (Segmentierungsartefakte beim Zusammenschmelzen benachbarter Baender) geben Abzug in der Rangfolge; Kandidaten werden parallel an der Original- und an der bereinigten Komponentenmenge bewertet.
- **FP-Gegenmaßnahmen für Packshots** (aus dem REWE-Test mit 20 Produktfotos): (1) Kapsel-Ratio ≤ 1,6 — deutlich größere "Kapseln" sind verschmolzene Design-Elemente; (2) **Reihenfolge-Check**: links vom Score-Band dürfen nur kleinere, rechts nur größere Buchstaben stehen (A ganz links ... E ganz rechts); (3) **Paar-Overlap-Gate**: zwei verschiedene Farben mit fast identischer Box (z. B. rote Schriftzüge) sind kein Logo — erlaubt bleibt starke Überlappung nur, wenn die Kapsel selbst beteiligt ist (Band verschmilzt mit ähnlich farbigem Hintergrund); (4) Nebenbänder mind. 0,55 × Mediangröße. Bekannter Rest-FP: bunte Produktfotos (z. B. Müsli mit Früchten) können noch als Score ohne A-Band durchrutschen.
- **Ausgabe**: Bounding Box in Pixel, relative Position/Größe, Konfidenz, Farb-Anteile (`bbox`, `bbox_relative`, `size` in der JSON-Ausgabe).

## Nutzung

```bash
pip install -r requirements.txt

# Einzelbild
python -m nutri_score_detector verpackung.jpg
python -m nutri_score_detector verpackung.jpg --json          # maschinenlesbare Ausgabe
python -m nutri_score_detector verpackung.jpg --debug out.png # annotiertes Bild

# Ganzer Ordner (Batch) mit Ergebnistabelle:
python -m nutri_score_detector fotos/ --csv ergebnis.csv --annotiert annotated/

# Siegel/Zertifikate zusaetzlich erkennen (Referenzordner, Standard: logos/):
python -m nutri_score_detector verpackung.jpg --logos --json
python -m nutri_score_detector fotos/ --logos meine_referenzen/ --csv out.csv
```

## Siegel/Zertifikate erkennen (`--logos`)

Neben dem Nutri-Score kann die App feste Siegel per klassischem
Template-Matching (ohne ML) finden und einordnen. Referenzbilder liegen im
Ordner `logos/` (Dateiname = Logo-Name). Mitgeliefert werden offizielle
Referenzen (Quelle: Open Food Facts):

| Referenz | Kategorie |
|---|---|
| `eu-organic` (EU-Bio-Blatt), `demeter`, `naturland`, `bioland` | Bio |
| `fairtrade` | Fairer Handel |
| `fsc`, `rainforest-alliance` | Forst/Nachhaltigkeit |
| `v-label-vegan` (eckig), `v-label-vegan-rund` (rund), `vegan-society` | Vegan/Vegetarisch |

Alle Referenzen sind als Tafel in `logos/uebersicht.png` zusammengestellt.

- Einordnung je Fund: **Name, Kategorie, Konfidenz (0..1), Bounding Box**
  (absolut + im JSON-Output), gedrehte Logos werden mitgeprueft (90-Grad-Schritte).
- Eigene Siegel ergaenzen: einfach ein ausschneide-sauberers Referenz-PNG
  (Logo fillig freigestellt oder auf weissem Grund, 100-300 px hoch) in
  `logos/` legen. Kategorien lassen sich per `logos/logos_meta.json`
  ueberschreiben: `{"mein-siegel": {"kategorie": "Sonstiges"}}`.
- Die CSV erhaelt zusaetzlich die Spalten `logos` (z. B. `demeter:0.95`) und
  `logo_anzahl`; annotierte Bilder zeigen Logo-Funde in Blau, den Nutri-Score
  weiter in Rot.
- Zweistufig: Grob-Match auf verkleinerter Kopie (schnell), danach
  Feinverfeinerung (Drehung +/-14 Grad, Skala +/-8 %, Position) in
  Vollauflösung. Gemessen (10 Referenzen in 32 Groessen-/Platzierungs-
  varianten auf echten Packshot-Fotos): **32/32 erkannt**, mittleres IoU
  0,97, 0 Fehlalarme auf den 8 siegelfreien Echtfotos, ~1-2 s pro Bild.
- Grenzen: kein Training -> starke Perspektive/das Logo verzoerrernde
  Kruemung reduzieren die Konfidenz; fuer solche Faelle bleibt der
  YOLO-Pfad (unten) die robuste Loesung.

## Test/ Evaluation

Die CSV-Spalten im Batch-Modus: `datei, nutri_score_present, score, confidence,
bbox_x..h, rel_x..rel_h, area_fraction_of_image, aspect_ratio,
logos, logo_anzahl`.

```bash
# synthetische Verpackungen erzeugen (offizielle Logo-Geometrie):
python -m nutri_score_detector.make_test_images 60
python -m nutri_score_detector.evaluate                    # synthetische Auswertung
python -m nutri_score_detector.evaluate testdata/benchmark.json   # Echtfoto-Auswertung
```

Echtfoto-Benchmark (`testdata/benchmark.json`, 9 Packshots): Presence-Genauigkeit
**100 %** (9/9, inkl. 2 korrekt abgelehnten Negativtests ohne Nutri-Score),
Score-Genauigkeit bei manuell eindeutig lesbaren Logos **100 %** (5/5); bei 2
weiteren (03, 07) war selbst die Sichtpruefung uneindeutig, beide liegen im
tolerierten Bereich. Details in der Datei.

Aktuelle Ergebnisse auf 150 synthetischen Fronten inkl. Störfarben (seed 42, v6):

| Metrik | Wert |
|---|---|
| Presence-Genauigkeit | 100 % |
| Logo gefunden (bei vorhandenem Score) | 100 % |
| Score-Genauigkeit (wenn Logo gefunden) | 99,2 % |
| Mittlerer IoU der Bounding Box | 0,97 |

Über weitere Seeds (7, 123): Score-Genauigkeit 94–99 %, Presence ≥ 97,5 % —
bekannte Restfehler sind vor allem geschrumpfte/abgeschnittene Kapseln bei sehr
kleinen Logos.

### Echte Fotos (7 Packshots im `testdata/echtfoto_*`)

| Foto | Ergebnis | Score | Position | Bemerkung |
|---|---|---|---|---|
| echtfoto_01 | erkannt | D | vertikales Logo, links oben (Kapsel D) | per Zoom verifiziert: großes D |
| echtfoto_02 | erkannt | E | unten links | per Zoom verifiziert: großes E |
| echtfoto_03 | erkannt | A | unten links | helles B-Band nicht segmentierbar; Score unsicher, Position korrekt |
| echtfoto_04 | **korrekt nicht erkannt** | – | – | ÄTTA-Firmenlogo (bunte Buchstaben) -> Negativtest bestanden |
| echtfoto_05 | erkannt | A | links Mitte (sehr klein) | per Zoom verifiziert |
| echtfoto_06 | erkannt | C | unten links | Kapsel C |
| echtfoto_07 | erkannt | D | oben rechts Kapsel D | VLM-Ground-Truth unsicher (B oder D) |
| echtfoto_08 | **korrekt nicht erkannt** | – | – | Bunatate-Hummus (Produktfoto, Web); kein Nutri-Score; VEGAN-Siegel per individueller Referenz auffindbar (0,88) |
| echtfoto_09 | erkannt | C | unten rechts | REWE Bio Kartoffelpuffer (Produktfoto, Web); per Zoom verifiziert. Siegel: Naturland (0,88, 65x75 px bei 637,613) + rundes V-Label Vegan (0,96, 126x122 px bei 592,714); Vergleichsbild testdata/echtfoto_09_siegel_vergleich.png |

### REWE-Packshots (20 Produktfotos, `testdata/rewe_*`)

20 Produktbilder von img.rewe-static.de (via Websuche gefundene Artikelnummer-Pfade), je 1200x1200: Nutella (2), REWE Bio Joghurt (3), Bio/Fairtrade-Kaffee (3), Bio-Müsli (4), Ritter Sport (3), Cola/Limonade (2), Käse (3).

- **Nutri-Score**: 5 Funde — Joghurt mild B, Joghurt Vanille C, Joghurt Stracciatella C, Bio 5-Korn-Müsli A, Kölln Früchte-Müsli C (letzterer bekannter Rest-FP, siehe oben; pixelbasiert geprüft: kein grünes A-Band im Bild). Alle Funde mit Konfidenz 1.0. Die übrigen 15 korrekt ohne Fund (u. a. Nutella, Ritter Sport, Colas — auf diesen Packshots kein Nutri-Score gedruckt).
- **Siegel**: Fairtrade korrekt auf REWE Bio Caffè Crema Pads (0,88, 87x103 px bei 753,1014; per Zoom verifiziert) und V-Label Vegan auf Bauck Demeter Müsli (0,66, 71x95 px bei 375,123; per Zoom verifiziert). 0 Fehlalarme.
- Benchmark `testdata/benchmark.json` enthält 5 der REWE-Bilder mit geprüfter Ground Truth (insgesamt 14 Einträge, 0 Zählfehler, Score-Richtigkeit bei sicheren Fällen 100 %).

## Wechsel auf echtes Lernen (empfohlen für reale Fotos)

Für echte Packshots (Beleuchtung, Schrägansicht, Crinkle) ist ein trainierter Objektdetektor robuster als Farbheuristik:

1. DATEN: Packshots sammeln (z. B. Open Food Facts – dort gibt es `nutriscore`-Tags und Frontenfotos), Logos per Bounding Box annotieren (CVAT/Label Studio).
2. TRAINING: YOLOv8/11 mit Klassen `nutriscore_a` … `nutriscore_e` trainieren (`ultralytics`).
3. ERSETZEN: `NutriScoreDetector.analyze()` durch den Modellaufruf ersetzen; die Ergebnis-Struktur (score, bbox, size) bleibt identisch – Auswertung und CLI funktionieren unverändert.
