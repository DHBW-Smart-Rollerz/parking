# Benchmark der Parkplatzerkennung

Minimalversion des Benchmark-Konzepts (Kapitel 11 im Paper): Das Modell läuft zusammen mit der klassischen Pipeline (Rechteck-Fit, Tracking, Planung) über annotierte Testfahrten und bekommt einen Score von 0 bis 100, sofern es alle Mindestanforderungen (Gates) erfüllt.

- Logik: `parking/evaluation/benchmark.py` (ohne ROS, Tests in `test/test_benchmark.py`)
- Konfiguration: `config/benchmark.yaml` (Schwellen, Gates, Score-Gewichte, Version)
- Werkzeug: `tools/benchmark.py`
- Ergebnisse: `results/<lauf>.md` und `results/<lauf>.json`, Rangliste `leaderboard.md`

## Ausführen

```bash
cd ~/smarty_workspace
source install/setup.zsh
python3 src/parking/tools/benchmark.py \
    src/parking/data/BEV_PARKING/BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 \
    --model src/parking/models/<modell>.pt --name <lauf>
```

Mit `--max-images 40` für einen schnellen Probelauf; `--fps` ist die Bildrate der Quell-Rosbag (Zeitstempel aus der Bildnummer, Standard 30).

## Bewertung

| Ebene | Metriken |
| --- | --- |
| L1 Detektion | Precision, Recall, F1 je Klasse, Macro-F1 (Zuordnung über Polygon-IoU ≥ 0,5, gleiche Art) |
| L2 Geometrie | Eckenfehler (mm, Anteil unter 20/50 mm), Mittelpunkt- und Winkelfehler nach dem Rechteck-Fit, Anteil zuverlässiger Fits, Lokalisierung bei 36 mm/10° und 18 mm/5° |
| L3 System | Zielabdeckung, Fehlziele (Ziel auf annotiert besetztem/gesperrtem Platz), Zielwechsel, Zeit bis zum ersten Ziel |
| L4 Laufzeit | Detektor + Pipeline je Bild, Median und p95 |

Gates: G1 keine Fehlziele, G2 p95 ≤ 100 ms, G3 Recall jeder Klasse ≥ 70 %. Das 95-%-Intervall des Scores kommt aus einem Block-Bootstrap über je 10 aufeinanderfolgende Bilder.

## Grenzen der Minimalversion

- **Testset:** v4 wurde mit dem aktuellen Modell vorannotiert (92 % unveränderte Vorschläge). Eckenfehler und Geometrie sind dort zu optimistisch. Für aussagekräftige Werte eine Fahrt vollständig von Hand annotieren und nie trainieren.
- **Laufzeit:** gemessen auf dem Rechner, auf dem das Werkzeug läuft. G2 gilt erst auf dem NUC.
- **Ohne Pose:** Die Testfahrten haben keine Fahrzeugpose, das Tracking läuft im Fahrzeug-KS.
- **Nicht gemessen:** Tracks je echtem Platz (braucht Track-IDs in der Ground Truth); das Gewicht wird auf die übrigen Metriken verteilt.
- **Vergleichbarkeit:** Nur Läufe mit gleicher `version` in `config/benchmark.yaml`, gleichen Testdaten und gleichem Messrechner direkt vergleichen.
