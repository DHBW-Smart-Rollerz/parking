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
    src/parking/data/BEV_PARKING_calib_2026-10-28/BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 \
    --model src/parking/models/<modell>.pt --name <lauf>
```

Mit `--max-images 40` für einen schnellen Probelauf; `--fps` ist die Bildrate der Quell-Rosbag (Zeitstempel aus der Bildnummer, Standard 30).

Wie im Fahrzeug mit `--odometry` (Pose aus der visuellen Odometrie `tools/visual_odometry.py` statt der pose_estimation) und `--field-of-view` (Plätze außerhalb des Kamerabilds bleiben verdeckt erhalten, wie im Node). Beides ist standardmäßig aus, damit die Rangliste vergleichbar bleibt; der Bericht nennt die Einstellungen in der Zeile „Pipeline“. Mit `--planning-config` lässt sich eine andere Tracker-/Planer-Konfiguration testen.

## Bewertung

| Ebene | Metriken |
| --- | --- |
| L1 Detektion | Precision, Recall, F1 je Klasse, Macro-F1 (Zuordnung über Polygon-IoU ≥ 0,5, gleiche Art) |
| L2 Geometrie | Eckenfehler (mm, Anteil unter 20/50 mm), Mittelpunkt- und Winkelfehler nach dem Rechteck-Fit, Anteil zuverlässiger Fits, Lokalisierung bei 36 mm/10° und 18 mm/5° |
| L3 System | Zielabdeckung, Fehlziele (Ziel auf annotiert besetztem/gesperrtem Platz), Zielwechsel, Zeit bis zum ersten Ziel; zusätzlich ohne Score: bestätigte Tracks je annotiertem Platz und Anteil der Plätze mit doppeltem Track |
| L4 Laufzeit | Detektor + Pipeline je Bild, Median und p95 |

Gates: G1 keine Fehlziele, G2 p95 ≤ 100 ms, G3 Recall jeder Klasse ≥ 70 %. Das 95-%-Intervall des Scores kommt aus einem Block-Bootstrap über je 10 aufeinanderfolgende Bilder.

## Grenzen der Minimalversion

- **Kalibrierung:** Die Testbilder müssen mit der Kalibrierung der Fahrt erzeugt sein. `data/BEV_PARKING` stammt aus der alten Pipeline (Hauptpunkt verschoben, siehe `tools/convert_dataset_calibration.py`). `data/BEV_PARKING_calib_2026-10-28` ist mit `config/parking_bev/calib_2026-10-28.bin` (camera_preprocessing) neu erzeugt, die Annotationen sind exakt umgerechnet. Ergebnisse auf den beiden Fassungen nicht vergleichen.

- **Testset:** v4 wurde mit dem aktuellen Modell vorannotiert (92 % unveränderte Vorschläge). Eckenfehler und Geometrie sind dort zu optimistisch. Für aussagekräftige Werte eine Fahrt vollständig von Hand annotieren und nie trainieren.
- **Laufzeit:** gemessen auf dem Rechner, auf dem das Werkzeug läuft. G2 gilt erst auf dem NUC.
- **Ohne Pose:** Die Testfahrten haben keine Fahrzeugpose, das Tracking läuft im Fahrzeug-KS (Standard) oder mit der Pose der visuellen Odometrie (`--odometry`). Ohne Pose sind Zielabdeckung und Zielwechsel deutlich schlechter als im Fahrzeug (v5: Abdeckung 53 % statt 63 %).
- **Nicht im Score:** `tracks_per_spot` (Gewicht wird verteilt). Gemessen und berichtet werden stattdessen `tracks_per_tracked_spot` und `duplicate_spot_rate`: jeder bestätigte Track zählt beim nächsten annotierten Platz gleicher Art im Umkreis von `target_gate`. Sie in den Score aufzunehmen ändert die Scores, dann `version` erhöhen.
- **Vergleichbarkeit:** Nur Läufe mit gleicher `version` in `config/benchmark.yaml`, gleichen Testdaten und gleichem Messrechner direkt vergleichen.
