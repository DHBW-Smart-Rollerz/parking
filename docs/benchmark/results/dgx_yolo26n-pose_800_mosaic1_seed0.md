# Benchmark: dgx_yolo26n-pose_800_mosaic1_seed0

**Score 50.8 (95 %-Intervall 42.8 bis 56.0): nicht gewertet**

| Steckbrief | |
| --- | --- |
| Datum | 2026-12-06T09:53:50+01:00 |
| Benchmark-Version | 1 |
| Modell | `/home/smartrollerz/smarty_workspace/src/parking/runs/dgx/yolo26n-pose_800_mosaic1_seed0/weights/best.pt` (SHA-256 ba58ffd5ce12) |
| Commit parking | 471281f+dirty |
| Testdaten | BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 (210 Bilder) |
| Messrechner | 11th Gen Intel(R) Core(TM) i5-1145G7 @ 2.60GHz |

## Gates

| Gate | Metrik | Grenze | Wert | Ergebnis |
| --- | --- | --- | --- | --- |
| G1 Sicherheit | wrong_target_rate | <= 0.0 | 0.141 | failed |
| G2 Echtzeit | latency_p95_ms | <= 100.0 | 143.444 | failed |
| G3 Keine vergessene Klasse | min_class_recall | >= 0.7 | 0.545 | failed |

## Score

| Metrik | Wert | schlecht -> gut | normiert | Gewicht |
| --- | --- | --- | --- | --- |
| macro_f1 | 0.911 | 0.7 -> 1.0 | 0.70 | 30 |
| center_error_median | 11.140 | 100 -> 0 | 0.89 | 10 |
| center_error_p90 | 52.252 | 300 -> 50 | 0.99 | 5 |
| yaw_error_median | 0.882 | 10 -> 0 | 0.91 | 5 |
| valid_fit_rate | 0.794 | 0.5 -> 1.0 | 0.59 | 5 |
| target_coverage | 0.694 | 0.5 -> 1.0 | 0.39 | 15 |
| time_to_first_target_s | 6.333 | 3.0 -> 0.5 | 0.00 | 5 |
| target_switches_per_100 | 7.143 | 5 -> 0 | 0.00 | 5 |
| latency_p95_ms | 143.444 | 100 -> 40 | 0.00 | 15 |

Nicht gemessen (Gewicht auf die anderen verteilt): tracks_per_spot

## L1 Detektion

| Klasse | annotiert | erkannt | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Parking_90_besetzt | 125 | 122 | 98.4 % | 96.0 % | 0.972 |
| Parking_90_free | 267 | 285 | 90.2 % | 96.3 % | 0.931 |
| Parking_90_gesperrt | 55 | 35 | 85.7 % | 54.5 % | 0.667 |
| Parking_Parallel_Besetzt | 59 | 57 | 96.5 % | 93.2 % | 0.948 |
| Parking_Parallel_Frei | 107 | 99 | 100.0 % | 92.5 % | 0.961 |
| Parking_Parallel_Gesperrt | 85 | 87 | 97.7 % | 100.0 % | 0.988 |
| **alle** | | | 94.3 % | 92.6 % | Macro-F1 0.911 |

Zuordnung: Polygon-IoU >= 0.5 bei gleicher Art; falscher Status = Fehler beider Klassen.

## L2 Geometrie

| Metrik | Wert |
| --- | --- |
| Eckenfehler sichtbar, Median | 11.3 mm |
| Eckenfehler geschaetzt, Median | 21.0 mm |
| Ecken innerhalb 20 mm | 68.4 % |
| Ecken innerhalb 50 mm | 93.3 % |
| Mittelpunktfehler Median / P90 | 11.1 mm / 52.3 mm |
| Winkelfehler Median | 0.9 deg |
| Anteil zuverlaessiger Fits | 79.4 % |
| Lokalisiert (loose: 36 mm / 10 deg) | 81.6 % |
| Lokalisiert (strict: 18 mm / 5 deg) | 72.0 % |

## L3 System (Pipeline ueber jede Sequenz, Fahrzeug-KS)

| Metrik | Wert |
| --- | --- |
| Zielabdeckung (Bilder mit Ziel, wenn ein freier Platz annotiert ist) | 69.4 % |
| Fehlziele (Ziel auf besetztem/gesperrtem Platz) | 13 von 92 pruefbaren Zielbildern (14.1 %) |
| Zielwechsel je 100 Bilder | 7.1 |
| Zeit bis zum ersten Ziel | 6.3 s |

## L4 Laufzeit (Detektor + Pipeline, dieser Rechner)

Median 78.6 ms, p95 143.4 ms
