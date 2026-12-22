# Benchmark: dgx_yolo26n_mosaic1_seed1

**Score 51.7 (95 %-Intervall 42.1 bis 57.0): nicht gewertet**

| Steckbrief | |
| --- | --- |
| Datum | 2026-12-06T11:35:54+01:00 |
| Benchmark-Version | 1 |
| Modell | `/home/smartrollerz/smarty_workspace/src/parking/runs/dgx/yolo26n_mosaic1_seed1/weights/best.pt` (SHA-256 b3a7b8fc850a) |
| Commit parking | 471281f+dirty |
| Testdaten | BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 (210 Bilder) |
| Messrechner | 11th Gen Intel(R) Core(TM) i5-1145G7 @ 2.60GHz |

## Gates

| Gate | Metrik | Grenze | Wert | Ergebnis |
| --- | --- | --- | --- | --- |
| G1 Sicherheit | wrong_target_rate | <= 0.0 | 0.000 | passed |
| G2 Echtzeit | latency_p95_ms | <= 100.0 | 146.494 | failed |
| G3 Keine vergessene Klasse | min_class_recall | >= 0.7 | 0.473 | failed |

## Score

| Metrik | Wert | schlecht -> gut | normiert | Gewicht |
| --- | --- | --- | --- | --- |
| macro_f1 | 0.907 | 0.7 -> 1.0 | 0.69 | 30 |
| center_error_median | 11.697 | 100 -> 0 | 0.88 | 10 |
| center_error_p90 | 36.477 | 300 -> 50 | 1.00 | 5 |
| yaw_error_median | 0.913 | 10 -> 0 | 0.91 | 5 |
| valid_fit_rate | 0.787 | 0.5 -> 1.0 | 0.57 | 5 |
| target_coverage | 0.732 | 0.5 -> 1.0 | 0.46 | 15 |
| time_to_first_target_s | 6.333 | 3.0 -> 0.5 | 0.00 | 5 |
| target_switches_per_100 | 4.762 | 5 -> 0 | 0.05 | 5 |
| latency_p95_ms | 146.494 | 100 -> 40 | 0.00 | 15 |

Nicht gemessen (Gewicht auf die anderen verteilt): tracks_per_spot

## L1 Detektion

| Klasse | annotiert | erkannt | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Parking_90_besetzt | 125 | 124 | 100.0 % | 99.2 % | 0.996 |
| Parking_90_free | 267 | 286 | 90.6 % | 97.0 % | 0.937 |
| Parking_90_gesperrt | 55 | 32 | 81.2 % | 47.3 % | 0.598 |
| Parking_Parallel_Besetzt | 59 | 57 | 98.2 % | 94.9 % | 0.966 |
| Parking_Parallel_Frei | 107 | 97 | 100.0 % | 90.7 % | 0.951 |
| Parking_Parallel_Gesperrt | 85 | 86 | 98.8 % | 100.0 % | 0.994 |
| **alle** | | | 94.9 % | 92.7 % | Macro-F1 0.907 |

Zuordnung: Polygon-IoU >= 0.5 bei gleicher Art; falscher Status = Fehler beider Klassen.

## L2 Geometrie

| Metrik | Wert |
| --- | --- |
| Eckenfehler sichtbar, Median | 10.8 mm |
| Eckenfehler geschaetzt, Median | 18.7 mm |
| Ecken innerhalb 20 mm | 70.5 % |
| Ecken innerhalb 50 mm | 93.9 % |
| Mittelpunktfehler Median / P90 | 11.7 mm / 36.5 mm |
| Winkelfehler Median | 0.9 deg |
| Anteil zuverlaessiger Fits | 78.7 % |
| Lokalisiert (loose: 36 mm / 10 deg) | 83.8 % |
| Lokalisiert (strict: 18 mm / 5 deg) | 69.1 % |

## L3 System (Pipeline ueber jede Sequenz, Fahrzeug-KS)

| Metrik | Wert |
| --- | --- |
| Zielabdeckung (Bilder mit Ziel, wenn ein freier Platz annotiert ist) | 73.2 % |
| Fehlziele (Ziel auf besetztem/gesperrtem Platz) | 0 von 85 pruefbaren Zielbildern (0.0 %) |
| Zielwechsel je 100 Bilder | 4.8 |
| Zeit bis zum ersten Ziel | 6.3 s |

## L4 Laufzeit (Detektor + Pipeline, dieser Rechner)

Median 80.5 ms, p95 146.5 ms
