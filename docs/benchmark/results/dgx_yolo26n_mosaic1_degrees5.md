# Benchmark: dgx_yolo26n_mosaic1_degrees5

**Score 54.9 (95 %-Intervall 48.7 bis 59.4): nicht gewertet**

| Steckbrief | |
| --- | --- |
| Datum | 2026-12-06T11:36:56+01:00 |
| Benchmark-Version | 1 |
| Modell | `/home/smartrollerz/smarty_workspace/src/parking/runs/dgx/yolo26n_mosaic1_degrees5/weights/best.pt` (SHA-256 ead8acabb34c) |
| Commit parking | 471281f+dirty |
| Testdaten | BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 (210 Bilder) |
| Messrechner | 11th Gen Intel(R) Core(TM) i5-1145G7 @ 2.60GHz |

## Gates

| Gate | Metrik | Grenze | Wert | Ergebnis |
| --- | --- | --- | --- | --- |
| G1 Sicherheit | wrong_target_rate | <= 0.0 | 0.108 | failed |
| G2 Echtzeit | latency_p95_ms | <= 100.0 | 186.101 | failed |
| G3 Keine vergessene Klasse | min_class_recall | >= 0.7 | 0.673 | failed |

## Score

| Metrik | Wert | schlecht -> gut | normiert | Gewicht |
| --- | --- | --- | --- | --- |
| macro_f1 | 0.933 | 0.7 -> 1.0 | 0.78 | 30 |
| center_error_median | 9.645 | 100 -> 0 | 0.90 | 10 |
| center_error_p90 | 51.232 | 300 -> 50 | 1.00 | 5 |
| yaw_error_median | 0.934 | 10 -> 0 | 0.91 | 5 |
| valid_fit_rate | 0.771 | 0.5 -> 1.0 | 0.54 | 5 |
| target_coverage | 0.754 | 0.5 -> 1.0 | 0.51 | 15 |
| time_to_first_target_s | 6.333 | 3.0 -> 0.5 | 0.00 | 5 |
| target_switches_per_100 | 6.667 | 5 -> 0 | 0.00 | 5 |
| latency_p95_ms | 186.101 | 100 -> 40 | 0.00 | 15 |

Nicht gemessen (Gewicht auf die anderen verteilt): tracks_per_spot

## L1 Detektion

| Klasse | annotiert | erkannt | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Parking_90_besetzt | 125 | 128 | 95.3 % | 97.6 % | 0.964 |
| Parking_90_free | 267 | 293 | 89.4 % | 98.1 % | 0.936 |
| Parking_90_gesperrt | 55 | 41 | 90.2 % | 67.3 % | 0.771 |
| Parking_Parallel_Besetzt | 59 | 63 | 93.7 % | 100.0 % | 0.967 |
| Parking_Parallel_Frei | 107 | 102 | 99.0 % | 94.4 % | 0.967 |
| Parking_Parallel_Gesperrt | 85 | 86 | 98.8 % | 100.0 % | 0.994 |
| **alle** | | | 93.4 % | 95.4 % | Macro-F1 0.933 |

Zuordnung: Polygon-IoU >= 0.5 bei gleicher Art; falscher Status = Fehler beider Klassen.

## L2 Geometrie

| Metrik | Wert |
| --- | --- |
| Eckenfehler sichtbar, Median | 10.8 mm |
| Eckenfehler geschaetzt, Median | 18.1 mm |
| Ecken innerhalb 20 mm | 72.8 % |
| Ecken innerhalb 50 mm | 94.1 % |
| Mittelpunktfehler Median / P90 | 9.6 mm / 51.2 mm |
| Winkelfehler Median | 0.9 deg |
| Anteil zuverlaessiger Fits | 77.1 % |
| Lokalisiert (loose: 36 mm / 10 deg) | 81.6 % |
| Lokalisiert (strict: 18 mm / 5 deg) | 70.8 % |

## L3 System (Pipeline ueber jede Sequenz, Fahrzeug-KS)

| Metrik | Wert |
| --- | --- |
| Zielabdeckung (Bilder mit Ziel, wenn ein freier Platz annotiert ist) | 75.4 % |
| Fehlziele (Ziel auf besetztem/gesperrtem Platz) | 11 von 102 pruefbaren Zielbildern (10.8 %) |
| Zielwechsel je 100 Bilder | 6.7 |
| Zeit bis zum ersten Ziel | 6.3 s |

## L4 Laufzeit (Detektor + Pipeline, dieser Rechner)

Median 90.0 ms, p95 186.1 ms
