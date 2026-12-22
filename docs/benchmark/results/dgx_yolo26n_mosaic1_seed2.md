# Benchmark: dgx_yolo26n_mosaic1_seed2

**Score 50.2 (95 %-Intervall 42.4 bis 56.2): nicht gewertet**

| Steckbrief | |
| --- | --- |
| Datum | 2026-12-06T11:36:25+01:00 |
| Benchmark-Version | 1 |
| Modell | `/home/smartrollerz/smarty_workspace/src/parking/runs/dgx/yolo26n_mosaic1_seed2/weights/best.pt` (SHA-256 d93569dd9ffd) |
| Commit parking | 471281f+dirty |
| Testdaten | BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 (210 Bilder) |
| Messrechner | 11th Gen Intel(R) Core(TM) i5-1145G7 @ 2.60GHz |

## Gates

| Gate | Metrik | Grenze | Wert | Ergebnis |
| --- | --- | --- | --- | --- |
| G1 Sicherheit | wrong_target_rate | <= 0.0 | 0.241 | failed |
| G2 Echtzeit | latency_p95_ms | <= 100.0 | 152.723 | failed |
| G3 Keine vergessene Klasse | min_class_recall | >= 0.7 | 0.364 | failed |

## Score

| Metrik | Wert | schlecht -> gut | normiert | Gewicht |
| --- | --- | --- | --- | --- |
| macro_f1 | 0.871 | 0.7 -> 1.0 | 0.57 | 30 |
| center_error_median | 16.706 | 100 -> 0 | 0.83 | 10 |
| center_error_p90 | 69.502 | 300 -> 50 | 0.92 | 5 |
| yaw_error_median | 1.165 | 10 -> 0 | 0.88 | 5 |
| valid_fit_rate | 0.807 | 0.5 -> 1.0 | 0.61 | 5 |
| target_coverage | 0.831 | 0.5 -> 1.0 | 0.66 | 15 |
| time_to_first_target_s | 3.500 | 3.0 -> 0.5 | 0.00 | 5 |
| target_switches_per_100 | 4.762 | 5 -> 0 | 0.05 | 5 |
| latency_p95_ms | 152.723 | 100 -> 40 | 0.00 | 15 |

Nicht gemessen (Gewicht auf die anderen verteilt): tracks_per_spot

## L1 Detektion

| Klasse | annotiert | erkannt | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Parking_90_besetzt | 125 | 133 | 94.0 % | 100.0 % | 0.969 |
| Parking_90_free | 267 | 310 | 85.5 % | 99.3 % | 0.919 |
| Parking_90_gesperrt | 55 | 32 | 62.5 % | 36.4 % | 0.460 |
| Parking_Parallel_Besetzt | 59 | 62 | 91.9 % | 96.6 % | 0.942 |
| Parking_Parallel_Frei | 107 | 97 | 99.0 % | 89.7 % | 0.941 |
| Parking_Parallel_Gesperrt | 85 | 86 | 98.8 % | 100.0 % | 0.994 |
| **alle** | | | 90.0 % | 92.8 % | Macro-F1 0.871 |

Zuordnung: Polygon-IoU >= 0.5 bei gleicher Art; falscher Status = Fehler beider Klassen.

## L2 Geometrie

| Metrik | Wert |
| --- | --- |
| Eckenfehler sichtbar, Median | 13.0 mm |
| Eckenfehler geschaetzt, Median | 23.2 mm |
| Ecken innerhalb 20 mm | 63.1 % |
| Ecken innerhalb 50 mm | 88.8 % |
| Mittelpunktfehler Median / P90 | 16.7 mm / 69.5 mm |
| Winkelfehler Median | 1.2 deg |
| Anteil zuverlaessiger Fits | 80.7 % |
| Lokalisiert (loose: 36 mm / 10 deg) | 77.2 % |
| Lokalisiert (strict: 18 mm / 5 deg) | 49.8 % |

## L3 System (Pipeline ueber jede Sequenz, Fahrzeug-KS)

| Metrik | Wert |
| --- | --- |
| Zielabdeckung (Bilder mit Ziel, wenn ein freier Platz annotiert ist) | 83.1 % |
| Fehlziele (Ziel auf besetztem/gesperrtem Platz) | 27 von 112 pruefbaren Zielbildern (24.1 %) |
| Zielwechsel je 100 Bilder | 4.8 |
| Zeit bis zum ersten Ziel | 3.5 s |

## L4 Laufzeit (Detektor + Pipeline, dieser Rechner)

Median 90.6 ms, p95 152.7 ms
