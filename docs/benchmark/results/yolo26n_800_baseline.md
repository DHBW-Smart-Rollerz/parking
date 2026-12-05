# Benchmark: yolo26n_800_baseline

**Score 57.6 (95 %-Intervall 49.7 bis 63.0): nicht gewertet**

| Steckbrief | |
| --- | --- |
| Datum | 2026-11-27T12:23:51+01:00 |
| Benchmark-Version | 1 |
| Modell | `/home/smartrollerz/smarty_workspace/src/parking/models/yolo_pose_parking_bev.pt` (SHA-256 d6e5345f8d0f) |
| Commit parking | 215db13+dirty |
| Testdaten | BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 (210 Bilder) |
| Messrechner | 11th Gen Intel(R) Core(TM) i5-1145G7 @ 2.60GHz |

## Gates

| Gate | Metrik | Grenze | Wert | Ergebnis |
| --- | --- | --- | --- | --- |
| G1 Sicherheit | wrong_target_rate | <= 0.0 | 0.216 | failed |
| G2 Echtzeit | latency_p95_ms | <= 100.0 | 169.883 | failed |
| G3 Keine vergessene Klasse | min_class_recall | >= 0.7 | 0.618 | failed |

## Score

| Metrik | Wert | schlecht -> gut | normiert | Gewicht |
| --- | --- | --- | --- | --- |
| macro_f1 | 0.934 | 0.7 -> 1.0 | 0.78 | 30 |
| center_error_median | 0.009 | 100 -> 0 | 1.00 | 10 |
| center_error_p90 | 26.653 | 300 -> 50 | 1.00 | 5 |
| yaw_error_median | 0.001 | 10 -> 0 | 1.00 | 5 |
| valid_fit_rate | 0.705 | 0.5 -> 1.0 | 0.41 | 5 |
| target_coverage | 0.809 | 0.5 -> 1.0 | 0.62 | 15 |
| time_to_first_target_s | 3.833 | 3.0 -> 0.5 | 0.00 | 5 |
| target_switches_per_100 | 7.143 | 5 -> 0 | 0.00 | 5 |
| latency_p95_ms | 169.883 | 100 -> 40 | 0.00 | 15 |

Nicht gemessen (Gewicht auf die anderen verteilt): tracks_per_spot

## L1 Detektion

| Klasse | annotiert | erkannt | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Parking_90_besetzt | 125 | 120 | 100.0 % | 96.0 % | 0.980 |
| Parking_90_free | 267 | 300 | 89.0 % | 100.0 % | 0.942 |
| Parking_90_gesperrt | 55 | 43 | 79.1 % | 61.8 % | 0.694 |
| Parking_Parallel_Besetzt | 59 | 60 | 98.3 % | 100.0 % | 0.992 |
| Parking_Parallel_Frei | 107 | 107 | 100.0 % | 100.0 % | 1.000 |
| Parking_Parallel_Gesperrt | 85 | 85 | 100.0 % | 100.0 % | 1.000 |
| **alle** | | | 94.0 % | 96.3 % | Macro-F1 0.934 |

Zuordnung: Polygon-IoU >= 0.5 bei gleicher Art; falscher Status = Fehler beider Klassen.

## L2 Geometrie

| Metrik | Wert |
| --- | --- |
| Eckenfehler sichtbar, Median | 0.0 mm |
| Eckenfehler geschaetzt, Median | 0.0 mm |
| Ecken innerhalb 20 mm | 94.6 % |
| Ecken innerhalb 50 mm | 98.4 % |
| Mittelpunktfehler Median / P90 | 0.0 mm / 26.7 mm |
| Winkelfehler Median | 0.0 deg |
| Anteil zuverlaessiger Fits | 70.5 % |
| Lokalisiert (loose: 36 mm / 10 deg) | 80.9 % |
| Lokalisiert (strict: 18 mm / 5 deg) | 78.2 % |

## L3 System (Pipeline ueber jede Sequenz, Fahrzeug-KS)

| Metrik | Wert |
| --- | --- |
| Zielabdeckung (Bilder mit Ziel, wenn ein freier Platz annotiert ist) | 80.9 % |
| Fehlziele (Ziel auf besetztem/gesperrtem Platz) | 19 von 88 pruefbaren Zielbildern (21.6 %) |
| Zielwechsel je 100 Bilder | 7.1 |
| Zeit bis zum ersten Ziel | 3.8 s |

## L4 Laufzeit (Detektor + Pipeline, dieser Rechner)

Median 109.3 ms, p95 169.9 ms
