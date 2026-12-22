# Benchmark: old_vehicle_model

**Score 44.5 (95 %-Intervall 36.6 bis 49.0): nicht gewertet**

| Steckbrief | |
| --- | --- |
| Datum | 2026-12-06T11:35:26+01:00 |
| Benchmark-Version | 1 |
| Modell | `/home/smartrollerz/smarty_workspace/src/parking/models/yolo_pose_parking_bev.pt` (SHA-256 d6e5345f8d0f) |
| Commit parking | 471281f+dirty |
| Testdaten | BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 (210 Bilder) |
| Messrechner | 11th Gen Intel(R) Core(TM) i5-1145G7 @ 2.60GHz |

## Gates

| Gate | Metrik | Grenze | Wert | Ergebnis |
| --- | --- | --- | --- | --- |
| G1 Sicherheit | wrong_target_rate | <= 0.0 | 0.000 | passed |
| G2 Echtzeit | latency_p95_ms | <= 100.0 | 179.660 | failed |
| G3 Keine vergessene Klasse | min_class_recall | >= 0.7 | 0.545 | failed |

## Score

| Metrik | Wert | schlecht -> gut | normiert | Gewicht |
| --- | --- | --- | --- | --- |
| macro_f1 | 0.866 | 0.7 -> 1.0 | 0.55 | 30 |
| center_error_median | 19.926 | 100 -> 0 | 0.80 | 10 |
| center_error_p90 | 139.850 | 300 -> 50 | 0.64 | 5 |
| yaw_error_median | 1.366 | 10 -> 0 | 0.86 | 5 |
| valid_fit_rate | 0.734 | 0.5 -> 1.0 | 0.47 | 5 |
| target_coverage | 0.760 | 0.5 -> 1.0 | 0.52 | 15 |
| time_to_first_target_s | 4.333 | 3.0 -> 0.5 | 0.00 | 5 |
| target_switches_per_100 | 6.190 | 5 -> 0 | 0.00 | 5 |
| latency_p95_ms | 179.660 | 100 -> 40 | 0.00 | 15 |

Nicht gemessen (Gewicht auf die anderen verteilt): tracks_per_spot

## L1 Detektion

| Klasse | annotiert | erkannt | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Parking_90_besetzt | 125 | 127 | 93.7 % | 95.2 % | 0.944 |
| Parking_90_free | 267 | 324 | 80.9 % | 98.1 % | 0.887 |
| Parking_90_gesperrt | 55 | 42 | 71.4 % | 54.5 % | 0.619 |
| Parking_Parallel_Besetzt | 59 | 66 | 77.3 % | 86.4 % | 0.816 |
| Parking_Parallel_Frei | 107 | 101 | 96.0 % | 90.7 % | 0.933 |
| Parking_Parallel_Gesperrt | 85 | 85 | 100.0 % | 100.0 % | 1.000 |
| **alle** | | | 86.4 % | 92.3 % | Macro-F1 0.866 |

Zuordnung: Polygon-IoU >= 0.5 bei gleicher Art; falscher Status = Fehler beider Klassen.

## L2 Geometrie

| Metrik | Wert |
| --- | --- |
| Eckenfehler sichtbar, Median | 9.3 mm |
| Eckenfehler geschaetzt, Median | 16.7 mm |
| Ecken innerhalb 20 mm | 68.5 % |
| Ecken innerhalb 50 mm | 80.0 % |
| Mittelpunktfehler Median / P90 | 19.9 mm / 139.9 mm |
| Winkelfehler Median | 1.4 deg |
| Anteil zuverlaessiger Fits | 73.4 % |
| Lokalisiert (loose: 36 mm / 10 deg) | 48.6 % |
| Lokalisiert (strict: 18 mm / 5 deg) | 41.3 % |

## L3 System (Pipeline ueber jede Sequenz, Fahrzeug-KS)

| Metrik | Wert |
| --- | --- |
| Zielabdeckung (Bilder mit Ziel, wenn ein freier Platz annotiert ist) | 76.0 % |
| Fehlziele (Ziel auf besetztem/gesperrtem Platz) | 0 von 73 pruefbaren Zielbildern (0.0 %) |
| Zielwechsel je 100 Bilder | 6.2 |
| Zeit bis zum ersten Ziel | 4.3 s |

## L4 Laufzeit (Detektor + Pipeline, dieser Rechner)

Median 86.3 ms, p95 179.7 ms
