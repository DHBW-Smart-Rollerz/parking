# Benchmark: nuc_openvino_2026-12-20

**Score 70.4 (95 %-Intervall 65.7 bis 73.7): brauchbar mit Schwaechen**

| Steckbrief | |
| --- | --- |
| Datum | 2026-12-22T11:37:39+01:00 |
| Benchmark-Version | 1 |
| Modell | `/home/smartrollerz/smarty_workspace/src/parking/models/yolo_pose_parking_bev_2026-12-20_openvino_model` (SHA-256 -) |
| Commit parking | 507747d |
| Testdaten | BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 (210 Bilder) |
| Messrechner | Intel(R) Core(TM) Ultra 7 265H |

## Gates

| Gate | Metrik | Grenze | Wert | Ergebnis |
| --- | --- | --- | --- | --- |
| G1 Sicherheit | wrong_target_rate | <= 0.0 | 0.000 | passed |
| G2 Echtzeit | latency_p95_ms | <= 100.0 | 28.969 | passed |
| G3 Keine vergessene Klasse | min_class_recall | >= 0.7 | 0.709 | passed |

## Score

| Metrik | Wert | schlecht -> gut | normiert | Gewicht |
| --- | --- | --- | --- | --- |
| macro_f1 | 0.943 | 0.7 -> 1.0 | 0.81 | 30 |
| center_error_median | 10.109 | 100 -> 0 | 0.90 | 10 |
| center_error_p90 | 35.329 | 300 -> 50 | 1.00 | 5 |
| yaw_error_median | 0.847 | 10 -> 0 | 0.92 | 5 |
| valid_fit_rate | 0.780 | 0.5 -> 1.0 | 0.56 | 5 |
| target_coverage | 0.699 | 0.5 -> 1.0 | 0.40 | 15 |
| time_to_first_target_s | 3.667 | 3.0 -> 0.5 | 0.00 | 5 |
| target_switches_per_100 | 4.762 | 5 -> 0 | 0.05 | 5 |
| latency_p95_ms | 28.969 | 100 -> 40 | 1.00 | 15 |

Nicht gemessen (Gewicht auf die anderen verteilt): tracks_per_spot

## L1 Detektion

| Klasse | annotiert | erkannt | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Parking_90_besetzt | 125 | 126 | 98.4 % | 99.2 % | 0.988 |
| Parking_90_free | 267 | 261 | 94.6 % | 92.5 % | 0.936 |
| Parking_90_gesperrt | 55 | 43 | 90.7 % | 70.9 % | 0.796 |
| Parking_Parallel_Besetzt | 59 | 56 | 100.0 % | 94.9 % | 0.974 |
| Parking_Parallel_Frei | 107 | 101 | 100.0 % | 94.4 % | 0.971 |
| Parking_Parallel_Gesperrt | 85 | 86 | 98.8 % | 100.0 % | 0.994 |
| **alle** | | | 96.9 % | 93.4 % | Macro-F1 0.943 |

Zuordnung: Polygon-IoU >= 0.5 bei gleicher Art; falscher Status = Fehler beider Klassen.

## L2 Geometrie

| Metrik | Wert |
| --- | --- |
| Eckenfehler sichtbar, Median | 10.1 mm |
| Eckenfehler geschaetzt, Median | 16.0 mm |
| Ecken innerhalb 20 mm | 73.0 % |
| Ecken innerhalb 50 mm | 94.6 % |
| Mittelpunktfehler Median / P90 | 10.1 mm / 35.3 mm |
| Winkelfehler Median | 0.8 deg |
| Anteil zuverlaessiger Fits | 78.0 % |
| Lokalisiert (loose: 36 mm / 10 deg) | 84.8 % |
| Lokalisiert (strict: 18 mm / 5 deg) | 73.5 % |

## L3 System (Pipeline ueber jede Sequenz, Fahrzeug-KS)

| Metrik | Wert |
| --- | --- |
| Zielabdeckung (Bilder mit Ziel, wenn ein freier Platz annotiert ist) | 69.9 % |
| Fehlziele (Ziel auf besetztem/gesperrtem Platz) | 0 von 98 pruefbaren Zielbildern (0.0 %) |
| Zielwechsel je 100 Bilder | 4.8 |
| Zeit bis zum ersten Ziel | 3.7 s |

## L4 Laufzeit (Detektor + Pipeline, dieser Rechner)

Median 25.3 ms, p95 29.0 ms
