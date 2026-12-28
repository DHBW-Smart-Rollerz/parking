# Benchmark: nuc_hailo8_1ch_lat_2026-12-28

**Score 73.7 (95 %-Intervall 69.0 bis 77.0): brauchbar mit Schwaechen**

| Steckbrief | |
| --- | --- |
| Datum | 2026-12-28T12:35:52+01:00 |
| Benchmark-Version | 1 |
| Modell | `/home/smartrollerz/smarty_workspace/src/parking/models/yolo_pose_parking_bev_2026-12-20_736x800_1ch_lat.hef` (SHA-256 26a31aa9e001) |
| Commit parking | 5e59a41 |
| Testdaten | BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 (210 Bilder) |
| Messrechner | Intel(R) Core(TM) Ultra 7 265H |

## Gates

| Gate | Metrik | Grenze | Wert | Ergebnis |
| --- | --- | --- | --- | --- |
| G1 Sicherheit | wrong_target_rate | <= 0.0 | 0.000 | passed |
| G2 Echtzeit | latency_p95_ms | <= 100.0 | 11.684 | passed |
| G3 Keine vergessene Klasse | min_class_recall | >= 0.7 | 0.709 | passed |

## Score

| Metrik | Wert | schlecht -> gut | normiert | Gewicht |
| --- | --- | --- | --- | --- |
| macro_f1 | 0.939 | 0.7 -> 1.0 | 0.80 | 30 |
| center_error_median | 10.094 | 100 -> 0 | 0.90 | 10 |
| center_error_p90 | 32.073 | 300 -> 50 | 1.00 | 5 |
| yaw_error_median | 0.907 | 10 -> 0 | 0.91 | 5 |
| valid_fit_rate | 0.797 | 0.5 -> 1.0 | 0.59 | 5 |
| target_coverage | 0.781 | 0.5 -> 1.0 | 0.56 | 15 |
| time_to_first_target_s | 3.500 | 3.0 -> 0.5 | 0.00 | 5 |
| target_switches_per_100 | 3.810 | 5 -> 0 | 0.24 | 5 |
| latency_p95_ms | 11.684 | 100 -> 40 | 1.00 | 15 |

Nicht gemessen (Gewicht auf die anderen verteilt): tracks_per_spot

## L1 Detektion

| Klasse | annotiert | erkannt | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Parking_90_besetzt | 125 | 125 | 98.4 % | 98.4 % | 0.984 |
| Parking_90_free | 267 | 252 | 96.4 % | 91.0 % | 0.936 |
| Parking_90_gesperrt | 55 | 43 | 90.7 % | 70.9 % | 0.796 |
| Parking_Parallel_Besetzt | 59 | 56 | 100.0 % | 94.9 % | 0.974 |
| Parking_Parallel_Frei | 107 | 98 | 100.0 % | 91.6 % | 0.956 |
| Parking_Parallel_Gesperrt | 85 | 85 | 98.8 % | 98.8 % | 0.988 |
| **alle** | | | 97.6 % | 92.1 % | Macro-F1 0.939 |

Zuordnung: Polygon-IoU >= 0.5 bei gleicher Art; falscher Status = Fehler beider Klassen.

## L2 Geometrie

| Metrik | Wert |
| --- | --- |
| Eckenfehler sichtbar, Median | 19.4 mm |
| Eckenfehler geschaetzt, Median | 25.7 mm |
| Ecken innerhalb 20 mm | 49.3 % |
| Ecken innerhalb 50 mm | 91.0 % |
| Mittelpunktfehler Median / P90 | 10.1 mm / 32.1 mm |
| Winkelfehler Median | 0.9 deg |
| Anteil zuverlaessiger Fits | 79.7 % |
| Lokalisiert (loose: 36 mm / 10 deg) | 85.1 % |
| Lokalisiert (strict: 18 mm / 5 deg) | 74.0 % |

## L3 System (Pipeline ueber jede Sequenz, Fahrzeug-KS)

| Metrik | Wert |
| --- | --- |
| Zielabdeckung (Bilder mit Ziel, wenn ein freier Platz annotiert ist) | 78.1 % |
| Fehlziele (Ziel auf besetztem/gesperrtem Platz) | 0 von 109 pruefbaren Zielbildern (0.0 %) |
| Zielwechsel je 100 Bilder | 3.8 |
| Zeit bis zum ersten Ziel | 3.5 s |

## L4 Laufzeit (Detektor + Pipeline, dieser Rechner)

Median 10.8 ms, p95 11.7 ms
