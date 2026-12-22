# Benchmark: dgx_yolo26n_mosaic1_scale0.5

**Score 51.3 (95 %-Intervall 41.0 bis 56.6): nicht gewertet**

| Steckbrief | |
| --- | --- |
| Datum | 2026-12-06T11:37:27+01:00 |
| Benchmark-Version | 1 |
| Modell | `/home/smartrollerz/smarty_workspace/src/parking/runs/dgx/yolo26n_mosaic1_scale0.5/weights/best.pt` (SHA-256 44b7e2628186) |
| Commit parking | 471281f+dirty |
| Testdaten | BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 (210 Bilder) |
| Messrechner | 11th Gen Intel(R) Core(TM) i5-1145G7 @ 2.60GHz |

## Gates

| Gate | Metrik | Grenze | Wert | Ergebnis |
| --- | --- | --- | --- | --- |
| G1 Sicherheit | wrong_target_rate | <= 0.0 | 0.011 | failed |
| G2 Echtzeit | latency_p95_ms | <= 100.0 | 173.075 | failed |
| G3 Keine vergessene Klasse | min_class_recall | >= 0.7 | 0.473 | failed |

## Score

| Metrik | Wert | schlecht -> gut | normiert | Gewicht |
| --- | --- | --- | --- | --- |
| macro_f1 | 0.919 | 0.7 -> 1.0 | 0.73 | 30 |
| center_error_median | 10.338 | 100 -> 0 | 0.90 | 10 |
| center_error_p90 | 48.873 | 300 -> 50 | 1.00 | 5 |
| yaw_error_median | 0.866 | 10 -> 0 | 0.91 | 5 |
| valid_fit_rate | 0.791 | 0.5 -> 1.0 | 0.58 | 5 |
| target_coverage | 0.656 | 0.5 -> 1.0 | 0.31 | 15 |
| time_to_first_target_s | 6.333 | 3.0 -> 0.5 | 0.00 | 5 |
| target_switches_per_100 | 4.286 | 5 -> 0 | 0.14 | 5 |
| latency_p95_ms | 173.075 | 100 -> 40 | 0.00 | 15 |

Nicht gemessen (Gewicht auf die anderen verteilt): tracks_per_spot

## L1 Detektion

| Klasse | annotiert | erkannt | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Parking_90_besetzt | 125 | 125 | 100.0 % | 100.0 % | 1.000 |
| Parking_90_free | 267 | 296 | 88.9 % | 98.5 % | 0.934 |
| Parking_90_gesperrt | 55 | 27 | 96.3 % | 47.3 % | 0.634 |
| Parking_Parallel_Besetzt | 59 | 59 | 98.3 % | 98.3 % | 0.983 |
| Parking_Parallel_Frei | 107 | 101 | 99.0 % | 93.5 % | 0.962 |
| Parking_Parallel_Gesperrt | 85 | 85 | 100.0 % | 100.0 % | 1.000 |
| **alle** | | | 94.8 % | 94.1 % | Macro-F1 0.919 |

Zuordnung: Polygon-IoU >= 0.5 bei gleicher Art; falscher Status = Fehler beider Klassen.

## L2 Geometrie

| Metrik | Wert |
| --- | --- |
| Eckenfehler sichtbar, Median | 10.1 mm |
| Eckenfehler geschaetzt, Median | 18.6 mm |
| Ecken innerhalb 20 mm | 72.0 % |
| Ecken innerhalb 50 mm | 94.0 % |
| Mittelpunktfehler Median / P90 | 10.3 mm / 48.9 mm |
| Winkelfehler Median | 0.9 deg |
| Anteil zuverlaessiger Fits | 79.1 % |
| Lokalisiert (loose: 36 mm / 10 deg) | 83.2 % |
| Lokalisiert (strict: 18 mm / 5 deg) | 73.9 % |

## L3 System (Pipeline ueber jede Sequenz, Fahrzeug-KS)

| Metrik | Wert |
| --- | --- |
| Zielabdeckung (Bilder mit Ziel, wenn ein freier Platz annotiert ist) | 65.6 % |
| Fehlziele (Ziel auf besetztem/gesperrtem Platz) | 1 von 88 pruefbaren Zielbildern (1.1 %) |
| Zielwechsel je 100 Bilder | 4.3 |
| Zeit bis zum ersten Ziel | 6.3 s |

## L4 Laufzeit (Detektor + Pipeline, dieser Rechner)

Median 89.0 ms, p95 173.1 ms
