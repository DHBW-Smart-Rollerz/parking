# Benchmark: dgx_yolo26n_mosaic1_gesperrt5

**Score 52.3 (95 %-Intervall 42.2 bis 57.8): nicht gewertet**

| Steckbrief | |
| --- | --- |
| Datum | 2026-12-06T11:37:58+01:00 |
| Benchmark-Version | 1 |
| Modell | `/home/smartrollerz/smarty_workspace/src/parking/runs/dgx/yolo26n_mosaic1_gesperrt5/weights/best.pt` (SHA-256 98d5d71ec4cb) |
| Commit parking | 471281f+dirty |
| Testdaten | BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 (210 Bilder) |
| Messrechner | 11th Gen Intel(R) Core(TM) i5-1145G7 @ 2.60GHz |

## Gates

| Gate | Metrik | Grenze | Wert | Ergebnis |
| --- | --- | --- | --- | --- |
| G1 Sicherheit | wrong_target_rate | <= 0.0 | 0.135 | failed |
| G2 Echtzeit | latency_p95_ms | <= 100.0 | 163.310 | failed |
| G3 Keine vergessene Klasse | min_class_recall | >= 0.7 | 0.473 | failed |

## Score

| Metrik | Wert | schlecht -> gut | normiert | Gewicht |
| --- | --- | --- | --- | --- |
| macro_f1 | 0.908 | 0.7 -> 1.0 | 0.69 | 30 |
| center_error_median | 10.341 | 100 -> 0 | 0.90 | 10 |
| center_error_p90 | 34.580 | 300 -> 50 | 1.00 | 5 |
| yaw_error_median | 0.803 | 10 -> 0 | 0.92 | 5 |
| valid_fit_rate | 0.781 | 0.5 -> 1.0 | 0.56 | 5 |
| target_coverage | 0.749 | 0.5 -> 1.0 | 0.50 | 15 |
| time_to_first_target_s | 6.333 | 3.0 -> 0.5 | 0.00 | 5 |
| target_switches_per_100 | 7.143 | 5 -> 0 | 0.00 | 5 |
| latency_p95_ms | 163.310 | 100 -> 40 | 0.00 | 15 |

Nicht gemessen (Gewicht auf die anderen verteilt): tracks_per_spot

## L1 Detektion

| Klasse | annotiert | erkannt | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Parking_90_besetzt | 125 | 123 | 98.4 % | 96.8 % | 0.976 |
| Parking_90_free | 267 | 292 | 89.4 % | 97.8 % | 0.934 |
| Parking_90_gesperrt | 55 | 30 | 86.7 % | 47.3 % | 0.612 |
| Parking_Parallel_Besetzt | 59 | 59 | 96.6 % | 96.6 % | 0.966 |
| Parking_Parallel_Frei | 107 | 99 | 100.0 % | 92.5 % | 0.961 |
| Parking_Parallel_Gesperrt | 85 | 85 | 100.0 % | 100.0 % | 1.000 |
| **alle** | | | 94.3 % | 93.0 % | Macro-F1 0.908 |

Zuordnung: Polygon-IoU >= 0.5 bei gleicher Art; falscher Status = Fehler beider Klassen.

## L2 Geometrie

| Metrik | Wert |
| --- | --- |
| Eckenfehler sichtbar, Median | 11.4 mm |
| Eckenfehler geschaetzt, Median | 19.2 mm |
| Ecken innerhalb 20 mm | 70.7 % |
| Ecken innerhalb 50 mm | 94.3 % |
| Mittelpunktfehler Median / P90 | 10.3 mm / 34.6 mm |
| Winkelfehler Median | 0.8 deg |
| Anteil zuverlaessiger Fits | 78.1 % |
| Lokalisiert (loose: 36 mm / 10 deg) | 85.7 % |
| Lokalisiert (strict: 18 mm / 5 deg) | 73.2 % |

## L3 System (Pipeline ueber jede Sequenz, Fahrzeug-KS)

| Metrik | Wert |
| --- | --- |
| Zielabdeckung (Bilder mit Ziel, wenn ein freier Platz annotiert ist) | 74.9 % |
| Fehlziele (Ziel auf besetztem/gesperrtem Platz) | 13 von 96 pruefbaren Zielbildern (13.5 %) |
| Zielwechsel je 100 Bilder | 7.1 |
| Zeit bis zum ersten Ziel | 6.3 s |

## L4 Laufzeit (Detektor + Pipeline, dieser Rechner)

Median 89.6 ms, p95 163.3 ms
