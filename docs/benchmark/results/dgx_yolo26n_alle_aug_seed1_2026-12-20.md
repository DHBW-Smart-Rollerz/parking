# Benchmark: dgx_yolo26n_alle_aug_seed1_2026-12-20

**Score 56.0 (95 %-Intervall 50.6 bis 59.6): nicht gewertet**

| Steckbrief | |
| --- | --- |
| Datum | 2026-12-20T16:32:02+01:00 |
| Benchmark-Version | 1 |
| Modell | `/home/smartrollerz/smarty_workspace/src/parking/runs/dgx/yolo26n_alle_aug_seed1_2026-12-20/weights/best.pt` (SHA-256 37bb47d8e615) |
| Commit parking | 471281f+dirty |
| Testdaten | BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 (210 Bilder) |
| Messrechner | 11th Gen Intel(R) Core(TM) i5-1145G7 @ 2.60GHz |

## Gates

| Gate | Metrik | Grenze | Wert | Ergebnis |
| --- | --- | --- | --- | --- |
| G1 Sicherheit | wrong_target_rate | <= 0.0 | 0.110 | failed |
| G2 Echtzeit | latency_p95_ms | <= 100.0 | 152.110 | failed |
| G3 Keine vergessene Klasse | min_class_recall | >= 0.7 | 0.673 | failed |

## Score

| Metrik | Wert | schlecht -> gut | normiert | Gewicht |
| --- | --- | --- | --- | --- |
| macro_f1 | 0.943 | 0.7 -> 1.0 | 0.81 | 30 |
| center_error_median | 13.240 | 100 -> 0 | 0.87 | 10 |
| center_error_p90 | 38.591 | 300 -> 50 | 1.00 | 5 |
| yaw_error_median | 0.854 | 10 -> 0 | 0.91 | 5 |
| valid_fit_rate | 0.780 | 0.5 -> 1.0 | 0.56 | 5 |
| target_coverage | 0.760 | 0.5 -> 1.0 | 0.52 | 15 |
| time_to_first_target_s | 6.333 | 3.0 -> 0.5 | 0.00 | 5 |
| target_switches_per_100 | 7.143 | 5 -> 0 | 0.00 | 5 |
| latency_p95_ms | 152.110 | 100 -> 40 | 0.00 | 15 |

Nicht gemessen (Gewicht auf die anderen verteilt): tracks_per_spot

## L1 Detektion

| Klasse | annotiert | erkannt | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Parking_90_besetzt | 125 | 124 | 100.0 % | 99.2 % | 0.996 |
| Parking_90_free | 267 | 279 | 93.2 % | 97.4 % | 0.952 |
| Parking_90_gesperrt | 55 | 42 | 88.1 % | 67.3 % | 0.763 |
| Parking_Parallel_Besetzt | 59 | 56 | 100.0 % | 94.9 % | 0.974 |
| Parking_Parallel_Frei | 107 | 103 | 100.0 % | 96.3 % | 0.981 |
| Parking_Parallel_Gesperrt | 85 | 86 | 98.8 % | 100.0 % | 0.994 |
| **alle** | | | 96.4 % | 95.3 % | Macro-F1 0.943 |

Zuordnung: Polygon-IoU >= 0.5 bei gleicher Art; falscher Status = Fehler beider Klassen.

## L2 Geometrie

| Metrik | Wert |
| --- | --- |
| Eckenfehler sichtbar, Median | 10.4 mm |
| Eckenfehler geschaetzt, Median | 19.3 mm |
| Ecken innerhalb 20 mm | 69.9 % |
| Ecken innerhalb 50 mm | 93.2 % |
| Mittelpunktfehler Median / P90 | 13.2 mm / 38.6 mm |
| Winkelfehler Median | 0.9 deg |
| Anteil zuverlaessiger Fits | 78.0 % |
| Lokalisiert (loose: 36 mm / 10 deg) | 83.5 % |
| Lokalisiert (strict: 18 mm / 5 deg) | 64.1 % |

## L3 System (Pipeline ueber jede Sequenz, Fahrzeug-KS)

| Metrik | Wert |
| --- | --- |
| Zielabdeckung (Bilder mit Ziel, wenn ein freier Platz annotiert ist) | 76.0 % |
| Fehlziele (Ziel auf besetztem/gesperrtem Platz) | 11 von 100 pruefbaren Zielbildern (11.0 %) |
| Zielwechsel je 100 Bilder | 7.1 |
| Zeit bis zum ersten Ziel | 6.3 s |

## L4 Laufzeit (Detektor + Pipeline, dieser Rechner)

Median 93.1 ms, p95 152.1 ms
