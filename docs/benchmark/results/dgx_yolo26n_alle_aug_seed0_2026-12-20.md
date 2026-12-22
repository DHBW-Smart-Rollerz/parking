# Benchmark: dgx_yolo26n_alle_aug_seed0_2026-12-20

**Score 54.2 (95 %-Intervall 48.4 bis 58.2): nicht gewertet**

| Steckbrief | |
| --- | --- |
| Datum | 2026-12-20T16:31:31+01:00 |
| Benchmark-Version | 1 |
| Modell | `/home/smartrollerz/smarty_workspace/src/parking/runs/dgx/yolo26n_alle_aug_seed0_2026-12-20/weights/best.pt` (SHA-256 32529b9a7e38) |
| Commit parking | 471281f+dirty |
| Testdaten | BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 (210 Bilder) |
| Messrechner | 11th Gen Intel(R) Core(TM) i5-1145G7 @ 2.60GHz |

## Gates

| Gate | Metrik | Grenze | Wert | Ergebnis |
| --- | --- | --- | --- | --- |
| G1 Sicherheit | wrong_target_rate | <= 0.0 | 0.020 | failed |
| G2 Echtzeit | latency_p95_ms | <= 100.0 | 106.968 | failed |
| G3 Keine vergessene Klasse | min_class_recall | >= 0.7 | 0.691 | failed |

## Score

| Metrik | Wert | schlecht -> gut | normiert | Gewicht |
| --- | --- | --- | --- | --- |
| macro_f1 | 0.930 | 0.7 -> 1.0 | 0.77 | 30 |
| center_error_median | 10.701 | 100 -> 0 | 0.89 | 10 |
| center_error_p90 | 28.692 | 300 -> 50 | 1.00 | 5 |
| yaw_error_median | 0.833 | 10 -> 0 | 0.92 | 5 |
| valid_fit_rate | 0.772 | 0.5 -> 1.0 | 0.54 | 5 |
| target_coverage | 0.743 | 0.5 -> 1.0 | 0.49 | 15 |
| time_to_first_target_s | 6.333 | 3.0 -> 0.5 | 0.00 | 5 |
| target_switches_per_100 | 6.190 | 5 -> 0 | 0.00 | 5 |
| latency_p95_ms | 106.968 | 100 -> 40 | 0.00 | 15 |

Nicht gemessen (Gewicht auf die anderen verteilt): tracks_per_spot

## L1 Detektion

| Klasse | annotiert | erkannt | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Parking_90_besetzt | 125 | 124 | 99.2 % | 98.4 % | 0.988 |
| Parking_90_free | 267 | 264 | 95.1 % | 94.0 % | 0.945 |
| Parking_90_gesperrt | 55 | 51 | 74.5 % | 69.1 % | 0.717 |
| Parking_Parallel_Besetzt | 59 | 56 | 100.0 % | 94.9 % | 0.974 |
| Parking_Parallel_Frei | 107 | 99 | 100.0 % | 92.5 % | 0.961 |
| Parking_Parallel_Gesperrt | 85 | 86 | 98.8 % | 100.0 % | 0.994 |
| **alle** | | | 95.9 % | 93.4 % | Macro-F1 0.930 |

Zuordnung: Polygon-IoU >= 0.5 bei gleicher Art; falscher Status = Fehler beider Klassen.

## L2 Geometrie

| Metrik | Wert |
| --- | --- |
| Eckenfehler sichtbar, Median | 10.8 mm |
| Eckenfehler geschaetzt, Median | 19.1 mm |
| Ecken innerhalb 20 mm | 69.3 % |
| Ecken innerhalb 50 mm | 94.6 % |
| Mittelpunktfehler Median / P90 | 10.7 mm / 28.7 mm |
| Winkelfehler Median | 0.8 deg |
| Anteil zuverlaessiger Fits | 77.2 % |
| Lokalisiert (loose: 36 mm / 10 deg) | 87.1 % |
| Lokalisiert (strict: 18 mm / 5 deg) | 76.0 % |

## L3 System (Pipeline ueber jede Sequenz, Fahrzeug-KS)

| Metrik | Wert |
| --- | --- |
| Zielabdeckung (Bilder mit Ziel, wenn ein freier Platz annotiert ist) | 74.3 % |
| Fehlziele (Ziel auf besetztem/gesperrtem Platz) | 2 von 101 pruefbaren Zielbildern (2.0 %) |
| Zielwechsel je 100 Bilder | 6.2 |
| Zeit bis zum ersten Ziel | 6.3 s |

## L4 Laufzeit (Detektor + Pipeline, dieser Rechner)

Median 76.9 ms, p95 107.0 ms
