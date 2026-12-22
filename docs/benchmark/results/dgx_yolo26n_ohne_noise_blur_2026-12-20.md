# Benchmark: dgx_yolo26n_ohne_noise_blur_2026-12-20

**Score 53.7 (95 %-Intervall 47.5 bis 57.7): nicht gewertet**

| Steckbrief | |
| --- | --- |
| Datum | 2026-12-20T16:30:54+01:00 |
| Benchmark-Version | 1 |
| Modell | `/home/smartrollerz/smarty_workspace/src/parking/runs/dgx/yolo26n_ohne_noise_blur_2026-12-20/weights/best.pt` (SHA-256 f98f42f0b175) |
| Commit parking | 471281f+dirty |
| Testdaten | BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 (210 Bilder) |
| Messrechner | 11th Gen Intel(R) Core(TM) i5-1145G7 @ 2.60GHz |

## Gates

| Gate | Metrik | Grenze | Wert | Ergebnis |
| --- | --- | --- | --- | --- |
| G1 Sicherheit | wrong_target_rate | <= 0.0 | 0.000 | passed |
| G2 Echtzeit | latency_p95_ms | <= 100.0 | 116.971 | failed |
| G3 Keine vergessene Klasse | min_class_recall | >= 0.7 | 0.618 | failed |

## Score

| Metrik | Wert | schlecht -> gut | normiert | Gewicht |
| --- | --- | --- | --- | --- |
| macro_f1 | 0.939 | 0.7 -> 1.0 | 0.80 | 30 |
| center_error_median | 11.931 | 100 -> 0 | 0.88 | 10 |
| center_error_p90 | 29.598 | 300 -> 50 | 1.00 | 5 |
| yaw_error_median | 0.843 | 10 -> 0 | 0.92 | 5 |
| valid_fit_rate | 0.786 | 0.5 -> 1.0 | 0.57 | 5 |
| target_coverage | 0.694 | 0.5 -> 1.0 | 0.39 | 15 |
| time_to_first_target_s | 6.333 | 3.0 -> 0.5 | 0.00 | 5 |
| target_switches_per_100 | 6.667 | 5 -> 0 | 0.00 | 5 |
| latency_p95_ms | 116.971 | 100 -> 40 | 0.00 | 15 |

Nicht gemessen (Gewicht auf die anderen verteilt): tracks_per_spot

## L1 Detektion

| Klasse | annotiert | erkannt | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Parking_90_besetzt | 125 | 126 | 98.4 % | 99.2 % | 0.988 |
| Parking_90_free | 267 | 251 | 98.8 % | 92.9 % | 0.958 |
| Parking_90_gesperrt | 55 | 36 | 94.4 % | 61.8 % | 0.747 |
| Parking_Parallel_Besetzt | 59 | 55 | 100.0 % | 93.2 % | 0.965 |
| Parking_Parallel_Frei | 107 | 107 | 99.1 % | 99.1 % | 0.991 |
| Parking_Parallel_Gesperrt | 85 | 85 | 98.8 % | 98.8 % | 0.988 |
| **alle** | | | 98.6 % | 93.3 % | Macro-F1 0.939 |

Zuordnung: Polygon-IoU >= 0.5 bei gleicher Art; falscher Status = Fehler beider Klassen.

## L2 Geometrie

| Metrik | Wert |
| --- | --- |
| Eckenfehler sichtbar, Median | 10.8 mm |
| Eckenfehler geschaetzt, Median | 20.6 mm |
| Ecken innerhalb 20 mm | 69.1 % |
| Ecken innerhalb 50 mm | 93.0 % |
| Mittelpunktfehler Median / P90 | 11.9 mm / 29.6 mm |
| Winkelfehler Median | 0.8 deg |
| Anteil zuverlaessiger Fits | 78.6 % |
| Lokalisiert (loose: 36 mm / 10 deg) | 87.0 % |
| Lokalisiert (strict: 18 mm / 5 deg) | 72.0 % |

## L3 System (Pipeline ueber jede Sequenz, Fahrzeug-KS)

| Metrik | Wert |
| --- | --- |
| Zielabdeckung (Bilder mit Ziel, wenn ein freier Platz annotiert ist) | 69.4 % |
| Fehlziele (Ziel auf besetztem/gesperrtem Platz) | 0 von 96 pruefbaren Zielbildern (0.0 %) |
| Zielwechsel je 100 Bilder | 6.7 |
| Zeit bis zum ersten Ziel | 6.3 s |

## L4 Laufzeit (Detektor + Pipeline, dieser Rechner)

Median 82.3 ms, p95 117.0 ms
