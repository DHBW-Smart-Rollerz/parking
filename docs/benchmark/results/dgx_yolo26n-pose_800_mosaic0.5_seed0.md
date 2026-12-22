# Benchmark: dgx_yolo26n-pose_800_mosaic0.5_seed0

**Score 44.7 (95 %-Intervall 37.6 bis 50.2): nicht gewertet**

| Steckbrief | |
| --- | --- |
| Datum | 2026-12-06T09:53:23+01:00 |
| Benchmark-Version | 1 |
| Modell | `/home/smartrollerz/smarty_workspace/src/parking/runs/dgx/yolo26n-pose_800_mosaic0.5_seed0/weights/best.pt` (SHA-256 1c1c5a31e6c4) |
| Commit parking | 471281f+dirty |
| Testdaten | BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 (210 Bilder) |
| Messrechner | 11th Gen Intel(R) Core(TM) i5-1145G7 @ 2.60GHz |

## Gates

| Gate | Metrik | Grenze | Wert | Ergebnis |
| --- | --- | --- | --- | --- |
| G1 Sicherheit | wrong_target_rate | <= 0.0 | 0.124 | failed |
| G2 Echtzeit | latency_p95_ms | <= 100.0 | 225.572 | failed |
| G3 Keine vergessene Klasse | min_class_recall | >= 0.7 | 0.473 | failed |

## Score

| Metrik | Wert | schlecht -> gut | normiert | Gewicht |
| --- | --- | --- | --- | --- |
| macro_f1 | 0.857 | 0.7 -> 1.0 | 0.52 | 30 |
| center_error_median | 11.554 | 100 -> 0 | 0.88 | 10 |
| center_error_p90 | 44.299 | 300 -> 50 | 1.00 | 5 |
| yaw_error_median | 1.328 | 10 -> 0 | 0.87 | 5 |
| valid_fit_rate | 0.773 | 0.5 -> 1.0 | 0.55 | 5 |
| target_coverage | 0.694 | 0.5 -> 1.0 | 0.39 | 15 |
| time_to_first_target_s | 3.667 | 3.0 -> 0.5 | 0.00 | 5 |
| target_switches_per_100 | 7.143 | 5 -> 0 | 0.00 | 5 |
| latency_p95_ms | 225.572 | 100 -> 40 | 0.00 | 15 |

Nicht gemessen (Gewicht auf die anderen verteilt): tracks_per_spot

## L1 Detektion

| Klasse | annotiert | erkannt | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Parking_90_besetzt | 125 | 138 | 84.8 % | 93.6 % | 0.890 |
| Parking_90_free | 267 | 286 | 88.1 % | 94.4 % | 0.911 |
| Parking_90_gesperrt | 55 | 74 | 35.1 % | 47.3 % | 0.403 |
| Parking_Parallel_Besetzt | 59 | 57 | 100.0 % | 96.6 % | 0.983 |
| Parking_Parallel_Frei | 107 | 104 | 100.0 % | 97.2 % | 0.986 |
| Parking_Parallel_Gesperrt | 85 | 90 | 94.4 % | 100.0 % | 0.971 |
| **alle** | | | 85.6 % | 91.8 % | Macro-F1 0.857 |

Zuordnung: Polygon-IoU >= 0.5 bei gleicher Art; falscher Status = Fehler beider Klassen.

## L2 Geometrie

| Metrik | Wert |
| --- | --- |
| Eckenfehler sichtbar, Median | 13.0 mm |
| Eckenfehler geschaetzt, Median | 19.6 mm |
| Ecken innerhalb 20 mm | 65.8 % |
| Ecken innerhalb 50 mm | 93.4 % |
| Mittelpunktfehler Median / P90 | 11.6 mm / 44.3 mm |
| Winkelfehler Median | 1.3 deg |
| Anteil zuverlaessiger Fits | 77.3 % |
| Lokalisiert (loose: 36 mm / 10 deg) | 82.6 % |
| Lokalisiert (strict: 18 mm / 5 deg) | 72.5 % |

## L3 System (Pipeline ueber jede Sequenz, Fahrzeug-KS)

| Metrik | Wert |
| --- | --- |
| Zielabdeckung (Bilder mit Ziel, wenn ein freier Platz annotiert ist) | 69.4 % |
| Fehlziele (Ziel auf besetztem/gesperrtem Platz) | 12 von 97 pruefbaren Zielbildern (12.4 %) |
| Zielwechsel je 100 Bilder | 7.1 |
| Zeit bis zum ersten Ziel | 3.7 s |

## L4 Laufzeit (Detektor + Pipeline, dieser Rechner)

Median 89.0 ms, p95 225.6 ms
