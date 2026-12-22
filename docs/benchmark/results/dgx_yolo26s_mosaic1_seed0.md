# Benchmark: dgx_yolo26s_mosaic1_seed0

**Score 49.6 (95 %-Intervall 40.0 bis 54.6): nicht gewertet**

| Steckbrief | |
| --- | --- |
| Datum | 2026-12-06T11:38:56+01:00 |
| Benchmark-Version | 1 |
| Modell | `/home/smartrollerz/smarty_workspace/src/parking/runs/dgx/yolo26s_mosaic1_seed0/weights/best.pt` (SHA-256 4d09dcd1f963) |
| Commit parking | 471281f+dirty |
| Testdaten | BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 (210 Bilder) |
| Messrechner | 11th Gen Intel(R) Core(TM) i5-1145G7 @ 2.60GHz |

## Gates

| Gate | Metrik | Grenze | Wert | Ergebnis |
| --- | --- | --- | --- | --- |
| G1 Sicherheit | wrong_target_rate | <= 0.0 | 0.167 | failed |
| G2 Echtzeit | latency_p95_ms | <= 100.0 | 295.309 | failed |
| G3 Keine vergessene Klasse | min_class_recall | >= 0.7 | 0.473 | failed |

## Score

| Metrik | Wert | schlecht -> gut | normiert | Gewicht |
| --- | --- | --- | --- | --- |
| macro_f1 | 0.903 | 0.7 -> 1.0 | 0.68 | 30 |
| center_error_median | 13.179 | 100 -> 0 | 0.87 | 10 |
| center_error_p90 | 54.290 | 300 -> 50 | 0.98 | 5 |
| yaw_error_median | 1.064 | 10 -> 0 | 0.89 | 5 |
| valid_fit_rate | 0.775 | 0.5 -> 1.0 | 0.55 | 5 |
| target_coverage | 0.699 | 0.5 -> 1.0 | 0.40 | 15 |
| time_to_first_target_s | 3.667 | 3.0 -> 0.5 | 0.00 | 5 |
| target_switches_per_100 | 6.190 | 5 -> 0 | 0.00 | 5 |
| latency_p95_ms | 295.309 | 100 -> 40 | 0.00 | 15 |

Nicht gemessen (Gewicht auf die anderen verteilt): tracks_per_spot

## L1 Detektion

| Klasse | annotiert | erkannt | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Parking_90_besetzt | 125 | 121 | 100.0 % | 96.8 % | 0.984 |
| Parking_90_free | 267 | 296 | 88.5 % | 98.1 % | 0.931 |
| Parking_90_gesperrt | 55 | 37 | 70.3 % | 47.3 % | 0.565 |
| Parking_Parallel_Besetzt | 59 | 57 | 98.2 % | 94.9 % | 0.966 |
| Parking_Parallel_Frei | 107 | 105 | 98.1 % | 96.3 % | 0.972 |
| Parking_Parallel_Gesperrt | 85 | 85 | 100.0 % | 100.0 % | 1.000 |
| **alle** | | | 93.2 % | 93.6 % | Macro-F1 0.903 |

Zuordnung: Polygon-IoU >= 0.5 bei gleicher Art; falscher Status = Fehler beider Klassen.

## L2 Geometrie

| Metrik | Wert |
| --- | --- |
| Eckenfehler sichtbar, Median | 11.9 mm |
| Eckenfehler geschaetzt, Median | 19.0 mm |
| Ecken innerhalb 20 mm | 66.6 % |
| Ecken innerhalb 50 mm | 92.4 % |
| Mittelpunktfehler Median / P90 | 13.2 mm / 54.3 mm |
| Winkelfehler Median | 1.1 deg |
| Anteil zuverlaessiger Fits | 77.5 % |
| Lokalisiert (loose: 36 mm / 10 deg) | 77.7 % |
| Lokalisiert (strict: 18 mm / 5 deg) | 61.8 % |

## L3 System (Pipeline ueber jede Sequenz, Fahrzeug-KS)

| Metrik | Wert |
| --- | --- |
| Zielabdeckung (Bilder mit Ziel, wenn ein freier Platz annotiert ist) | 69.9 % |
| Fehlziele (Ziel auf besetztem/gesperrtem Platz) | 16 von 96 pruefbaren Zielbildern (16.7 %) |
| Zielwechsel je 100 Bilder | 6.2 |
| Zeit bis zum ersten Ziel | 3.7 s |

## L4 Laufzeit (Detektor + Pipeline, dieser Rechner)

Median 214.7 ms, p95 295.3 ms
