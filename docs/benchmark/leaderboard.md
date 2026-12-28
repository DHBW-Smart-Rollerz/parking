# Benchmark-Rangliste

Nur Laeufe derselben Benchmark-Version und desselben Messrechners sind direkt vergleichbar. Laeufe mit nicht bestandenem Gate stehen unten.

| Rang | Lauf | Score (95 %) | Bewertung | Gates | Macro-F1 | Mittelpunkt Median | Zielabdeckung | Fehlziele | p95-Latenz | Version | Datum |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | nuc_hailo8_1ch_lat_2026-12-28 | 73.7 (69-77) | brauchbar mit Schwaechen | ok | 0.939 | 10.1 mm | 78.1 % | 0 | 11.7 ms | 1 | 2026-12-28 |
| 2 | nuc_hailo8_2026-12-20 | 71.8 (67-75) | brauchbar mit Schwaechen | ok | 0.943 | 11.9 mm | 73.2 % | 0 | 20.8 ms | 1 | 2026-12-22 |
| 3 | nuc_openvino_2026-12-20 | 70.4 (66-74) | brauchbar mit Schwaechen | ok | 0.943 | 10.1 mm | 69.9 % | 0 | 29.0 ms | 1 | 2026-12-22 |
| 4 | yolo26n_800_baseline | 57.6 (50-63) | nicht gewertet | G1 Sicherheit, G2 Echtzeit, G3 Keine vergessene Klasse | 0.934 | 0.0 mm | 80.9 % | 19 | 169.9 ms | 1 | 2026-11-27 |
| 5 | dgx_yolo26n_alle_aug_seed1_2026-12-20 | 56.0 (51-60) | nicht gewertet | G1 Sicherheit, G2 Echtzeit, G3 Keine vergessene Klasse | 0.943 | 13.2 mm | 76.0 % | 11 | 152.1 ms | 1 | 2026-12-20 |
| 6 | dgx_yolo26n_mosaic1_degrees5 | 54.9 (49-59) | nicht gewertet | G1 Sicherheit, G2 Echtzeit, G3 Keine vergessene Klasse | 0.933 | 9.6 mm | 75.4 % | 11 | 186.1 ms | 1 | 2026-12-06 |
| 7 | dgx_yolo26n_alle_aug_degrees5_2026-12-20 | 54.6 (50-58) | nicht gewertet | G2 Echtzeit | 0.943 | 10.1 mm | 69.9 % | 0 | 169.3 ms | 1 | 2026-12-20 |
| 8 | dgx_yolo26n_alle_aug_seed0_2026-12-20 | 54.2 (48-58) | nicht gewertet | G1 Sicherheit, G2 Echtzeit, G3 Keine vergessene Klasse | 0.930 | 10.7 mm | 74.3 % | 2 | 107.0 ms | 1 | 2026-12-20 |
| 9 | dgx_yolo26n_ohne_noise_blur_2026-12-20 | 53.7 (47-58) | nicht gewertet | G2 Echtzeit, G3 Keine vergessene Klasse | 0.939 | 11.9 mm | 69.4 % | 0 | 117.0 ms | 1 | 2026-12-20 |
| 10 | dgx_yolo26n_mosaic1_gesperrt5 | 52.3 (42-58) | nicht gewertet | G1 Sicherheit, G2 Echtzeit, G3 Keine vergessene Klasse | 0.908 | 10.3 mm | 74.9 % | 13 | 163.3 ms | 1 | 2026-12-06 |
| 11 | dgx_yolo26n_mosaic1_seed1 | 51.7 (42-57) | nicht gewertet | G2 Echtzeit, G3 Keine vergessene Klasse | 0.907 | 11.7 mm | 73.2 % | 0 | 146.5 ms | 1 | 2026-12-06 |
| 12 | dgx_yolo26n_mosaic1_scale0.5 | 51.3 (41-57) | nicht gewertet | G1 Sicherheit, G2 Echtzeit, G3 Keine vergessene Klasse | 0.919 | 10.3 mm | 65.6 % | 1 | 173.1 ms | 1 | 2026-12-06 |
| 13 | dgx_yolo26n-pose_800_mosaic1_seed0 | 50.8 (43-56) | nicht gewertet | G1 Sicherheit, G2 Echtzeit, G3 Keine vergessene Klasse | 0.911 | 11.1 mm | 69.4 % | 13 | 143.4 ms | 1 | 2026-12-06 |
| 14 | dgx_yolo26n_mosaic1_seed2 | 50.2 (42-56) | nicht gewertet | G1 Sicherheit, G2 Echtzeit, G3 Keine vergessene Klasse | 0.871 | 16.7 mm | 83.1 % | 27 | 152.7 ms | 1 | 2026-12-06 |
| 15 | dgx_yolo26s_mosaic1_seed0 | 49.6 (40-55) | nicht gewertet | G1 Sicherheit, G2 Echtzeit, G3 Keine vergessene Klasse | 0.903 | 13.2 mm | 69.9 % | 16 | 295.3 ms | 1 | 2026-12-06 |
| 16 | dgx_yolo26n-pose_800_mosaic0.5_seed0 | 44.7 (38-50) | nicht gewertet | G1 Sicherheit, G2 Echtzeit, G3 Keine vergessene Klasse | 0.857 | 11.6 mm | 69.4 % | 12 | 225.6 ms | 1 | 2026-12-06 |
| 17 | old_vehicle_model | 44.5 (37-49) | nicht gewertet | G2 Echtzeit, G3 Keine vergessene Klasse | 0.866 | 19.9 mm | 76.0 % | 0 | 179.7 ms | 1 | 2026-12-06 |
