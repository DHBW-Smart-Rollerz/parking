# Evaluation of the parking spot detection

- Model: `models/yolo_pose_parking_bev.pt`
- Test set: BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 (210 images)
- Matching: centers within 300 mm

## Detection

| Class | Annotated | Detected | Found | Recall | Precision |
|---|---|---|---|---|---|
| Parking_90_besetzt | 125 | 120 | 100.0 % | 96.0 % | 100.0 % |
| Parking_90_free | 267 | 300 | 100.0 % | 100.0 % | 89.0 % |
| Parking_90_gesperrt | 55 | 43 | 98.2 % | 61.8 % | 79.1 % |
| Parking_Parallel_Besetzt | 59 | 60 | 100.0 % | 100.0 % | 98.3 % |
| Parking_Parallel_Frei | 107 | 107 | 100.0 % | 100.0 % | 100.0 % |
| Parking_Parallel_Gesperrt | 85 | 85 | 100.0 % | 100.0 % | 100.0 % |
| all | 698 | 715 | 99.9 % | 96.3 % | 94.0 % |

Found: matched with any class. Recall and precision: with the correct class.

| Annotation | Spots | Found | Recall |
|---|---|---|---|
| full visible | 158 | 100.0 % | 100.0 % |
| partial visible | 540 | 99.8 % | 95.2 % |

## Corner error

| Annotated corner | n | Mean mm | Median mm | P90 mm | Median px | Unchanged |
|---|---|---|---|---|---|---|
| visible | 1828 | 4.0 | 0.0 | 0.0 | 0.0 | 91.7 % |
| estimated | 319 | 10.1 | 0.0 | 35.1 | 0.0 | 82.1 % |

Unchanged: error < 0.5 px. If the test set was pre-annotated with the evaluated model, these corners were accepted without correction and the error is optimistic.

## Rectangle fit

| Kind | Valid detections | Valid annotations | Center error mm (n, mean, median, P90) | Yaw error deg (n, mean, median, P90) |
|---|---|---|---|---|
| parallel | 46.8 % | 53.8 % | 113, 4.5, 1.6, 12.5 | 113, 0.1, 0.0, 0.2 |
| perpendicular | 77.8 % | 75.8 % | 330, 129.8, 0.0, 514.0 | 330, 18.2, 0.0, 87.8 |

Reasons for invalid detections:

- perpendicular: wrong size: 75
- parallel: not rectangular: 65
- parallel: cut off: 57
- perpendicular: not rectangular: 22
- parallel: wrong size: 12
- perpendicular: cut off: 6

## Confusion matrix

| Annotated \ Detected | Parking_90_besetzt | Parking_90_free | Parking_90_gesperrt | Parking_Parallel_Besetzt | Parking_Parallel_Frei | Parking_Parallel_Gesperrt | (missed) |
|---|---|---|---|---|---|---|---|
| Parking_90_besetzt | 120 | 4 | 1 |  |  |  |  |
| Parking_90_free |  | 267 |  |  |  |  |  |
| Parking_90_gesperrt |  | 20 | 34 |  |  |  | 1 |
| Parking_Parallel_Besetzt |  |  |  | 59 |  |  |  |
| Parking_Parallel_Frei |  |  |  |  | 107 |  |  |
| Parking_Parallel_Gesperrt |  |  |  |  |  | 85 |  |
| (false detection) |  | 9 | 8 | 1 |  |  |  |

## Ultralytics mAP

- box_mAP50: 0.943
- box_mAP50-95: 0.804
- pose_mAP50: 0.939
- pose_mAP50-95: 0.936

