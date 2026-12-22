# Hailo-8

The YOLO pose model can run on the Hailo-8 of the NUC. The chip runs the network up
to the 9 head convolutions (INT8). The YOLO decoding runs on the CPU:
`<model>_hailo_decode.onnx` is the cut-off rest of the ONNX graph and runs with
OpenVINO. NMS and scaling are the ones of Ultralytics
(`parking/perception/hailo_network.py`). A `model_path` ending in `.hef` selects
this backend in `YoloParkingSpotModel`.

## Compile (laptop, x86)

The Hailo Dataflow Compiler (Hailo Developer Zone, login needed) must match HailoRT
on the NUC: DFC 3.33.0 for HailoRT 4.23.0. Install it in its own virtual
environment, not in the ROS Python, because it brings its own NumPy and TensorFlow:

```bash
python3 -m venv ~/hailo_dfc
~/hailo_dfc/bin/pip install hailo_dataflow_compiler-3.33.0-py3-none-linux_x86_64.whl \
    "typeguard<3" "opencv-python-headless<4.11" "numpy==1.26.4"
cd src/parking
PYTHONPATH= ~/hailo_dfc/bin/python3 tools/hailo/compile_hef.py \
    models/yolo_pose_parking_bev_2026-12-20.onnx \
    data/yolo/parking_bev_2026-12-20/images/val
```

This writes `models/<model>.hef` and `models/<model>_hailo_decode.onnx`. On the
laptop CPU it takes about 40 minutes (optimization level 1, 128 calibration images).
`--decode-only` writes only the decoding model and needs no compiler.

## Run on the NUC

```bash
hailortcli benchmark models/yolo_pose_parking_bev_2026-12-20.hef  # network only
YOLO_AUTOINSTALL=false python3 src/parking/tools/benchmark.py \
    src/parking/data/BEV_PARKING_calib_2026-10-28/BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 \
    --model src/parking/models/yolo_pose_parking_bev_2026-12-20.hef \
    --name nuc_hailo8_2026-12-20
```

The benchmark needs `hailort` (Python package `hailo_platform`) in the same Python.
`test/test_hailo_network.py` checks the decoding without a chip: with the front part
of the ONNX model in place of the chip the detections equal the OpenVINO export.
