# Hailo-8

The YOLO pose model can run on the Hailo-8 of the NUC. The chip runs the network up
to the 9 head convolutions (INT8). The rest of the YOLO26 pose head runs on the CPU
with NumPy (`parking/perception/hailo_network.py`): only the anchors whose best class
score is above the threshold are decoded, then class-aware NMS and scaling like
Ultralytics. On the FP32 outputs the detections equal the ONNX/OpenVINO model (all
frames of the test drive, `test/test_hailo_network.py`). `<model>_hailo_decode.onnx`
(the cut-off rest of the ONNX graph) must lie next to the HEF, only its metadata
(classes, keypoint shape, input size) is used. A `model_path` ending in `.hef`
selects this backend in `YoloParkingSpotModel`. The HEF input is uint8 NHWC with 3
(RGB) or 1 channel (gray, first convolution folded), the backend reads it from the
HEF and letterboxes the gray image directly.

Keypoint fusion (`keypoint_fusion_iou` in `config/model.yaml`, default 0.5): INT8
gives neighbouring anchors exactly the same score but corners several px apart, so
the NMS picks one of them at random. The corners of a detection are the mean of the
candidates of the same class overlapping it by more than the IoU, weighted with the
scores (emulated INT8 on the test drive):

| Variant (emulation) | Corner error visible | Centre error median / p90 | Located 18 mm / 5 deg | Min. class recall | Target coverage |
| --- | --- | --- | --- | --- | --- |
| INT8 | 21.9 mm | 12.0 / 37.1 mm | 69.7 % | 70.9 % | 76.5 % |
| INT8 + fusion 0.5 | 19.9 mm | 10.6 / 33.4 mm | 73.0 % | 70.9 % | 77.0 % |
| 16 bit keypoint branch | 11.8 mm | 10.2 / 33.3 mm | 72.5 % | 67.3 % | 61.2 % |
| 16 bit keypoint branch + fusion 0.5 | 11.0 mm | 9.9 / 33.9 mm | 74.3 % | 67.3 % | 64.5 % |
| FP32 (OpenVINO) | 10.1 mm | 10.1 / 35.3 mm | | 70.9 % | 69.9 % |

With fusion, plain INT8 reaches nearly the FP32 centre error (the rectangle fit
uses the known size of the spot, the corner error matters less) with better target
coverage than the 16 bit branch, and it is the cheaper network on the chip.

Latency per stage (chip, decoding, conversion, pipeline) on the NUC:

```bash
python3 src/parking/tools/profile_latency.py \
    src/parking/data/BEV_PARKING_calib_2026-10-28/BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 \
    --model src/parking/models/<model>.hef
```

Without Hailo, `--fake-chip src/parking/models/<model>.onnx` replaces the chip by the
cached FP32 outputs of the ONNX front part and shows the CPU time of the machine.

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
laptop CPU it takes about 40 minutes (optimization level 1). `--decode-only` writes
only the decoding model and needs no compiler, `--no-compile` stops after the
quantization, `--from-har` compiles an already quantized HAR.

### Keypoint precision

In plain INT8 the corners are twice as inaccurate as in FP32 (test drive, emulated
and measured on the NUC), detection is unchanged. 16 bit for the keypoint output
convolutions alone does not help, 16 bit for the whole keypoint branch
(`--kpt-16bit branch`, the default: 3 convolutions per scale) does:

| Variant (emulation) | Corner error visible | Corners < 20 mm | Centre error | Macro-F1 | Min. class recall |
| --- | --- | --- | --- | --- | --- |
| FP32 (OpenVINO, CPU) | 10.1 mm | 73 % | 10.1 mm | 0.943 | 70.9 % |
| INT8 (`<model>.hef`) | 22.1 mm | 42 % | 12.3 mm | 0.942 | 70.9 % |
| 16 bit keypoint outputs | 21.6 mm | 44 % | 11.8 mm | 0.941 | 72.7 % |
| 16 bit keypoint branch (`<model>_kpt16.hef`) | 11.8 mm | 70 % | 10.1 mm | 0.934 | 67.3 % |

The SNR the compiler prints for the keypoint outputs (about 15 dB) hardly changes
between these variants and is no guide here.

### Emulation without the chip

`tools/hailo/emulate_har.py` runs the bit-exact emulation of a quantized HAR on the
test drive and then `tools/benchmark.py` with these outputs (accuracy only), see its
docstring. The emulated INT8 model matches the NUC run (corner error 22.1 vs.
21.4 mm). One variant takes about 10 minutes instead of compiling and measuring on
the NUC.

## Run on the NUC

```bash
hailortcli benchmark src/parking/models/yolo_pose_parking_bev_2026-12-20_kpt16.hef  # network only
YOLO_AUTOINSTALL=false python3 src/parking/tools/benchmark.py \
    src/parking/data/BEV_PARKING_calib_2026-10-28/BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 \
    --model src/parking/models/yolo_pose_parking_bev_2026-12-20_kpt16.hef \
    --name nuc_hailo8_kpt16_2026-12-20
```

The benchmark needs `hailort` (Python package `hailo_platform`) in the same Python.
`test/test_hailo_network.py` checks the decoding without a chip: with the front part
of the ONNX model in place of the chip the detections equal the OpenVINO export.
