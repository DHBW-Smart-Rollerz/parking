"""Calibrates the camera of the Gazebo simulation like the real camera.

The calibration of camera_preprocessing (config/calib.bin) belongs to the real camera.
The camera of the simulation has another lens (wide angle, orthographic) and another
mounting, so the bird's eye view and the conversion px <-> mm would be wrong. This
tool renders the chessboards of the real calibration procedure in the running
simulation and calibrates with the Calibration class of camera_preprocessing:

1. Distortion: from the known lens model of Gazebo (see lens_model), validated on a
   chessboard with 6x6 inner corners in many poses in front of the camera (images
   in <work>/distortion).
2. Extrinsic and bird's eye view: a chessboard with 8x6 inner corners flat on the
   ground at the same positions as on the real vehicle
   (<work>/position.png). The vehicle frame of the simulation is the
   model frame of smarty (origin on the ground, the rear axle is at x = -115 mm).

The camera of the simulation must not render the own car (visibility_mask in
model.sdf of the simulation), otherwise the hood hides the board.

Results: <output>/camera_config_sim.yaml (config of camera_preprocessing with the
position of the board) and <output>/calib_sim.bin.

Usage (simulation running, e.g. ros2 launch simulation simulation.launch.py
gui:=false rviz:=false):
    python3 src/parking/tools/calibrate_sim_camera.py [--output src/parking/config/sim]
"""

from __future__ import annotations

import argparse
import copy
import shutil
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import rclpy
import rclpy.node
import yaml
from cv_bridge import CvBridge
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image

if TYPE_CHECKING:
    from collections.abc import Iterator

PACKAGE_DIR = Path(__file__).resolve().parents[1]
WORLD = "smartrollerz"
BOARD_NAME = "calibration_board"
SQUARE = 0.05  # m, as the real boards (config.yaml of camera_preprocessing)
MARGIN = 0.05  # m, white border around the squares
DISTORTION_BOARD = (6, 6)  # Inner corners
POSITION_BOARD = (8, 6)  # Inner corners: 8 across (y), 6 in driving direction (x)
POSITION_BOARD_NEAR_X = 0.37  # m, nearest row of inner corners (as on the real car)
CAMERA = np.array([-0.090, 0.0, 0.250])  # Camera in the model frame (model.sdf)
CAMERA_PITCH = 0.436332  # rad, downwards (model.sdf)
SETTLE_TIME = 1.0  # s after moving the board until the image is taken
IMAGE_SIZE = (2064, 1544)  # Simulated camera (model.sdf)
HORIZONTAL_FOV = 1.858  # rad (model.sdf)
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=PACKAGE_DIR / "config" / "sim")
    parser.add_argument(
        "--work",
        type=Path,
        default=Path.home() / ".cache" / "parking" / "sim_calibration",
        help="Directory of the rendered images",
    )
    parser.add_argument("--topic", default="/camera/image/raw")
    parser.add_argument("--camera-config", type=Path, default=None)
    args = parser.parse_args()

    work = args.work
    distortion_dir = work / "distortion"
    distortion_dir.mkdir(parents=True, exist_ok=True)
    for old in distortion_dir.glob("*.png"):
        old.unlink()

    rclpy.init()
    grabber = ImageGrabber(args.topic)
    try:
        set_pose("smarty", np.zeros(3), Rotation.identity())

        # 1. Distortion: board in many poses in front of the camera. A new board is
        # spawned for every pose (moved static models are not always re-rendered).
        model = write_board(work, "distortion_board", DISTORTION_BOARD)
        found = 0
        for index, (position, rotation) in enumerate(distortion_poses()):
            name = f"{BOARD_NAME}_{index}"
            spawn(model, name, position, rotation)
            image = grabber.grab()
            remove(name)
            ok, _ = cv2.findChessboardCorners(image, DISTORTION_BOARD)
            if ok:
                cv2.imwrite(str(distortion_dir / f"board_{index:03d}.png"), image)
                found += 1
        print(f"Distortion: chessboard found in {found} images")

        # 2. Position: board flat on the ground in front of the vehicle, the 8 corner
        # columns along y (board x axis turned by 90 deg)
        model = write_board(work, "position_board", POSITION_BOARD)
        center_x = POSITION_BOARD_NEAR_X + (POSITION_BOARD[1] - 1) * SQUARE / 2
        spawn(
            model,
            BOARD_NAME,
            np.array([center_x, 0.0, 0.002]),
            Rotation.from_euler("z", 90, degrees=True),
        )
        position_image = grabber.grab()
        remove(BOARD_NAME)
        cv2.imwrite(str(work / "position.png"), position_image)
    finally:
        grabber.destroy_node()
        rclpy.shutdown()

    config_path = write_camera_config(args.output, args.camera_config)
    calibrate(args.output / "calib_sim.bin", config_path, distortion_dir, work)


class ImageGrabber(rclpy.node.Node):
    """Takes images of the simulated camera."""

    def __init__(self, topic: str):
        super().__init__("sim_camera_calibration")
        self.bridge = CvBridge()
        self.image: np.ndarray | None = None
        self.stamp = 0.0
        self.create_subscription(Image, topic, self._callback, 1)

    def _callback(self, msg: Image) -> None:
        self.image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="mono8")
        self.stamp = time.monotonic()

    def grab(self) -> np.ndarray:
        """Return the first image received at least SETTLE_TIME from now."""
        start = time.monotonic() + SETTLE_TIME
        while self.image is None or self.stamp < start:
            rclpy.spin_once(self, timeout_sec=0.1)
        return self.image.copy()


def distortion_poses() -> Iterator[tuple[np.ndarray, Rotation]]:
    """Yield poses (position, rotation) of the board in the model frame.

    The board covers the whole field of view, especially the ground in front of and
    beside the vehicle (the lower image half, used by the bird's eye view) and the
    borders, where the distortion is largest:

    - Boards lying on the ground, tilted towards the camera.
    - Upright boards facing the camera.

    A board that would reach into the ground is lifted.
    """
    rng = np.random.default_rng(0)
    candidates = []
    for x in (0.3, 0.5, 0.75, 1.05):
        for y in np.linspace(-0.25 - 0.7 * x, 0.25 + 0.7 * x, 5):
            # Lying, tilted up towards the camera by 20 to 50 deg
            towards = np.arctan2(y - CAMERA[1], x - CAMERA[0])
            rotation = Rotation.from_euler(
                "zyx",
                [
                    towards + rng.uniform(-0.4, 0.4),
                    -rng.uniform(0.35, 0.9),
                    rng.uniform(-0.3, 0.3),
                ],
            )
            candidates.append((np.array([x, y, 0.0]), rotation))
    optical = Rotation.from_euler("y", CAMERA_PITCH)
    for distance in (0.6, 0.9):
        for azimuth in np.radians([-35, -15, 0, 15, 35]):
            for elevation in np.radians([-15, 5]):
                direction = optical.apply(
                    [
                        np.cos(elevation) * np.cos(azimuth),
                        np.cos(elevation) * np.sin(azimuth),
                        np.sin(elevation),
                    ]
                )
                # Plane normal (z) towards the camera, then tilted
                facing = Rotation.align_vectors([-direction], [[0, 0, 1]])[0]
                tilt = Rotation.from_euler("xyz", rng.uniform(-25, 25, 3), degrees=True)
                candidates.append((CAMERA + distance * direction, facing * tilt))
    for position, rotation in candidates:
        corners = rotation.apply(board_outline(DISTORTION_BOARD)) + position
        lifted = position + np.array([0, 0, max(0.0, 0.01 - corners[:, 2].min())])
        yield lifted, rotation


def board_outline(board: tuple[int, int]) -> np.ndarray:
    """Return the outer corners of a board in its own frame (plane z = 0)."""
    half_x = (board[0] + 1) * SQUARE / 2 + MARGIN
    half_y = (board[1] + 1) * SQUARE / 2 + MARGIN
    return np.array(
        [
            [half_x, half_y, 0],
            [-half_x, half_y, 0],
            [-half_x, -half_y, 0],
            [half_x, -half_y, 0],
        ]
    )


def write_board(directory: Path, name: str, board: tuple[int, int]) -> Path:
    """Write the SDF of a chessboard with the given inner corners.

    The board is built from geometry: a white plate with thin black boxes as dark
    squares (textured planes are not rendered reliably by the headless camera, a
    single channel texture even becomes transparent). The x axis of the board runs
    along board[0].

    Returns:
        Path of the model SDF.
    """
    squares_x, squares_y = board[0] + 1, board[1] + 1
    size_x = squares_x * SQUARE + 2 * MARGIN
    size_y = squares_y * SQUARE + 2 * MARGIN
    thickness = 0.002
    white = "<ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse>"
    black = "<ambient>0 0 0 1</ambient><diffuse>0 0 0 1</diffuse>"
    visuals = [_box_visual("plate", (0, 0, 0), (size_x, size_y, thickness), white)]
    for row in range(squares_y):
        for column in range(squares_x):
            if (row + column) % 2 == 0:
                x = (column - (squares_x - 1) / 2) * SQUARE
                y = ((squares_y - 1) / 2 - row) * SQUARE
                visuals.append(
                    _box_visual(
                        f"square_{row}_{column}",
                        (x, y, thickness),
                        (SQUARE, SQUARE, thickness),
                        black,
                    )
                )
    sdf = f"""<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{name}">
    <static>true</static>
    <link name="link">
{"".join(visuals)}    </link>
  </model>
</sdf>
"""
    model_path = directory / f"{name}.sdf"
    model_path.write_text(sdf)
    return model_path


def _box_visual(name: str, position: tuple, size: tuple, material: str) -> str:
    """Return the SDF of a box visual (the board's top side is at z = 0)."""
    x, y, z = position
    sx, sy, sz = size
    return f"""      <visual name="{name}">
        <pose>{x} {y} {z - sz / 2} 0 0 0</pose>
        <geometry><box><size>{sx} {sy} {sz}</size></box></geometry>
        <material>{material}<specular>0 0 0 1</specular></material>
        <cast_shadows>false</cast_shadows>
      </visual>
"""


def gz_service(service: str, request_type: str, request: str) -> None:
    """Call a service of the Gazebo world."""
    subprocess.run(  # noqa: S603 (fixed arguments)
        [
            shutil.which("gz") or "gz",
            "service",
            "-s",
            f"/world/{WORLD}/{service}",
            "--reqtype",
            request_type,
            "--reptype",
            "gz.msgs.Boolean",
            "--timeout",
            "5000",
            "--req",
            request,
        ],
        check=True,
        capture_output=True,
    )


def pose_request(position: np.ndarray, rotation: Rotation) -> str:
    x, y, z = position
    qx, qy, qz, qw = rotation.as_quat()
    return (
        f"position: {{x: {x}, y: {y}, z: {z}}}, "
        f"orientation: {{x: {qx}, y: {qy}, z: {qz}, w: {qw}}}"
    )


def spawn(model: Path, name: str, position: np.ndarray, rotation: Rotation) -> None:
    gz_service(
        "create",
        "gz.msgs.EntityFactory",
        f'sdf_filename: "{model.resolve()}", name: "{name}", '
        f"pose: {{{pose_request(position, rotation)}}}",
    )


def remove(name: str) -> None:
    gz_service("remove", "gz.msgs.Entity", f'name: "{name}", type: MODEL')


def set_pose(name: str, position: np.ndarray, rotation: Rotation) -> None:
    gz_service(
        "set_pose",
        "gz.msgs.Pose",
        f'name: "{name}", ' + pose_request(position, rotation),
    )


def write_camera_config(output: Path, source: Path | None) -> Path:
    """Write the config of camera_preprocessing with the board position of the sim."""
    from camera_preprocessing.transformation.calibration import (  # noqa: PLC0415
        DEFAULT_CONFIG_PATH,
    )

    with Path(source or DEFAULT_CONFIG_PATH).open() as file:
        config = yaml.safe_load(file)
    config = copy.deepcopy(config)
    columns, rows = POSITION_BOARD
    # Same order as on the real vehicle: far row first, each row from left to right
    config["position_board"]["world_points"] = [
        [
            round(POSITION_BOARD_NEAR_X + (rows - 1 - row) * SQUARE, 4),
            round((columns - 1) * SQUARE / 2 - column * SQUARE, 4),
            0,
        ]
        for row in range(rows)
        for column in range(columns)
    ]
    config["recalibrate"] = False
    path = output / "camera_config_sim.yaml"
    with path.open("w") as file:
        file.write(
            "# Config of camera_preprocessing for the camera of the simulation,\n"
        )
        file.write("# written by tools/calibrate_sim_camera.py\n")
        yaml.safe_dump(config, file, default_flow_style=None, sort_keys=False)
    return path


def lens_model(target_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Camera matrix and distortion of the simulated lens for the target size.

    The wide angle camera of Gazebo (lens type orthographic, scale_to_hfov) maps the
    angle theta to the optical axis to the radius r = f * sin(theta), with f such that
    the horizontal field of view fills the image width. The standard model of OpenCV
    (5 coefficients) can not represent this lens (the calibration with chessboards
    had an error of 5 px), the rational model (k1..k6) represents
    r_d / r_u = sin(theta) / tan(theta) up to 70 deg with an error < 0.01 px.

    Returns:
        Camera matrix of the downscaled image and the 8 distortion coefficients.
    """
    width, height = IMAGE_SIZE
    focal = (width / 2) / np.sin(HORIZONTAL_FOV / 2)
    theta = np.radians(np.linspace(0.5, 70, 400))
    r_u, r_d = np.tan(theta), np.sin(theta)
    x = r_u**2
    # r_d * (1 + k4 x + k5 x^2 + k6 x^3) = r_u * (1 + k1 x + k2 x^2 + k3 x^3)
    system = np.stack(
        [r_u * x, r_u * x**2, r_u * x**3, -r_d * x, -r_d * x**2, -r_d * x**3], axis=1
    )
    k = np.linalg.lstsq(system, r_d - r_u, rcond=None)[0]
    distortion = np.array([[k[0], k[1], 0, 0, k[2], k[3], k[4], k[5]]])
    scale_x, scale_y = target_size[0] / width, target_size[1] / height
    camera_matrix = np.array(
        [
            [focal * scale_x, 0, width / 2 * scale_x - 0.5],
            [0, focal * scale_y, height / 2 * scale_y - 0.5],
            [0, 0, 1],
        ]
    )
    return camera_matrix, distortion


def validate_lens(
    distortion_dir: Path,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    target_size: tuple[int, int],
) -> float:
    """Return the RMS reprojection error (px) of the lens model on the board images."""
    board = np.zeros((DISTORTION_BOARD[0] * DISTORTION_BOARD[1], 3))
    board[:, :2] = np.mgrid[0 : DISTORTION_BOARD[0], 0 : DISTORTION_BOARD[1]].T.reshape(
        -1, 2
    )
    errors = []
    for path in sorted(distortion_dir.glob("*.png")):
        image = cv2.resize(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), target_size)
        ok, corners = cv2.findChessboardCorners(image, DISTORTION_BOARD)
        if not ok:
            continue
        corners = cv2.cornerSubPix(image, corners, (5, 5), (-1, -1), SUBPIX_CRITERIA)
        _, rotation, translation = cv2.solvePnP(
            board * SQUARE, corners, camera_matrix, distortion
        )
        projected, _ = cv2.projectPoints(
            board * SQUARE, rotation, translation, camera_matrix, distortion
        )
        errors.append(np.mean(np.sum((projected - corners) ** 2, axis=-1)))
    return float(np.sqrt(np.mean(errors)))


def calibrate(
    calibration_path: Path, config_path: Path, distortion_dir: Path, work: Path
) -> None:
    """Write the calibration of camera_preprocessing for the simulated camera.

    Distortion from the lens model (validated on the rendered boards), extrinsic and
    bird's eye view with the methods of camera_preprocessing from the board on the
    ground. Its corners are detected in the undistorted image of the target size,
    as the setup of camera_preprocessing does (its preprocessing with an adaptive
    threshold only keeps the outlines of the large, noise free squares).
    """
    from camera_preprocessing.transformation.calibration import (  # noqa: PLC0415
        Calibration,
    )
    from rclpy.clock import Clock  # noqa: PLC0415

    position_path = work / "position.png"
    calibration = Calibration(
        str(calibration_path), str(config_path), str(distortion_dir), str(position_path)
    )
    calibration.load_config(str(config_path))
    target_size = tuple(int(v) for v in calibration.config["target_size"])

    camera_matrix, distortion = lens_model(target_size)
    error = validate_lens(distortion_dir, camera_matrix, distortion, target_size)
    print(f"Lens model: reprojection error {error:.2f} px on the rendered boards")
    stamp = Clock().now().seconds_nanoseconds()[0]
    calibration._calib_distortion = {
        "internal_camera_matrix": calibration.internal_camera_matrix,
        "new_camera_matrix": camera_matrix,
        "new_camera_matrix_inv": np.linalg.inv(camera_matrix),
        "dist_coeffs": distortion,
        "error": error,
        "target_size": np.array(target_size),
    }
    calibration._timestamps["distortion"] = stamp
    calibration.is_distortion_calibrated = True

    image = cv2.resize(
        cv2.imread(str(position_path), cv2.IMREAD_GRAYSCALE), target_size
    )
    undistorted = cv2.undistort(image, camera_matrix, distortion)
    ok, corners = cv2.findChessboardCorners(undistorted, POSITION_BOARD)
    if not ok:
        raise RuntimeError(f"Board on the ground not found in {position_path}")
    corners = cv2.cornerSubPix(undistorted, corners, (5, 5), (-1, -1), SUBPIX_CRITERIA)
    # World points start with the far left corner (top left in the image)
    if corners[0, 0, 1] > corners[-1, 0, 1]:
        corners = corners[::-1].copy()

    calibration.calibrate_extrinsic(corners)
    calibration.calibrate_birds_eye(corners)
    if not calibration.all_calibrated:
        raise RuntimeError("Calibration failed, see the log")
    if calibration_path.exists():
        calibration_path.unlink()
    calibration.save_calibration(str(calibration_path))
    print(f"Calibration written to {calibration_path}")
    print(
        "Camera position (m):",
        np.round(
            -calibration._calib_extrinsic["wTc"][:3, :3].T
            @ calibration._calib_extrinsic["wTc"][:3, 3],
            3,
        ),
    )


if __name__ == "__main__":
    main()
