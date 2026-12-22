"""Comparison matrix of the data augmentation of the YOLO training, for the docs.

Shows one training image of the exported YOLO dataset with its annotations and how
the augmentations of tools/dgx/train_yolo_pose.py change it: rotation (degrees),
scaling (scale), brightness (hsv_v) and mosaic. Each one is shown at the limits of
its range, the annotations move with the image. The transforms follow Ultralytics
(gray fill 114, rotation and scaling about the image center, brightness as gain of
the value channel, mosaic of four images around a random center, cropped to the
input size), the training draws random values inside these limits per image.

Usage:
    python3 src/parking/tools/augmentation_examples.py \
        src/parking/data/yolo/parking_bev_calib_2026-10-28 \
        [--image rosbag2_2026_10_28-13_35_42_000670] [--out docs/augmentation.png]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

PACKAGE_DIR = Path(__file__).resolve().parents[1]
FILL = 114  # Gray of the empty area, like Ultralytics
TILE_WIDTH = 480
CAPTION = 46  # px of the caption above each tile
COLUMNS = 4
# BGR per class id (free green, occupied red, blocked orange; 90 deg / parallel)
COLORS = [
    (0, 200, 0),
    (0, 0, 255),
    (0, 140, 255),
    (0, 255, 120),
    (60, 60, 255),
    (0, 200, 255),
]
FONT = cv2.FONT_HERSHEY_SIMPLEX
SEAM = (255, 200, 0)  # Seams of the mosaic (only in this illustration)
LEGEND = (
    "Annotation: gruen frei, rot besetzt, orange gesperrt (dunkler: 90 Grad, heller: "
    "parallel) | grau: leere Flaeche nach der Transformation"
)


def load(dataset: Path, name: str) -> tuple[np.ndarray, list[tuple[int, np.ndarray]]]:
    """Load a training image and its spots (class id, corners in px)."""
    image = cv2.imread(str(dataset / "images" / "train" / f"{name}.png"))
    if image is None:
        raise FileNotFoundError(f"{name}.png not in {dataset / 'images' / 'train'}")
    height, width = image.shape[:2]
    spots = []
    for line in (dataset / "labels" / "train" / f"{name}.txt").read_text().splitlines():
        values = [float(v) for v in line.split()]
        corners = np.array(values[5:]).reshape(4, 3)[:, :2] * [width, height]
        spots.append((int(values[0]), corners))
    return image, spots


def affine(
    image: np.ndarray, spots: list, *, angle: float = 0.0, scale: float = 1.0
) -> tuple[np.ndarray, list]:
    """Rotate (deg, counterclockwise) and scale about the image center."""
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
    warped = cv2.warpAffine(
        image, matrix, (width, height), borderValue=(FILL, FILL, FILL)
    )
    moved = [
        (class_id, np.hstack([c, np.ones((4, 1))]) @ matrix.T) for class_id, c in spots
    ]
    return warped, moved


def brightness(image: np.ndarray, gain: float) -> np.ndarray:
    """Scale the value channel (hsv_v), like Ultralytics RandomHSV."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[..., 2] = np.clip(hsv[..., 2].astype(float) * gain, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def mosaic(items: list, size: int, rng: np.random.Generator) -> tuple[np.ndarray, list]:
    """Four images around a random center of a 2x canvas, cropped to size x size."""
    canvas = np.full((2 * size, 2 * size, 3), FILL, np.uint8)
    xc, yc = (int(v) for v in rng.uniform(size / 2, 1.5 * size, 2))
    spots = []
    for index, (image, image_spots) in enumerate(items):
        h, w = image.shape[:2]
        # Top left, top right, bottom left, bottom right of the center
        x0 = xc - w if index in {0, 2} else xc
        y0 = yc - h if index in {0, 1} else yc
        cx0, cy0 = max(x0, 0), max(y0, 0)
        cx1, cy1 = min(x0 + w, 2 * size), min(y0 + h, 2 * size)
        canvas[cy0:cy1, cx0:cx1] = image[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]
        shift = np.array([x0, y0], float)
        spots += [(c, corners + shift) for c, corners in image_spots]
    offset = size // 2  # Ultralytics crops the center (border = -size / 2)
    crop = canvas[offset : offset + size, offset : offset + size].copy()
    # Seams between the four images, only drawn for the illustration
    cv2.line(crop, (xc - offset, 0), (xc - offset, size), SEAM, 3)
    cv2.line(crop, (0, yc - offset), (size, yc - offset), SEAM, 3)
    return crop, [(c, corners - offset) for c, corners in spots]


def draw(image: np.ndarray, spots: list, caption: list[str]) -> np.ndarray:
    """Draw the spots, scale to the tile width and add the caption."""
    image = image.copy()
    for class_id, corners in spots:
        points = np.round(corners).astype(np.int32)
        cv2.polylines(
            image, [points], isClosed=True, color=COLORS[class_id], thickness=3
        )
        for point in points:
            cv2.circle(image, tuple(point), 5, COLORS[class_id], -1)
    height = round(image.shape[0] * TILE_WIDTH / image.shape[1])
    image = cv2.resize(image, (TILE_WIDTH, height), interpolation=cv2.INTER_AREA)
    tile = np.full((CAPTION + height, TILE_WIDTH, 3), 255, np.uint8)
    tile[CAPTION:] = image
    for row, text in enumerate(caption):
        scale, weight = (0.6, 2) if row == 0 else (0.45, 1)
        cv2.putText(tile, text, (6, 19 + 20 * row), FONT, scale, (30, 30, 30), weight)
    return tile


def grid(tiles: list[np.ndarray], title: str) -> np.ndarray:
    """Arrange the tiles (padded to the same height) below a title."""
    height = max(t.shape[0] for t in tiles)
    padded = [
        np.vstack([t, np.full((height - t.shape[0], TILE_WIDTH, 3), 255, np.uint8)])
        for t in tiles
    ]
    padded += [np.full_like(padded[0], 255)] * (-len(padded) % COLUMNS)
    rows = [np.hstack(padded[i : i + COLUMNS]) for i in range(0, len(padded), COLUMNS)]
    body = np.vstack(rows)
    header = np.full((62, body.shape[1], 3), 255, np.uint8)
    cv2.putText(header, title, (8, 26), FONT, 0.75, (0, 0, 0), 2)
    cv2.putText(header, LEGEND, (8, 52), FONT, 0.5, (60, 60, 60), 1)
    return np.vstack([header, body])


def main() -> None:
    """Create the comparison matrix."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="Exported YOLO dataset")
    parser.add_argument("--image", default="rosbag2_2026_10_28-13_35_42_000670")
    parser.add_argument(
        "--out", type=Path, default=PACKAGE_DIR / "docs" / "augmentation.png"
    )
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    image, spots = load(args.dataset, args.image)
    names = sorted(p.stem for p in (args.dataset / "labels" / "train").glob("*.txt"))
    others = [load(args.dataset, n) for n in rng.choice(names, 3, replace=False)]

    tiles = [draw(image, spots, ["Original", "Trainingsbild mit Annotation"])]
    for angle, setting in ((5, "degrees 5"), (15, "degrees 15 (bisher Standard)")):
        tiles.append(
            draw(
                *affine(image, spots, angle=angle),
                [
                    f"Rotation +{angle} Grad",
                    f"{setting}: zufaellig -{angle}..+{angle} Grad",
                ],
            )
        )
    for factor, text in ((0.5, "verkleinert x0,5"), (1.5, "vergroessert x1,5")):
        tiles.append(
            draw(
                *affine(image, spots, scale=factor),
                [
                    f"Skalierung {text}",
                    "scale 0.5: zufaellig x0,5..x1,5 (Standard 0.2)",
                ],
            )
        )
    for gain, text in ((0.6, "dunkler (x0,6)"), (1.4, "heller (x1,4)")):
        tiles.append(
            draw(
                brightness(image, gain),
                spots,
                [f"Helligkeit {text}", "hsv_v 0.4: zufaellig x0,6..x1,4"],
            )
        )
    tiles.append(
        draw(
            *mosaic([(image, spots), *others], image.shape[1], rng),
            ["Mosaic", "4 Trainingsbilder gekachelt (Nahtstellen blau)"],
        )
    )
    result = grid(
        tiles,
        "Datenaugmentierung im YOLO-Training: Grenzen der Bereiche, "
        "pro Trainingsbild wird zufaellig dazwischen gewaehlt (kombiniert)",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), result)
    print(f"Saved {args.out} ({result.shape[1]}x{result.shape[0]} px)")


if __name__ == "__main__":
    main()
