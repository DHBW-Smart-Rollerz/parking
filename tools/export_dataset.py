"""Exports the CVAT annotations to a YOLO pose dataset for the training (no notebook).

Same export as notebooks/train_yolo_pose.ipynb (parking.training.yolo_export), plus:

- Test rosbags (--test-bag) are never exported (test set of the benchmark).
- Validation: blocks of consecutive frames of every rosbag (default, like the
  notebook) or one whole rosbag (--val-bag, leave-one-bag-out). A whole rosbag is the
  honest estimate for a new drive, the blocks keep all maneuvers in the training.
- Oversampling of rare classes (--oversample Parking_90_gesperrt=3): training images
  with such a spot are listed several times in train.txt (the highest factor of the
  spots of an image). Parking_90_gesperrt is the rarest class and the one that is
  confused with "free" (wrong targets in the benchmark).

The result is a folder with data.yaml, images/, labels/ and train.txt, ready for
tools/dgx/upload.sh or tools/dgx/train_yolo_pose.py.

Usage:
    python3 src/parking/tools/export_dataset.py \
        src/parking/data/BEV_PARKING_calib_2026-10-28/BEV_Dataset_v* \
        --out src/parking/data/yolo/parking_bev_calib_2026-10-28 \
        [--test-bag rosbag2_2026_10_28-13_36_43] \
        [--oversample Parking_90_gesperrt=3 Parking_Parallel_Besetzt=1.5] \
        [--val-bag rosbag2_2026_10_28-13_38_33]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import yaml

from parking.training.dataset import (
    Sample,
    bag_name,
    cvat_labels,
    load_cvat_xml,
    split_by_blocks,
)
from parking.training.yolo_export import export_yolo_pose

DEFAULT_TEST_BAGS = ["rosbag2_2026_10_28-13_36_43"]
DEFAULT_OVERSAMPLE = ["Parking_90_gesperrt=3"]


def parse_oversample(values: list[str]) -> dict[str, float]:
    """Parse class=factor pairs."""
    factors = {}
    for value in values:
        name, factor = value.split("=")
        factors[name] = float(factor)
    return factors


def repetitions(sample: Sample, classes: list[str], factors: dict[str, float]) -> int:
    """Return how often an image is listed for the training (>= 1).

    Args:
        sample: Annotated image.
        classes: Class names, the index is the class id.
        factors: Oversampling factor per class name.

    Returns:
        The highest factor of the spots of the image, rounded up.
    """
    factor = max(
        (factors.get(classes[a.class_id], 1.0) for a in sample.spots), default=1
    )
    return max(1, math.ceil(factor))


def main() -> None:
    """Export the dataset."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("datasets", type=Path, nargs="+", help="CVAT export folders")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-bag", nargs="*", default=DEFAULT_TEST_BAGS)
    parser.add_argument("--val-bag", default=None, help="Whole rosbag as validation")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--block-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--oversample", nargs="*", default=DEFAULT_OVERSAMPLE)
    args = parser.parse_args()

    xml_files = [f for d in args.datasets for f in sorted(d.glob("annotations*.xml"))]
    if not xml_files:
        raise FileNotFoundError("No annotations*.xml in the given folders")
    classes = cvat_labels(xml_files[0])
    for xml_file in xml_files[1:]:
        if cvat_labels(xml_file) != classes:
            raise ValueError(f"Different labels in {xml_file}")
    samples = [
        s
        for f in xml_files
        for s in load_cvat_xml(f, f.parent, classes)
        if bag_name(s) not in args.test_bag
    ]
    names = [s.image_path.name for s in samples]
    if len(names) != len(set(names)):
        raise ValueError("An image is in several datasets")

    if args.val_bag:
        train = [s for s in samples if bag_name(s) != args.val_bag]
        val = [s for s in samples if bag_name(s) == args.val_bag]
        if not val:
            raise ValueError(f"No images of the rosbag {args.val_bag}")
    else:
        train, val = split_by_blocks(
            samples, args.val_fraction, args.block_size, args.seed
        )

    data_yaml = export_yolo_pose({"train": train, "val": val}, classes, args.out)

    # Oversampling: train.txt lists every training image (repeated), relative to
    # the dataset folder, so the folder can be copied to another machine
    factors = parse_oversample(args.oversample)
    lines = [
        f"./images/train/{s.image_path.name}"
        for s in train
        for _ in range(repetitions(s, classes, factors))
    ]
    (args.out / "train.txt").write_text("".join(f"{line}\n" for line in lines))
    data = yaml.safe_load(data_yaml.read_text())
    data["train"] = "train.txt"
    data_yaml.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))

    print(f"Classes: {classes}")
    for split, items in (("train", train), ("val", val)):
        counts = dict.fromkeys(classes, 0)
        for s in items:
            for a in s.spots:
                counts[classes[a.class_id]] += 1
        print(f"{split}: {len(items)} images, spots {counts}")
    print(f"train.txt: {len(lines)} entries (oversampling {factors})")
    print(f"Exported to {args.out}")


if __name__ == "__main__":
    main()
