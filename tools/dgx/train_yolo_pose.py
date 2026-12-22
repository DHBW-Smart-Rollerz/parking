"""Trains the YOLO pose parking spot detector on an exported dataset, without notebook.

Made for the DGX H100 of the DHBW (SLURM job train_yolo_pose.slurm next to this file),
but runs on any machine with Ultralytics. The dataset is the export of
notebooks/train_yolo_pose.ipynb (data/yolo/<dataset>/ with data.yaml, images/ and
labels/). The training settings are the same as in the notebook.

Usage:
    python3 train_yolo_pose.py <dataset dir> [--model yolo26n-pose.pt] [--imgsz 800] \
        [--epochs 300] [--batch 32] [--mosaic 1.0] [--train-list train.txt] \
        [--name <run>] [--device 0]

The dataset comes from tools/export_dataset.py (train.txt with the oversampled rare
classes) or the notebook. --train-list selects another list of training images in the
dataset folder, e.g. train_gesperrt5.txt with a stronger oversampling.

Mosaic (four training images tiled into one) with probability 1.0: on the test drive
(benchmark, calibration 2026-10-28) macro-F1 0.911 and center error 11.1 mm, with 0.5
only 0.857 and 11.6 mm.

Augmentation: mosaic, rotation (--degrees), shift (--translate), scaling (--scale) and
brightness (--hsv-v) by Ultralytics; sensor noise (--noise), blur (--blur, motion blur
while driving) and contrast (--contrast) through Albumentations. Ultralytics skips
Albumentations silently if it is not installed, so the training stops in that case.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


def pixel_augmentations(noise: float, blur: float, contrast: float) -> list | None:
    """Return the Albumentations transforms for noise, blur and contrast.

    Only pixel transforms, the annotations stay unchanged. The images are grayscale
    (three equal channels), so the noise is the same in all channels.

    Args:
        noise: Probability of gaussian noise (std 5-15 gray values).
        blur: Probability of a gaussian or motion blur.
        contrast: Probability of a contrast change (+-30 %).

    Returns:
        The transforms, None if all probabilities are 0 (Ultralytics defaults).
    """
    if not any((noise, blur, contrast)):
        return None
    try:
        import albumentations as alb  # noqa: PLC0415 (only with these options)
    except ImportError as e:
        raise ImportError(
            "Albumentations is missing (pip install albumentations==2.0.8), without "
            "it Ultralytics trains without noise/blur/contrast. Or set them to 0."
        ) from e
    return [
        alb.GaussNoise(std_range=(0.02, 0.06), per_channel=False, p=noise),
        alb.OneOf(
            [alb.GaussianBlur(blur_limit=(3, 5)), alb.MotionBlur(blur_limit=(3, 7))],
            p=blur,
        ),
        alb.RandomBrightnessContrast(
            brightness_limit=0.0, contrast_limit=0.3, p=contrast
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="Exported YOLO dataset directory")
    parser.add_argument("--model", default="yolo26n-pose.pt", help="Pretrained model")
    parser.add_argument("--imgsz", type=int, default=800, help="800: parking_bev")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=80)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--mosaic", type=float, default=1.0, help="Mosaic probability")
    parser.add_argument("--degrees", type=float, default=15.0, help="Rotation (deg)")
    parser.add_argument("--translate", type=float, default=0.1)
    parser.add_argument("--scale", type=float, default=0.2, help="BEV: fixed scale")
    parser.add_argument("--hsv-v", type=float, default=0.4, help="Brightness")
    parser.add_argument("--noise", type=float, default=0.3, help="Noise probability")
    parser.add_argument("--blur", type=float, default=0.2, help="Blur probability")
    parser.add_argument(
        "--contrast", type=float, default=0.3, help="Contrast change probability"
    )
    parser.add_argument("--cos-lr", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--train-list",
        default=None,
        help="List of training images in the dataset folder (default: data.yaml)",
    )
    parser.add_argument(
        "--cache",
        default="ram",
        choices=["ram", "disk", "none"],
        help="Keep the decoded images (ram: the data loaders are the bottleneck)",
    )
    parser.add_argument("--workers", type=int, default=2, help="Data loader processes")
    parser.add_argument(
        "--hours",
        type=float,
        default=None,
        help="Time budget of the training, it ends cleanly before the SLURM limit",
    )
    parser.add_argument("--device", default="0", help="GPU index or 'cpu'")
    parser.add_argument("--project", type=Path, default=Path("runs"))
    parser.add_argument("--name", default=None, help="Default: <model>_<imgsz>")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # data.yaml of the export holds the absolute path of the machine it was exported
    # on, so a copy with the path on this machine is used
    dataset = args.dataset.resolve()
    data = yaml.safe_load((dataset / "data.yaml").read_text())
    # Name of the export (the folder is always called dataset on the DGX)
    export_name = Path(data["path"]).name
    data["path"] = str(dataset)
    if args.train_list:
        if not (dataset / args.train_list).is_file():
            raise FileNotFoundError(f"{args.train_list} not in {dataset}")
        data["train"] = args.train_list
    # One file per run: runs of a sweep start at the same time in the same folder
    data_yaml = dataset / f"data_local_{Path(args.train_list or 'train').stem}.yaml"
    data_yaml.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    print(f"Dataset {dataset} ({export_name}): classes {data['names']}")
    augmentations = pixel_augmentations(args.noise, args.blur, args.contrast)

    # Unique per dataset: a run of the same name is overwritten (exist_ok)
    name = args.name or (
        f"{Path(args.model).stem}_{args.imgsz}_mosaic{args.mosaic:g}_seed{args.seed}"
        f"_{export_name}"
    )
    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        imgsz=args.imgsz,
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        seed=args.seed,
        project=str(args.project.resolve()),
        name=name,
        exist_ok=True,
        time=args.hours,  # None: train for the given epochs
        cache=False if args.cache == "none" else args.cache,
        cos_lr=args.cos_lr,
        # Augmentation
        fliplr=0.0,  # Never mirror (side of the road matters)
        hsv_h=0.0,  # Grayscale images, no hue/saturation
        hsv_s=0.0,
        hsv_v=args.hsv_v,  # Brightness
        degrees=args.degrees,  # Rotated spots during the maneuvers
        translate=args.translate,
        scale=args.scale,  # Fixed scale of the bird's eye view
        mosaic=args.mosaic,
        close_mosaic=10,  # No mosaic in the last epochs
        augmentations=augmentations,  # Noise, blur, contrast (Albumentations)
    )
    print(f"Best model: {Path(model.trainer.save_dir) / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
