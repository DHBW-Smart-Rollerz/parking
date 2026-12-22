"""Pre-annotates extracted frames with a YOLO pose model for the import into CVAT.

Same detection as the CVAT function tools/cvat_function_yolo.py (incl. the completion
of cut off corners), but without a CVAT server: it writes

- <out>/<name>_images.zip: the selected images in the folder <name>/ (create the
  CVAT task with it),
- <out>/annotations.xml: the detected spots as polygons in the format "CVAT for
  images 1.1" (Actions -> Upload annotations in the task),
- <out>/preview/: a few images with the polygons, to check the result.

Only images with detected spots are selected, plus --context neighbors on each side
(the network misses spots at the start and end of a drive past) and every
--negatives-th image without spots (the network learns not to detect anything there).

Usage:
    python3 src/parking/tools/preannotate_cvat.py \
        src/parking/data/frames_parking_bev/2026-11-26_parking_calib_2026-11-26 \
        --model src/parking/runs/dgx/yolo26n_mosaic1_degrees5/weights/best.pt \
        --name 2026-11-26_parking --out src/parking/data/cvat_upload/2026-11-26_parking
"""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

COLORS = ["#cc45d4", "#c4f401", "#b5d8f9", "#030094", "#621599", "#b36cd8"]
PREVIEWS = 12


def load_cvat_function() -> object:
    """Import tools/cvat_function_yolo.py (not a package)."""
    spec = importlib.util.spec_from_file_location(
        "cvat_function_yolo", Path(__file__).with_name("cvat_function_yolo.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select(detected: list[bool], context: int, negatives: int) -> list[int]:
    """Indices of the images to annotate.

    Args:
        detected: Whether spots were detected, per image (sorted).
        context: Neighbors to add on each side of an image with spots.
        negatives: Every n-th image without spots is added (0: none).

    Returns:
        Sorted indices.
    """
    chosen = set()
    for index, found in enumerate(detected):
        if found:
            chosen.update(
                range(max(0, index - context), min(len(detected), index + context + 1))
            )
    if negatives:
        empty = [i for i in range(len(detected)) if i not in chosen]
        chosen.update(empty[::negatives])
    return sorted(chosen)


def annotations_xml(
    name: str, labels: list[str], images: list[tuple[str, tuple, list]]
) -> ET.ElementTree:
    """CVAT for images 1.1 document.

    Args:
        name: Task name.
        labels: Label names, index = class id of the network.
        images: (image name in the task, (width, height), [(class id, corners)]).
    """
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    task = ET.SubElement(ET.SubElement(root, "meta"), "task")
    ET.SubElement(task, "name").text = name
    ET.SubElement(task, "size").text = str(len(images))
    xml_labels = ET.SubElement(task, "labels")
    for index, label in enumerate(labels):
        element = ET.SubElement(xml_labels, "label")
        ET.SubElement(element, "name").text = label
        ET.SubElement(element, "color").text = COLORS[index % len(COLORS)]
        ET.SubElement(element, "type").text = "any"
        ET.SubElement(element, "attributes")
    ET.SubElement(root.find("meta"), "dumped").text = str(
        datetime.datetime.now().astimezone()
    )
    for image_id, (image_name, (width, height), spots) in enumerate(images):
        element = ET.SubElement(
            root,
            "image",
            id=str(image_id),
            name=image_name,
            width=str(width),
            height=str(height),
        )
        for class_id, corners in spots:
            ET.SubElement(
                element,
                "polygon",
                label=labels[class_id],
                source="auto",
                occluded="0",
                points=";".join(f"{x:.2f},{y:.2f}" for x, y in corners),
                z_order="0",
            )
    ET.indent(root)
    return ET.ElementTree(root)


def preview(path: Path, spots: list, labels: list[str], target: Path) -> None:
    """Draw the pre-annotated polygons into the image."""
    image = cv2.imread(str(path))
    for class_id, corners in spots:
        hex_color = COLORS[class_id % len(COLORS)].lstrip("#")
        rgb = tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
        color = rgb[::-1]
        points = np.round(corners).astype(np.int32)
        cv2.polylines(image, [points], isClosed=True, color=color, thickness=2)
        x, y = points.mean(axis=0).astype(int)
        label = labels[class_id].replace("Parking_", "")
        cv2.putText(image, label, (x - 40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    cv2.imwrite(str(target), image)


def main() -> None:
    """Pre-annotate the frames."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("frames", type=Path, help="Folder of the extracted frames")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--name", required=True, help="Task and image folder name")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--context", type=int, default=2)
    parser.add_argument("--negatives", type=int, default=10)
    parser.add_argument(
        "--complete-corners", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()

    cvat_function = load_cvat_function()
    function = cvat_function.ParkingSpotFunction(
        str(args.model), args.imgsz, complete_corners=args.complete_corners
    )
    labels = [function.network.names[i] for i in sorted(function.network.names)]
    context = SimpleNamespace(conf_threshold=args.conf)

    paths = sorted(args.frames.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No .png in {args.frames}")
    detections = []
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            shapes = function.detect(context, image)
            size = image.size
        spots = [
            (shape.label_id, np.reshape(shape.points, (-1, 2))) for shape in shapes
        ]
        detections.append((size, spots))
        if (index + 1) % 200 == 0:
            print(f"{index + 1}/{len(paths)} images")

    chosen = select(
        [bool(spots) for _, spots in detections], args.context, args.negatives
    )
    if args.out.exists():
        shutil.rmtree(args.out)
    (args.out / "preview").mkdir(parents=True)
    images = []
    archive = args.out / f"{args.name}_images.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as zip_file:
        for index in chosen:
            name = f"{args.name}/{paths[index].name}"
            zip_file.write(paths[index], name)
            images.append((name, *detections[index]))
    annotations_xml(args.name, labels, images).write(
        args.out / "annotations.xml", encoding="utf-8", xml_declaration=True
    )

    with_spots = [i for i in chosen if detections[i][1]]
    for index in with_spots[:: max(1, len(with_spots) // PREVIEWS)][:PREVIEWS]:
        preview(
            paths[index],
            detections[index][1],
            labels,
            args.out / "preview" / paths[index].name,
        )

    counts = dict.fromkeys(labels, 0)
    for index in chosen:
        for class_id, _ in detections[index][1]:
            counts[labels[class_id]] += 1
    print(f"Images: {len(chosen)} of {len(paths)} ({len(with_spots)} with spots)")
    print(f"Pre-annotated spots: {counts}")
    print(f"Task images: {archive}")
    print(f"Annotations: {args.out / 'annotations.xml'}")


if __name__ == "__main__":
    main()
