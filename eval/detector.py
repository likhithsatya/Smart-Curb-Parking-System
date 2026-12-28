"""Measure YOLOv8 vehicle detection (mAP) on a labelled dataset.

python -m eval.detector                      # coco128, downloaded on first use
python -m eval.detector --data my_curb.yaml  # your own footage, in Ultralytics format
python -m eval.detector --edges              # with version 1's edge overlay, for comparison

coco128 is 128 images from COCO's training set, which the stock weights were trained on. Its
scores are optimistic. Use it to compare settings, not as an accuracy claim.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import cv2
import yaml

from src.config import DEFAULT_MODEL
from src.detector import VehicleDetector


def add_edges(folder: Path) -> None:
    """Version 1 blended a Canny edge map into every video frame before detection."""
    for path in folder.rglob("*.jpg"):
        frame = cv2.imread(str(path))
        gray = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2GRAY)
        edges = cv2.cvtColor(cv2.Canny(gray, 80, 180), cv2.COLOR_GRAY2BGR)
        cv2.imwrite(str(path), cv2.addWeighted(frame, 0.82, edges, 0.18, 0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="coco128.yaml")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--edges", action="store_true")
    args = parser.parse_args()

    from ultralytics.data.utils import check_det_dataset

    detector = VehicleDetector(args.model)
    data = args.data
    with tempfile.TemporaryDirectory() as folder:
        if args.edges:
            info = check_det_dataset(args.data)
            copy = Path(folder) / "data"
            shutil.copytree(info["path"], copy)
            add_edges(copy)
            data = str(Path(folder) / "edges.yaml")
            val = str(Path(info["val"]).relative_to(info["path"]))
            Path(data).write_text(yaml.safe_dump({"path": str(copy), "train": val, "val": val, "names": info["names"]}))
        metrics = detector.model.val(data=data, classes=detector.class_ids, plots=False, verbose=False, project=folder)
    per_class = {
        metrics.names[c]: round(float(ap), 3)
        for c, ap in zip(metrics.box.ap_class_index, metrics.box.ap50, strict=True)
    }
    report = {
        "data": args.data,
        "edges": args.edges,
        "mAP50": round(float(metrics.box.map50), 3),
        "mAP50-95": round(float(metrics.box.map), 3),
        "AP50 by class": per_class,
        "ms_per_image": round(metrics.speed["inference"], 1),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
