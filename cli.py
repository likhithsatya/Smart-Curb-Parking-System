"""Run the pipeline on one file without the dashboard.

python cli.py street.mp4 --zone "100,200 400,200 400,400 100,400" --dwell 5 --video-out out.mp4
"""

import argparse
import logging
from pathlib import Path

from src.config import DB_PATH, DEFAULT_MODEL, FRAME_DIR
from src.detector import VehicleDetector
from src.pipeline import process
from src.storage import Store
from src.violation import Zone


def parse_polygon(text: str) -> list[tuple[int, int]]:
    try:
        return [(int(x), int(y)) for x, y in (pair.split(",") for pair in text.split())]
    except ValueError as error:
        raise argparse.ArgumentTypeError('Write the zone as "x,y x,y x,y".') from error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("media", type=Path)
    parser.add_argument("--zone", type=parse_polygon, required=True)
    parser.add_argument("--dwell", type=float, default=10.0)
    parser.add_argument("--overlap", type=float, default=0.15)
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--video-out", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    try:
        result = process(
            args.media,
            VehicleDetector(args.model),
            Zone("cli", args.zone, args.dwell, args.overlap),
            Store(DB_PATH),
            FRAME_DIR,
            video_out=args.video_out,
            confidence=args.confidence,
            stride=args.stride,
        )
    except ValueError as error:
        parser.error(str(error))
    print(f"{result.frames_processed} frames, {result.vehicles_seen} vehicles, {len(result.events)} violations")


if __name__ == "__main__":
    main()
