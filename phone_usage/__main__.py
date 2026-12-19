"""Command line: python -m phone_usage --input in.mp4 --output out.mp4 --csv usage.csv"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from .rules import Person, Rules, is_phone_in_use
from .spans import SpanRecorder, to_rows
from .video import Reader, Writer, blur_faces, draw_phone

PHONE = 67  # COCO class id
CSV_FIELDS = ["track_id", "start_frame", "end_frame", "start_sec", "end_sec", "duration_sec"]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="phone_usage", description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path, help="annotated video")
    p.add_argument("--csv", type=Path, help="write usage spans here")
    p.add_argument("--detector", default="yolov8n.pt")
    p.add_argument("--pose", default="yolov8n-pose.pt")
    p.add_argument("--conf", type=float, default=0.3, help="phone detection confidence")
    p.add_argument("--imgsz", type=int, default=1280, help="detector input size; small phones need a large one")
    p.add_argument("--max-gap", type=float, default=0.5, help="seconds a span may be interrupted")
    p.add_argument("--min-duration", type=float, default=0.2, help="shortest span to report, seconds")
    p.add_argument("--blur-faces", action="store_true", help="hide faces in the output video")
    p.add_argument("--device", help="for example 0 for the first GPU, or cpu")
    args = p.parse_args(argv)
    if args.input.resolve() == args.output.resolve():
        p.error("--output must be different from --input")
    return args


def find_people(result) -> list[Person]:
    if result.keypoints is None or result.keypoints.conf is None:
        return []
    boxes = result.boxes.xyxy.cpu().numpy()
    points = result.keypoints.data.cpu().numpy()
    return [Person(box, keypoints) for box, keypoints in zip(boxes, points)]


def tracked(boxes) -> list[tuple]:
    """(box, track id, confidence) for every phone the tracker has confirmed."""
    if boxes.id is None:
        return []
    return list(zip(boxes.xyxy.cpu().numpy(), boxes.id.int().tolist(), boxes.conf.tolist()))


def run(args: argparse.Namespace) -> list[dict]:
    detector, pose = YOLO(args.detector), YOLO(args.pose)
    reader = Reader(args.input)
    writer = Writer(args.output, args.input, reader.fps, reader.size)
    recorder = SpanRecorder(max_gap=round(args.max_gap * reader.fps),
                            min_length=max(1, round(args.min_duration * reader.fps)))
    rules = Rules()
    options = {"device": args.device, "verbose": False}

    try:
        for index, frame in enumerate(reader):
            phones = detector.track(frame, classes=[PHONE], conf=args.conf, iou=0.5, imgsz=args.imgsz,
                                    persist=True, tracker="bytetrack.yaml", **options)[0].boxes
            people = find_people(pose.predict(frame, conf=0.25, **options)[0])

            if args.blur_faces:
                blur_faces(frame, people)
            active_ids = set()
            for box, track_id, confidence in tracked(phones):
                active = is_phone_in_use(box, people, rules)
                if active:
                    active_ids.add(track_id)
                draw_phone(frame, box, f"phone {track_id} {confidence:.2f}{' IN USE' if active else ''}", active)
            recorder.update(index, active_ids)
            writer.write(np.ascontiguousarray(frame))
    finally:
        reader.close()
        writer.close()

    rows = to_rows(recorder.finish(), reader.fps)
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            out = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            out.writeheader()
            out.writerows(rows)
    return rows


def main() -> None:
    rows = run(parse_args())
    for r in rows:
        print(f"phone {r['track_id']}: in use {r['start_sec']}s to {r['end_sec']}s ({r['duration_sec']}s)")
    if not rows:
        print("No phone use found.")


if __name__ == "__main__":
    main()
