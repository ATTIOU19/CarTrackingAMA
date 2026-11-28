"""Train a YOLO OBB model from the configured Roboflow dataset.

Set ROBOFLOW_API_KEY in the environment; never put the key in this file or commit it.
"""

import os
from pathlib import Path

from roboflow import Roboflow
from ultralytics import YOLO

WORKSPACE = "chabel-onviz"
PROJECT = "carspeed-xzgt6"
VERSION = 4
EXPORT_FORMAT = "yolov8-obb"
BASE_MODEL = "yolo11n-obb.pt"


def main() -> None:
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit("Set ROBOFLOW_API_KEY in your environment before training.")

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(WORKSPACE).project(PROJECT)
    dataset = project.version(VERSION).download(EXPORT_FORMAT)
    data_yaml = Path(dataset.location) / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Roboflow export is missing {data_yaml}")

    model = YOLO(BASE_MODEL)
    model.train(
        data=str(data_yaml),
        epochs=100,
        imgsz=640,
        project="runs/obb",
        name="carspeed",
        plots=True,
    )
    print("Training complete. Use runs/obb/carspeed/weights/best.pt in the OBB page.")


if __name__ == "__main__":
    main()
