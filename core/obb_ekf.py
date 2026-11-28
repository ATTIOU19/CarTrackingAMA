"""Lightweight EKF-based multi-object tracker for oriented vehicle detections."""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


def _wrap_angle(angle: float) -> float:
    """Normalize an undirected rectangle angle to [-pi/2, pi/2)."""
    return (angle + math.pi / 2) % math.pi - math.pi / 2


def _polygon_iou(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float32).reshape(-1, 2)
    second = np.asarray(second, dtype=np.float32).reshape(-1, 2)
    area_first = abs(float(cv2.contourArea(first)))
    area_second = abs(float(cv2.contourArea(second)))
    if area_first <= 0 or area_second <= 0:
        return 0.0
    try:
        intersection, _ = cv2.intersectConvexConvex(first, second)
    except cv2.error:
        return 0.0
    union = area_first + area_second - float(intersection)
    return float(intersection) / union if union > 0 else 0.0


@dataclass
class _Track:
    track_id: int
    state: np.ndarray
    covariance: np.ndarray
    class_id: int
    confidence: float
    polygon: np.ndarray
    age: int = 0
    hits: int = 1

    def predicted_polygon(self) -> np.ndarray:
        cx, cy = self.state[:2]
        width, height = np.exp(np.clip(self.state[4:6], -4, 12))
        angle_deg = math.degrees(_wrap_angle(float(self.state[6])))
        return cv2.boxPoints(((float(cx), float(cy)), (float(width), float(height)), angle_deg))


class OBBEKFTracker:
    """Track oriented boxes using an EKF motion model and polygon-IoU matching.

    State: [cx, cy, vx, vy, log(width), log(height), angle, angular_velocity].
    Measurements are the OBB center, log dimensions, and angle. Angles are
    treated as undirected (a rectangle is equivalent after a 180-degree turn).
    """

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 1,
        max_center_distance: float = 100.0,
        iou_gate: float = 0.01,
    ):
        self.max_age = max(1, int(max_age))
        self.min_hits = max(1, int(min_hits))
        self.max_center_distance = max(1.0, float(max_center_distance))
        self.iou_gate = float(iou_gate)
        self._tracks: list[_Track] = []
        self._next_id = 1

    @staticmethod
    def _measurement(detection: dict) -> np.ndarray:
        cx, cy = detection["center"]
        width, height = detection["size"]
        return np.array(
            [cx, cy, math.log(max(width, 1.0)), math.log(max(height, 1.0)),
             _wrap_angle(float(detection["angle"]))],
            dtype=float,
        )

    @staticmethod
    def _predict(track: _Track, dt: float) -> None:
        transition = np.eye(8, dtype=float)
        transition[0, 2] = dt
        transition[1, 3] = dt
        transition[6, 7] = dt
        q = np.diag([2, 2, 12, 12, 0.03, 0.03, 0.02, 0.08]) * max(dt, 1e-3)
        track.state = transition @ track.state
        track.state[6] = _wrap_angle(float(track.state[6]))
        track.covariance = transition @ track.covariance @ transition.T + q
        track.age += 1

    @staticmethod
    def _correct(track: _Track, detection: dict) -> None:
        observation = np.zeros((5, 8), dtype=float)
        observation[0, 0] = observation[1, 1] = 1.0
        observation[2, 4] = observation[3, 5] = observation[4, 6] = 1.0
        noise = np.diag([9.0, 9.0, 0.08, 0.08, 0.04])
        residual = OBBEKFTracker._measurement(detection) - observation @ track.state
        residual[4] = _wrap_angle(float(residual[4]))
        innovation = observation @ track.covariance @ observation.T + noise
        gain = track.covariance @ observation.T @ np.linalg.inv(innovation)
        track.state = track.state + gain @ residual
        track.state[6] = _wrap_angle(float(track.state[6]))
        identity = np.eye(8)
        # Joseph form is numerically more stable than (I-KH)P.
        remainder = identity - gain @ observation
        track.covariance = remainder @ track.covariance @ remainder.T + gain @ noise @ gain.T
        track.class_id = int(detection["class_id"])
        track.confidence = float(detection["confidence"])
        track.polygon = np.asarray(detection["polygon"], dtype=np.float32)
        track.age = 0
        track.hits += 1

    def update(self, detections: list[dict], dt: float = 1.0) -> list[dict]:
        """Advance tracks by dt frames and return current visible track records."""
        dt = max(float(dt), 1e-3)
        for track in self._tracks:
            self._predict(track, dt)

        candidates = []
        for track_index, track in enumerate(self._tracks):
            predicted = track.predicted_polygon()
            predicted_center = track.state[:2]
            for detection_index, detection in enumerate(detections):
                if track.class_id != int(detection["class_id"]):
                    continue
                polygon = np.asarray(detection["polygon"], dtype=np.float32)
                iou = _polygon_iou(predicted, polygon)
                center = np.asarray(detection["center"], dtype=float)
                distance = float(np.linalg.norm(predicted_center - center))
                if iou < self.iou_gate and distance > self.max_center_distance:
                    continue
                cost = 0.7 * (1.0 - iou) + 0.3 * min(distance / self.max_center_distance, 1.0)
                candidates.append((cost, track_index, detection_index))

        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        for _, track_index, detection_index in sorted(candidates):
            if track_index in matched_tracks or detection_index in matched_detections:
                continue
            self._correct(self._tracks[track_index], detections[detection_index])
            matched_tracks.add(track_index)
            matched_detections.add(detection_index)

        for index, detection in enumerate(detections):
            if index in matched_detections:
                continue
            cx, cy = detection["center"]
            measured = self._measurement(detection)
            state = np.array([cx, cy, 0.0, 0.0, measured[2], measured[3], measured[4], 0.0])
            self._tracks.append(
                _Track(
                    self._next_id,
                    state,
                    np.diag([25, 25, 100, 100, 0.2, 0.2, 0.1, 0.2]),
                    int(detection["class_id"]),
                    float(detection["confidence"]),
                    np.asarray(detection["polygon"], dtype=np.float32),
                )
            )
            self._next_id += 1

        self._tracks = [track for track in self._tracks if track.age <= self.max_age]
        visible = []
        for track in self._tracks:
            if track.age != 0 or track.hits < self.min_hits:
                continue
            polygon = track.predicted_polygon()
            visible.append(
                {
                    "track_id": track.track_id,
                    "class_id": track.class_id,
                    "confidence": track.confidence,
                    "polygon": polygon,
                    "center": tuple(float(value) for value in track.state[:2]),
                    "angle": float(track.state[6]),
                }
            )
        return visible
