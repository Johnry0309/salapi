from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np

DENOMINATION_VALUE = {
    "20_paper": 20.0,
    "50_paper": 50.0,
    "100_paper": 100.0,
    "200_paper": 200.0,
    "500_paper": 500.0,
    "1000_paper": 1000.0,
    "1000_polymer": 1000.0,
    "1_coin": 1.0,
    "5_coin": 5.0,
    "10_coin": 10.0,
    "20_coin": 20.0,
}


def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute Intersection over Union for boxes in [x1, y1, x2, y2] format."""
    x_left = max(float(box_a[0]), float(box_b[0]))
    y_top = max(float(box_a[1]), float(box_b[1]))
    x_right = min(float(box_a[2]), float(box_b[2]))
    y_bottom = min(float(box_a[3]), float(box_b[3]))

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    inter = (x_right - x_left) * (y_bottom - y_top)
    area_a = max(0.0, float(box_a[2] - box_a[0]) * float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0]) * float(box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def non_max_suppression(
    detections: List[Tuple[np.ndarray, str, bool, float]],
    iou_threshold: float = 0.5,
) -> List[Tuple[np.ndarray, str, bool]]:
    """
    Filter overlapping detections before IoU + Kalman tracking.
    Each input item is (bbox_xyxy, label, is_genuine, confidence).
    """
    if not detections:
        return []

    sorted_dets = sorted(detections, key=lambda item: item[3], reverse=True)
    kept: List[Tuple[np.ndarray, str, bool]] = []

    for box, label, is_genuine, score in sorted_dets:
        suppress = False
        for k_box, _, _ in kept:
            if compute_iou(box, k_box) >= iou_threshold:
                suppress = True
                break
        if not suppress:
            kept.append((np.asarray(box, dtype=np.float32), label, bool(is_genuine)))

    return kept


@dataclass
class TrackedCurrency:
    track_id: int
    label: str
    is_genuine: bool
    bbox: np.ndarray  # [x1, y1, x2, y2]
    vel: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    hits: int = 1
    missed: int = 0
    committed_to_tx: bool = False

    def predict(self) -> np.ndarray:
        """Predict next bounding box using estimated constant velocity."""
        return self.bbox + self.vel

    def update(self, new_bbox: np.ndarray, label: str, is_genuine: bool, k_gain: float = 0.6) -> None:
        """Update position and velocity state from matched detection."""
        residual = new_bbox - self.bbox
        self.vel = (1.0 - k_gain) * self.vel + k_gain * residual
        self.bbox = self.bbox + k_gain * residual
        self.label = label
        self.is_genuine = is_genuine
        self.hits += 1
        self.missed = 0


class CurrencySpatialTemporalTracker:
    """
    Tracks currency bounding boxes across consecutive frames and commits items
    only after `min_consecutive_frames` (default k >= 5) matches.
    """

    def __init__(
        self,
        iou_threshold: float = 0.45,
        min_consecutive_frames: int = 5,
        max_missed_frames: int = 4,
    ):
        self.iou_threshold = iou_threshold
        self.min_hits = min_consecutive_frames
        self.max_missed = max_missed_frames
        self._next_id = 1
        self.tracks: List[TrackedCurrency] = []

    def step(self, detections: List[Tuple[np.ndarray, str, bool]]) -> List[TrackedCurrency]:
        newly_verified: List[TrackedCurrency] = []
        matched_tracks = set()
        matched_dets = set()

        predictions = [t.predict() for t in self.tracks]

        for d_idx, (det_box, det_label, det_gen) in enumerate(detections):
            best_iou = self.iou_threshold
            best_t_idx = -1

            for t_idx, pred_box in enumerate(predictions):
                if t_idx in matched_tracks:
                    continue
                iou = compute_iou(pred_box, det_box)
                if iou >= best_iou:
                    best_iou = iou
                    best_t_idx = t_idx

            if best_t_idx != -1:
                trk = self.tracks[best_t_idx]
                trk.update(np.asarray(det_box, dtype=np.float32), det_label, det_gen)
                matched_tracks.add(best_t_idx)
                matched_dets.add(d_idx)

                if trk.hits >= self.min_hits and not trk.committed_to_tx:
                    trk.committed_to_tx = True
                    newly_verified.append(trk)

        surviving_tracks: List[TrackedCurrency] = []
        for t_idx, trk in enumerate(self.tracks):
            if t_idx not in matched_tracks:
                trk.missed += 1
            if trk.missed <= self.max_missed:
                surviving_tracks.append(trk)
        self.tracks = surviving_tracks

        for d_idx, (det_box, det_label, det_gen) in enumerate(detections):
            if d_idx not in matched_dets:
                self.tracks.append(
                    TrackedCurrency(
                        track_id=self._next_id,
                        label=det_label,
                        is_genuine=bool(det_gen),
                        bbox=np.asarray(det_box, dtype=np.float32),
                    )
                )
                self._next_id += 1

        return newly_verified