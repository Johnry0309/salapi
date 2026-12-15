import numpy as np
import torch

from salapi.ml_pipeline.model import CURRENCY_CLASSES, MultiTaskUncertaintyLoss, SalapiMultiTaskNet
from salapi.tracking_tx.tracker import CurrencySpatialTemporalTracker, non_max_suppression
from salapi.tracking_tx.transaction import TransactionState


def test_multitask_model_and_loss():
    model = SalapiMultiTaskNet(num_classes=len(CURRENCY_CLASSES))
    criterion = MultiTaskUncertaintyLoss()

    x = torch.randn(2, 3, 224, 224)
    boxes, cls_logits, auth_logit = model(x)

    assert boxes.shape == (2, 4)
    assert cls_logits.shape == (2, len(CURRENCY_CLASSES))
    assert auth_logit.shape == (2,)

    loss, stats = criterion(
        boxes,
        torch.rand(2, 4),
        cls_logits,
        torch.randint(0, len(CURRENCY_CLASSES), (2,)),
        auth_logit,
        torch.randint(0, 2, (2,)),
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert "loss_total" in stats


def test_tracker_commits_after_k_frames_without_duplicates():
    tracker = CurrencySpatialTemporalTracker(iou_threshold=0.4, min_consecutive_frames=5)
    tx = TransactionState()
    tx.set_purchase_amount(120.0)

    base_box = np.array([20.0, 20.0, 120.0, 120.0], dtype=np.float32)
    committed_messages = []

    for frame_idx in range(8):
        shifted = base_box + frame_idx * 1.5
        verified = tracker.step([(shifted, "100_paper", True)])
        for item in verified:
            committed_messages.append(tx.ingest_verified_track(item))

    assert len(committed_messages) == 1
    assert tx.total_cash() == 100.0
    assert tx.change_due() == -20.0


def test_nms_and_counterfeit_alert():
    box_a = np.array([10.0, 10.0, 100.0, 100.0], dtype=np.float32)
    box_b = np.array([12.0, 12.0, 102.0, 102.0], dtype=np.float32)
    nms_out = non_max_suppression(
        [(box_a, "1000_paper", False, 0.9), (box_b, "1000_paper", False, 0.7)],
        iou_threshold=0.5,
    )
    assert len(nms_out) == 1

    tracker = CurrencySpatialTemporalTracker(iou_threshold=0.4, min_consecutive_frames=5)
    tx = TransactionState()
    for _ in range(5):
        for v in tracker.step([(box_a, "1000_paper", False)]):
            msg = tx.ingest_verified_track(v)

    assert tx.counterfeit_alerts == 1
    assert tx.total_cash() == 0.0
    assert "counterfeit" in msg.lower()