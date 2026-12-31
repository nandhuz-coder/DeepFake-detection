from collections import defaultdict
import math

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def _validate_threshold(threshold: float) -> float:
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(float(threshold))
        or not 0.0 <= float(threshold) <= 1.0
    ):
        raise ValueError("threshold must be a finite number within [0.0, 1.0].")
    return float(threshold)


def _validate_batch_outputs(
    probs: torch.Tensor, labels: torch.Tensor, expected_batch_size: int
) -> tuple[list[float], list[int]]:
    if not isinstance(probs, torch.Tensor) or probs.ndim != 2 or probs.shape != (expected_batch_size, 2):
        raise ValueError(
            f"model.predict_proba() must return shape ({expected_batch_size}, 2), "
            f"got {getattr(probs, 'shape', None)}."
        )
    if not torch.isfinite(probs).all():
        raise ValueError("model.predict_proba() returned NaN or Inf probabilities.")
    if float(probs.min().item()) < 0.0 or float(probs.max().item()) > 1.0:
        raise ValueError("model.predict_proba() returned probabilities outside [0.0, 1.0].")

    if not isinstance(labels, torch.Tensor) or labels.ndim != 1:
        raise ValueError(
            f"labels must be a 1D tensor, got shape {getattr(labels, 'shape', None)}."
        )
    if labels.shape[0] != expected_batch_size:
        raise ValueError(
            f"Batch size mismatch: predictions have {expected_batch_size}, labels have {labels.shape[0]}."
        )
    if labels.is_floating_point() or labels.is_complex() or labels.dtype == torch.bool:
        raise ValueError(f"labels must be an integer tensor, got dtype {labels.dtype}.")
    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError("labels must contain only binary values 0 (Real) and 1 (Fake).")

    return probs[:, 1].cpu().tolist(), labels.cpu().tolist()


def _compute_metrics_dict(
    labels: list[int],
    fake_probabilities: list[float],
    threshold: float = 0.5,
) -> dict:
    if not labels:
        raise ValueError("Cannot compute metrics on an empty sample list.")

    predictions = [1 if p >= threshold else 0 for p in fake_probabilities]
    cm = confusion_matrix(labels, predictions, labels=[0, 1]).tolist()

    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1_score": float(f1_score(labels, predictions, zero_division=0)),
        "macro_f1": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
        "real_recall": float(
            recall_score(labels, predictions, pos_label=0, zero_division=0)
        ),
        "fake_recall": float(
            recall_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "auc": (
            float(roc_auc_score(labels, fake_probabilities))
            if len(set(labels)) == 2
            else None
        ),
        "confusion_matrix": cm,  # [[TN, FP], [FN, TP]]
    }


def evaluate_cross_dataset(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> dict:
    """
    Frame-level evaluation of a trained model on an external dataset
    without updating model parameters.

    Labels: 0 = Real, 1 = Fake.
    Supports 2-item (images, labels) or 3-item (images, labels, video_ids) batches.
    """
    threshold = _validate_threshold(threshold)
    if len(dataloader) == 0:
        raise ValueError("dataloader is empty.")

    was_training = model.training
    model.eval()

    all_labels: list[int] = []
    all_probabilities: list[float] = []

    try:
        with torch.inference_mode():
            for batch in dataloader:
                if len(batch) not in (2, 3):
                    raise ValueError(
                        f"Expected batch of size 2 or 3, got {len(batch)}."
                    )
                images = batch[0].to(device, non_blocking=True)
                labels = batch[1]

                probs_tensor = model.predict_proba(images)
                probs, lbls = _validate_batch_outputs(
                    probs_tensor, labels, images.shape[0]
                )
                all_probabilities.extend(probs)
                all_labels.extend(lbls)
    finally:
        if was_training:
            model.train()

    metrics = _compute_metrics_dict(all_labels, all_probabilities, threshold=threshold)
    metrics["num_frames"] = len(all_labels)
    return metrics


def evaluate_video_level(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> dict:
    """
    Video-level evaluation of a trained model (primary metric for external
    benchmarks such as Celeb-DF).

    Requires dataloader to yield 3-item batches: (images, labels, video_ids)
    (e.g., DeepfakeDataset with return_meta=True).
    Averages frame-level fake probabilities per video_id before computing metrics.
    """
    threshold = _validate_threshold(threshold)
    if len(dataloader) == 0:
        raise ValueError("dataloader is empty.")

    was_training = model.training
    model.eval()

    video_probs: dict[str, list[float]] = defaultdict(list)
    video_labels: dict[str, int] = {}
    total_frames = 0

    try:
        with torch.inference_mode():
            for batch in dataloader:
                if len(batch) != 3:
                    raise ValueError(
                        f"evaluate_video_level requires 3-item batches "
                        f"(images, labels, video_ids), got {len(batch)}."
                    )
                images, labels, video_ids = batch
                images = images.to(device, non_blocking=True)

                probs_tensor = model.predict_proba(images)
                probs, lbls = _validate_batch_outputs(
                    probs_tensor, labels, images.shape[0]
                )

                if len(video_ids) != len(lbls):
                    raise ValueError(
                        f"Batch size mismatch: video_ids has {len(video_ids)}, labels has {len(lbls)}."
                    )

                total_frames += len(lbls)

                for vid, prob, lbl in zip(video_ids, probs, lbls):
                    if vid is None or not isinstance(vid, str) or not vid.strip():
                        raise ValueError(
                            f"Invalid video_id {vid!r}: must be a non-empty string."
                        )
                    vid_key = vid.strip()
                    if vid_key in video_labels and video_labels[vid_key] != lbl:
                        raise ValueError(
                            f"Inconsistent labels for video_id '{vid_key}': "
                            f"{video_labels[vid_key]} vs {lbl}"
                        )
                    video_labels[vid_key] = lbl
                    video_probs[vid_key].append(prob)
    finally:
        if was_training:
            model.train()

    if not video_probs:
        raise ValueError("dataloader yielded 0 samples.")

    agg_labels = [video_labels[v] for v in video_probs]
    agg_probs = [float(np.mean(video_probs[v])) for v in video_probs]

    metrics = _compute_metrics_dict(agg_labels, agg_probs, threshold=threshold)
    metrics["num_videos"] = len(agg_labels)
    metrics["num_frames"] = total_frames
    return metrics