from collections import defaultdict
import math
from pathlib import Path
import warnings

import numpy as np
from sklearn.metrics import f1_score, recall_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from AI_Model.models.deepfake_model import DeepfakeDetectionModel
from AI_Model.models.prototype_classifier import (
    prototype_classification_loss,
    prototype_scores_to_proba,
)

_ALLOWED_SELECTION_METRICS = {
    "video_roc_auc",
    "video_macro_f1",
    "frame_roc_auc",
    "frame_macro_f1",
}


def build_adamw_param_groups(
    model: nn.Module, weight_decay: float = 1e-4
) -> list[dict]:
    """
    Create 2 AdamW parameter groups:
      - Group 1 (weight_decay enabled): Conv2d and Linear weights (ndim >= 2).
      - Group 2 (weight_decay=0.0): biases, BatchNorm params, prototypes,
        log_temperature, and any other non-decay parameters.
    """
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []

    decay_ids: set[int] = set()
    no_decay_ids: set[int] = set()

    for _, module in model.named_modules():
        for param_name, param in module.named_parameters(recurse=False):
            if not param.requires_grad:
                continue
            pid = id(param)
            if pid in decay_ids or pid in no_decay_ids:
                continue

            is_decay_layer = isinstance(module, (nn.Conv2d, nn.Linear))
            is_weight = param_name == "weight" and param.ndim >= 2

            if is_decay_layer and is_weight:
                decay_params.append(param)
                decay_ids.add(pid)
            else:
                no_decay_params.append(param)
                no_decay_ids.add(pid)

    all_trainable = [p for p in model.parameters() if p.requires_grad]
    all_trainable_ids = {id(p) for p in all_trainable}

    assert len(decay_ids & no_decay_ids) == 0, "Parameter appears in both optimizer groups."
    assert (decay_ids | no_decay_ids) == all_trainable_ids, (
        "Optimizer parameter groups do not match all trainable model parameters."
    )
    grouped_numel = sum(p.numel() for p in decay_params) + sum(
        p.numel() for p in no_decay_params
    )
    total_numel = sum(p.numel() for p in all_trainable)
    assert grouped_numel == total_numel, (
        f"Parameter count mismatch: grouped={grouped_numel}, total={total_numel}"
    )

    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def _compute_binary_metrics(
    labels: list[int], fake_probs: list[float], threshold: float = 0.5
) -> dict[str, float | None]:
    preds = [1 if p >= threshold else 0 for p in fake_probs]
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    real_recall = float(recall_score(labels, preds, pos_label=0, zero_division=0))
    fake_recall = float(recall_score(labels, preds, pos_label=1, zero_division=0))
    roc_auc = (
        float(roc_auc_score(labels, fake_probs))
        if len(set(labels)) == 2
        else None
    )
    return {
        "roc_auc": roc_auc,
        "macro_f1": macro_f1,
        "real_recall": real_recall,
        "fake_recall": fake_recall,
    }


def _validate_hyperparameters(
    total_epochs: int,
    learning_rate: float,
    eta_min: float,
    weight_decay: float,
    max_grad_norm: float | None,
    selection_metric: str,
) -> None:
    if isinstance(total_epochs, bool) or not isinstance(total_epochs, int) or total_epochs < 1:
        raise ValueError("total_epochs must be a positive integer.")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(float(learning_rate))
        or float(learning_rate) <= 0.0
    ):
        raise ValueError("learning_rate must be a finite positive number.")
    if (
        isinstance(eta_min, bool)
        or not isinstance(eta_min, (int, float))
        or not math.isfinite(float(eta_min))
        or float(eta_min) < 0.0
        or float(eta_min) > float(learning_rate)
    ):
        raise ValueError("eta_min must be a finite number in [0.0, learning_rate].")
    if (
        isinstance(weight_decay, bool)
        or not isinstance(weight_decay, (int, float))
        or not math.isfinite(float(weight_decay))
        or float(weight_decay) < 0.0
    ):
        raise ValueError("weight_decay must be a finite non-negative number.")
    if max_grad_norm is not None:
        if (
            isinstance(max_grad_norm, bool)
            or not isinstance(max_grad_norm, (int, float))
            or not math.isfinite(float(max_grad_norm))
            or float(max_grad_norm) <= 0.0
        ):
            raise ValueError("max_grad_norm must be None or a finite positive number.")
    if selection_metric not in _ALLOWED_SELECTION_METRICS:
        raise ValueError(
            f"selection_metric must be one of {sorted(_ALLOWED_SELECTION_METRICS)}, "
            f"got '{selection_metric}'."
        )


def validate_one_epoch(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    class_weights: torch.Tensor | None = None,
) -> dict[str, float | None]:
    """
    Standard validation using torch.inference_mode() with a single forward pass
    per batch, sample-weighted loss averaging, and consistent batch-format enforcement.
    NOTE: Do NOT call Grad-CAM inside this function or inside torch.inference_mode().
    """
    model.eval()
    total_val_loss = 0.0
    total_val_samples = 0
    frame_labels: list[int] = []
    frame_fake_probs: list[float] = []

    video_probs: dict[str, list[float]] = defaultdict(list)
    video_labels: dict[str, int] = {}
    expected_batch_len: int | None = None

    with torch.inference_mode():
        for batch in val_loader:
            batch_len = len(batch)
            if batch_len not in (2, 3):
                raise ValueError(f"Expected batch of size 2 or 3, got {batch_len}.")
            if expected_batch_len is None:
                expected_batch_len = batch_len
            elif batch_len != expected_batch_len:
                raise ValueError(
                    f"Inconsistent validation batch format: expected {expected_batch_len} "
                    f"items, got {batch_len}."
                )

            if batch_len == 3:
                images, labels, video_ids = batch
            else:
                images, labels = batch
                video_ids = None

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            batch_size = labels.shape[0]
            if batch_size == 0:
                continue

            scores = model(images)
            loss = prototype_classification_loss(
                scores, labels, class_weights=class_weights
            )
            total_val_loss += loss.item() * batch_size
            total_val_samples += batch_size

            probs = prototype_scores_to_proba(scores)[:, 1].cpu().tolist()
            lbls = labels.cpu().tolist()

            frame_fake_probs.extend(probs)
            frame_labels.extend(lbls)

            if video_ids is not None:
                for vid, prob, lbl in zip(video_ids, probs, lbls):
                    vid_key = str(vid)
                    if vid_key in video_labels and video_labels[vid_key] != lbl:
                        raise ValueError(
                            f"Inconsistent labels for video_id '{vid_key}': "
                            f"{video_labels[vid_key]} vs {lbl}"
                        )
                    video_labels[vid_key] = lbl
                    video_probs[vid_key].append(prob)

    if total_val_samples == 0:
        raise ValueError("val_loader yielded 0 samples.")

    avg_val_loss = total_val_loss / total_val_samples
    frame_metrics = _compute_binary_metrics(frame_labels, frame_fake_probs)

    results: dict[str, float | None] = {
        "val_loss": avg_val_loss,
        "frame_roc_auc": frame_metrics["roc_auc"],
        "frame_macro_f1": frame_metrics["macro_f1"],
        "frame_real_recall": frame_metrics["real_recall"],
        "frame_fake_recall": frame_metrics["fake_recall"],
        "video_roc_auc": None,
        "video_macro_f1": None,
        "video_real_recall": None,
        "video_fake_recall": None,
    }

    if expected_batch_len == 3 and video_probs:
        agg_labels = [video_labels[v] for v in video_probs]
        agg_probs = [float(np.mean(video_probs[v])) for v in video_probs]
        video_metrics = _compute_binary_metrics(agg_labels, agg_probs)
        results["video_roc_auc"] = video_metrics["roc_auc"]
        results["video_macro_f1"] = video_metrics["macro_f1"]
        results["video_real_recall"] = video_metrics["real_recall"]
        results["video_fake_recall"] = video_metrics["fake_recall"]

    return results


def train_model(
    train_loader: DataLoader,
    val_loader: DataLoader,
    model: nn.Module | None = None,
    total_epochs: int = 10,
    learning_rate: float = 3e-4,
    eta_min: float = 1e-6,
    weight_decay: float = 1e-4,
    class_weights: list[float] | torch.Tensor | None = None,
    max_grad_norm: float | None = 1.0,
    selection_metric: str = "video_roc_auc",
    checkpoint_dir: str | Path = "checkpoints",
    resume_path: str | Path | None = None,
    device: torch.device | None = None,
    return_history: bool = False,
):
    """
    Train HybridNet + PrototypeClassifier using pre-built, source-disjoint DataLoaders.

    - `selection_metric` is fixed for the entire run (default: 'video_roc_auc').
    - `total_epochs` is always the total target epoch count. Resuming with a smaller
      `total_epochs` than the checkpoint's original `total_epochs` is rejected.
    - `return_history=False` returns `model` (backward-compatible).
      `return_history=True` returns `(model, history)`.
    """
    _validate_hyperparameters(
        total_epochs=total_epochs,
        learning_rate=learning_rate,
        eta_min=eta_min,
        weight_decay=weight_decay,
        max_grad_norm=max_grad_norm,
        selection_metric=selection_metric,
    )

    if len(train_loader) == 0:
        raise ValueError("train_loader is empty.")
    if len(val_loader) == 0:
        raise ValueError("val_loader is empty.")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if isinstance(train_loader.sampler, WeightedRandomSampler) and class_weights is not None:
        warnings.warn(
            "Both WeightedRandomSampler and class_weights are enabled. "
            "Combining oversampling with class-weighted loss can overcorrect class imbalance. "
            "Keep class_weights=None when using WeightedRandomSampler unless deliberately testing.",
            UserWarning,
            stacklevel=2,
        )

    weight_tensor: torch.Tensor | None = None
    if class_weights is not None:
        weight_tensor = torch.as_tensor(class_weights, dtype=torch.float32, device=device)
        if weight_tensor.ndim != 1 or weight_tensor.numel() != 2:
            raise ValueError("class_weights must be a 1D sequence/tensor of length 2.")
        if not torch.isfinite(weight_tensor).all() or torch.any(weight_tensor <= 0):
            raise ValueError("class_weights must contain finite positive values.")

    if model is None:
        model = DeepfakeDetectionModel()
    model = model.to(device)

    param_groups = build_adamw_param_groups(model, weight_decay=weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_epochs, eta_min=eta_min
    )

    start_epoch = 0
    best_metric: float | None = None
    best_metric_name: str = selection_metric
    history: list[dict] = []

    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location=device, weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError(
                f"Expected checkpoint to be a dict, got {type(checkpoint).__name__}."
            )

        required_keys = {"epoch", "model_state_dict", "optimizer_state_dict"}
        missing_keys = required_keys - set(checkpoint.keys())
        if missing_keys:
            raise ValueError(f"Checkpoint is missing required keys: {sorted(missing_keys)}")

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        start_epoch = int(checkpoint["epoch"]) + 1
        if total_epochs <= start_epoch:
            raise ValueError(
                f"total_epochs ({total_epochs}) must be greater than "
                f"resumed start_epoch ({start_epoch})."
            )

        saved_total_epochs = checkpoint.get("total_epochs")
        if saved_total_epochs is not None and total_epochs < int(saved_total_epochs):
            raise ValueError(
                f"Cannot shorten total_epochs ({total_epochs}) below the checkpoint's "
                f"original total_epochs ({saved_total_epochs})."
            )

        saved_best_metric = checkpoint.get("best_metric")
        saved_metric_name = checkpoint.get("best_metric_name")
        if saved_best_metric is not None and saved_metric_name is None:
            raise ValueError(
                "Checkpoint contains 'best_metric' without 'best_metric_name'; "
                "cannot verify metric compatibility."
            )
        if saved_metric_name is not None and saved_metric_name != selection_metric:
            raise ValueError(
                f"Checkpoint best_metric_name '{saved_metric_name}' does not match "
                f"requested selection_metric '{selection_metric}'."
            )
        best_metric = saved_best_metric
        best_metric_name = selection_metric
        history = list(checkpoint.get("history", []))

        saved_sched = checkpoint.get("scheduler_state_dict")
        if saved_sched is not None and saved_total_epochs == total_epochs:
            scheduler.load_state_dict(saved_sched)
        else:
            remaining_epochs = total_epochs - start_epoch
            for group in optimizer.param_groups:
                group.pop("initial_lr", None)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=remaining_epochs, eta_min=eta_min
            )
            warnings.warn(
                f"Resuming with extended target total_epochs={total_epochs} "
                f"(saved={saved_total_epochs}). Continuing cosine decay smoothly "
                f"from current LR={optimizer.param_groups[0]['lr']:.2e} over "
                f"{remaining_epochs} remaining epochs.",
                UserWarning,
                stacklevel=2,
            )

    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, total_epochs):
        model.train()
        epoch_lr = optimizer.param_groups[0]["lr"]
        total_train_loss = 0.0
        total_train_samples = 0

        for batch_idx, batch in enumerate(train_loader):
            if len(batch) not in (2, 3):
                raise ValueError(f"Expected train batch of size 2 or 3, got {len(batch)}.")
            images, labels = batch[0], batch[1]
            batch_size = labels.shape[0]

            # BatchNorm1d in HybridNet.feature_layer requires >= 2 samples in train mode.
            if batch_size < 2:
                warnings.warn(
                    f"Skipping trailing training batch {batch_idx} with batch_size={batch_size} "
                    f"to avoid BatchNorm1d failure. Consider drop_last=True on train_loader.",
                    UserWarning,
                    stacklevel=2,
                )
                continue

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            scores = model(images)
            loss = prototype_classification_loss(
                scores, labels, class_weights=weight_tensor
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss ({loss.item()}) detected at "
                    f"epoch {epoch + 1}, batch {batch_idx}."
                )

            loss.backward()

            for name, param in model.named_parameters():
                if param.grad is not None and not torch.isfinite(param.grad).all():
                    raise RuntimeError(
                        f"Non-finite gradient detected in '{name}' at "
                        f"epoch {epoch + 1}, batch {batch_idx}."
                    )

            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_grad_norm, error_if_nonfinite=True
                )

            optimizer.step()
            total_train_loss += loss.item() * batch_size
            total_train_samples += batch_size

        if total_train_samples == 0:
            raise RuntimeError(
                f"No valid training batches were processed in epoch {epoch + 1}."
            )

        scheduler.step()
        avg_train_loss = total_train_loss / total_train_samples

        val_metrics = validate_one_epoch(
            model, val_loader, device, class_weights=weight_tensor
        )

        current_metric = val_metrics.get(selection_metric)
        if current_metric is None:
            raise ValueError(
                f"Requested selection_metric '{selection_metric}' could not be computed. "
                f"Ensure val_loader uses return_meta=True (for video metrics) and contains both classes."
            )

        is_best = best_metric is None or current_metric > best_metric
        if is_best:
            best_metric = current_metric

        epoch_record = {
            "epoch": epoch + 1,
            "lr": epoch_lr,
            "train_loss": avg_train_loss,
            **val_metrics,
        }
        history.append(epoch_record)

        print(
            f"Epoch [{epoch + 1}/{total_epochs}] LR: {epoch_lr:.2e} | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_metrics['val_loss']:.4f} | "
            f"Frame AUC: {val_metrics['frame_roc_auc']} | Frame F1: {val_metrics['frame_macro_f1']:.4f} | "
            f"Real Rec: {val_metrics['frame_real_recall']:.4f} | Fake Rec: {val_metrics['frame_fake_recall']:.4f} | "
            f"Video AUC: {val_metrics['video_roc_auc']} | Video F1: {val_metrics['video_macro_f1']}"
        )

        checkpoint_payload = {
            "epoch": epoch,
            "total_epochs": total_epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_metric": best_metric,
            "best_metric_name": best_metric_name,
            "val_metrics": val_metrics,
            "history": history,
        }

        torch.save(checkpoint_payload, ckpt_dir / "last.pt")
        if is_best:
            torch.save(checkpoint_payload, ckpt_dir / "best.pt")

    if return_history:
        return model, history
    return model