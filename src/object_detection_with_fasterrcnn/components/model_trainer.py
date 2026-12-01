import os
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision

from object_detection_with_fasterrcnn.components.dataset import GunDetectionDataset, detection_collate
from object_detection_with_fasterrcnn.components.model_factory import build_model
from object_detection_with_fasterrcnn.constants import NUM_CLASSES
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.entity.artifact_entity import ModelTrainingArtifact
from object_detection_with_fasterrcnn.entity.config_entity import ModelTrainingConfig
from object_detection_with_fasterrcnn.logger.logger import get_logger
from object_detection_with_fasterrcnn.tracking.tracker import ExperimentTracker, NullTracker
from object_detection_with_fasterrcnn.utils.common import write_json
from object_detection_with_fasterrcnn.utils.torch_utils import (
    make_generator,
    seed_everything,
    seed_worker,
    select_device,
)
from object_detection_with_fasterrcnn.utils.training_utils import EarlyStopping, warmup_cosine_factor
from object_detection_with_fasterrcnn.utils.transforms import build_transforms

logger = get_logger(__name__)

MONITOR_METRIC = "map"  # COCO mAP@[0.5:0.95] on val: rewards precise boxes, not just hits
LOSS_KEYS = ("loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg")
EVAL_KEYS = ("map", "map_50", "map_75", "mar_100")

Target = dict[str, torch.Tensor]


def _to_device(
    images: list[torch.Tensor], targets: list[Target], device: torch.device
) -> tuple[list[torch.Tensor], list[Target]]:
    images = [image.to(device, non_blocking=True) for image in images]
    targets = [{key: value.to(device, non_blocking=True) for key, value in t.items()} for t in targets]
    return images, targets


def _save_atomic(payload: dict[str, Any], path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    except (OSError, RuntimeError) as e:
        tmp_path.unlink(missing_ok=True)
        raise CustomException(f"Failed to save checkpoint {path}: {e}", e) from e


class ModelTrainer:
    def __init__(
        self,
        config: ModelTrainingConfig,
        model_kwargs: dict[str, Any] | None = None,
        tracker: ExperimentTracker | None = None,
    ) -> None:
        self.config = config
        self.model_kwargs = model_kwargs or {}  # e.g. min_size/max_size; tests use tiny values
        self.tracker = tracker
        if self.tracker is None:
            self.tracker = NullTracker()
        self.device = select_device(config.device)
        self.use_amp = config.amp and self.device.type == "cuda"  # AMP only helps on GPU

    # ---------------- setup ----------------

    def _params_for_tracking(self) -> dict[str, Any]:
        aug = self.config.augmentation
        return {
            "backbone": self.config.backbone,
            "pretrained": self.config.pretrained,
            "epochs": self.config.epochs,
            "batch_size": self.config.batch_size,
            "learning_rate": self.config.learning_rate,
            "momentum": self.config.momentum,
            "weight_decay": self.config.weight_decay,
            "warmup_epochs": self.config.warmup_epochs,
            "patience": self.config.patience,
            "grad_clip_norm": self.config.grad_clip_norm,
            "amp": self.config.amp,
            "seed": self.config.seed,
            "deterministic": self.config.deterministic,
            "aug_horizontal_flip_p": aug.horizontal_flip_p,
            "aug_brightness_contrast_p": aug.brightness_contrast_p,
            "aug_min_visibility": aug.min_visibility,
        }

    def _log_epoch_metrics(self, row: dict[str, Any], step: int | None = None) -> None:
        epoch = row["epoch"]
        for key, value in row.items():
            if key == "epoch":
                continue
            elif key in EVAL_KEYS:
                name = f"val_{key}"
            elif key == "seconds":
                name = "epoch_seconds"
            else:
                name = key
            self.tracker.log_metric(name=name, value=float(value), step=epoch)

    def _log_final_metrics(self, summary: dict[str, Any]) -> None:
        final_metrics: dict[str, float] = {
            "best_epoch": float(summary["best_epoch"]),
            "epochs_trained": float(summary["epochs_trained"]),
            "train_minutes": float(summary["train_minutes"]),
            "best_val_map": float(summary["best_map"]),
            "best_val_map_50": float(summary["best_map_50"]),
            "best_val_map_75": float(summary["best_map_75"]),
            "stopped_early": 1.0 if summary["stopped_early"] else 0.0,
        }
        for name, value in final_metrics.items():
            self.tracker.log_metric(name, value)

    def _log_artifact(self, local_path: Path | str, artifact_path: str | None = None) -> None:
        self.tracker.log_artifact(local_path=local_path, artifact_path=artifact_path)

    def _build_loaders(self) -> tuple[DataLoader, DataLoader]:
        c = self.config
        train_dataset = GunDetectionDataset(
            c.train_file, c.raw_data_dir, build_transforms(train=True, aug=c.augmentation)
        )
        val_dataset = GunDetectionDataset(c.val_file, c.raw_data_dir, build_transforms(train=False, aug=c.augmentation))

        common: dict[str, Any] = {
            "batch_size": c.batch_size,
            "num_workers": c.num_workers,
            "collate_fn": detection_collate,
            "pin_memory": self.device.type == "cuda",
            "worker_init_fn": seed_worker,
            "persistent_workers": c.num_workers > 0,
        }
        train_loader = DataLoader(train_dataset, shuffle=True, generator=make_generator(c.seed), **common)
        val_loader = DataLoader(val_dataset, shuffle=False, **common)
        logger.info(f"Loaded {len(train_dataset)} train / {len(val_dataset)} val samples")
        return train_loader, val_loader

    def _build_optimizer(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.SGD(
            params,
            lr=self.config.learning_rate,
            momentum=self.config.momentum,
            weight_decay=self.config.weight_decay,
        )

    def _build_scheduler(
        self, optimizer: torch.optim.Optimizer, steps_per_epoch: int
    ) -> torch.optim.lr_scheduler.LambdaLR:
        total_steps = self.config.epochs * steps_per_epoch
        warmup_steps = self.config.warmup_epochs * steps_per_epoch
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: warmup_cosine_factor(step, warmup_steps, total_steps)
        )

    # ---------------- one epoch ----------------

    def _train_one_epoch(
        self,
        model: torch.nn.Module,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LambdaLR,
        scaler: torch.amp.GradScaler,
        epoch: int,
    ) -> dict[str, float]:
        model.train()
        totals = dict.fromkeys((*LOSS_KEYS, "loss"), 0.0)

        for step, (images, targets) in enumerate(loader, start=1):
            images, targets = _to_device(images, targets, self.device)

            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                loss_dict = model(images, targets)  # train mode: returns losses
                loss = sum(loss_dict.values())

            if not torch.isfinite(loss):
                parts = {key: round(value.item(), 4) for key, value in loss_dict.items()}
                raise CustomException(
                    f"Non-finite loss at epoch {epoch}, step {step}: {parts}. Try a lower learning_rate."
                )

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if self.config.grad_clip_norm > 0:
                scaler.unscale_(optimizer)  # clip real gradients, not AMP-scaled ones
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.config.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()  # per step: the schedule is defined in steps

            totals["loss"] += loss.item()
            for key in LOSS_KEYS:
                totals[key] += loss_dict[key].item()

        return {key: value / len(loader) for key, value in totals.items()}

    @torch.inference_mode()
    def _evaluate(self, model: torch.nn.Module, loader: DataLoader) -> dict[str, float]:
        model.eval()  # eval mode: returns predictions, not losses
        metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")

        for images, targets in loader:
            images = [image.to(self.device, non_blocking=True) for image in images]
            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                outputs = model(images)
            predictions = [
                {"boxes": o["boxes"].float().cpu(), "scores": o["scores"].float().cpu(), "labels": o["labels"].cpu()}
                for o in outputs
            ]
            ground_truth = [{"boxes": t["boxes"], "labels": t["labels"]} for t in targets]
            metric.update(predictions, ground_truth)

        result = metric.compute()
        return {key: float(result[key]) for key in EVAL_KEYS}

    # ---------------- checkpoints ----------------

    def _model_payload(self, model: torch.nn.Module, epoch: int, metrics: dict[str, float]) -> dict[str, Any]:
        """Everything inference needs to rebuild the model."""
        return {
            "model_state_dict": model.state_dict(),
            "backbone": self.config.backbone,
            "num_classes": NUM_CLASSES,
            "model_kwargs": self.model_kwargs,
            "epoch": epoch,
            "metrics": metrics,
        }

    # ---------------- main ----------------

    def initiate_model_training(self) -> ModelTrainingArtifact:
        c = self.config
        seed_everything(c.seed, c.deterministic)
        self.tracker.log_params(self._params_for_tracking())
        logger.info(f"Training {c.backbone} on {self.device} (amp={self.use_amp}) for up to {c.epochs} epochs")

        train_loader, val_loader = self._build_loaders()
        model = build_model(c.backbone, NUM_CLASSES, c.pretrained, **self.model_kwargs).to(self.device)
        optimizer = self._build_optimizer(model)
        scheduler = self._build_scheduler(optimizer, steps_per_epoch=len(train_loader))
        scaler = torch.amp.GradScaler(self.device.type, enabled=self.use_amp)
        stopper = EarlyStopping(patience=c.patience)

        history: list[dict[str, Any]] = []
        run_start = time.perf_counter()

        for epoch in range(1, c.epochs + 1):
            epoch_start = time.perf_counter()
            lr = optimizer.param_groups[0]["lr"]

            train_losses = self._train_one_epoch(model, train_loader, optimizer, scheduler, scaler, epoch)
            val_metrics = self._evaluate(model, val_loader)

            row = {"epoch": epoch, "lr": lr, **train_losses, **val_metrics}
            row["seconds"] = round(time.perf_counter() - epoch_start, 1)
            history.append(row)
            self._log_epoch_metrics(row=row)
            write_json(c.history_file, history)  # every epoch: watchable, survives crashes

            improved = stopper.step(val_metrics[MONITOR_METRIC], epoch)
            if improved:
                _save_atomic(self._model_payload(model, epoch, val_metrics), c.best_model_file)
            _save_atomic(
                {
                    **self._model_payload(model, epoch, val_metrics),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "best_map": stopper.best,
                    "best_epoch": stopper.best_epoch,
                },
                c.last_checkpoint_file,
            )

            logger.info(
                f"Epoch {epoch}/{c.epochs} | loss {train_losses['loss']:.4f} | "
                f"val mAP {val_metrics['map']:.4f} mAP@0.5 {val_metrics['map_50']:.4f} | "
                f"lr {lr:.2e} | {row['seconds']}s" + (" | new best" if improved else "")
            )
            if stopper.should_stop:
                logger.info(f"Early stopping: no improvement for {c.patience} epochs (best epoch {stopper.best_epoch})")
                break

        if stopper.best_epoch is None:
            raise CustomException("Training finished without a single valid validation mAP")

        best = history[stopper.best_epoch - 1]
        summary = {
            "best_epoch": stopper.best_epoch,
            "best_map": best["map"],
            "best_map_50": best["map_50"],
            "best_map_75": best["map_75"],
            "epochs_trained": len(history),
            "stopped_early": len(history) < c.epochs,
            "train_minutes": round((time.perf_counter() - run_start) / 60, 2),
            "backbone": c.backbone,
            "device": str(self.device),
        }
        write_json(c.metrics_file, summary)
        self._log_final_metrics(summary)
        self._log_artifact(c.best_model_file, artifact_path="model")
        self._log_artifact(c.history_file, artifact_path="training")
        self._log_artifact(c.metrics_file, artifact_path="training")

        logger.info(f"Training done: best val mAP {summary['best_map']:.4f} at epoch {summary['best_epoch']}")

        return ModelTrainingArtifact(
            best_model_file=c.best_model_file,
            last_checkpoint_file=c.last_checkpoint_file,
            metrics_file=c.metrics_file,
            history_file=c.history_file,
            best_epoch=stopper.best_epoch,
            best_map=best["map"],
            epochs_trained=len(history),
        )
