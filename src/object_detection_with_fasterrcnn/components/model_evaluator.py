import shutil
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision

from object_detection_with_fasterrcnn.components.dataset import GunDetectionDataset, detection_collate
from object_detection_with_fasterrcnn.components.model_loader import load_model_for_inference
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.entity.artifact_entity import ModelEvaluationArtifact
from object_detection_with_fasterrcnn.entity.config_entity import ModelEvaluationConfig
from object_detection_with_fasterrcnn.logger.logger import get_logger
from object_detection_with_fasterrcnn.tracking.tracker import ExperimentTracker, NullTracker
from object_detection_with_fasterrcnn.utils.common import write_json
from object_detection_with_fasterrcnn.utils.detection_metrics import match_detections, precision_recall_f1
from object_detection_with_fasterrcnn.utils.low_light import DARK_BLUR_SIGMA, DARK_BRIGHTNESS, DarkenedDataset
from object_detection_with_fasterrcnn.utils.torch_utils import select_device

logger = get_logger(__name__)

GREEN = (0, 200, 0)  # ground truth (BGR)
RED = (0, 0, 255)  # predictions (BGR)
TEST_METRIC_KEYS = (
    "map",
    "map_50",
    "map_75",
    "mar_100",
    "precision",
    "recall",
    "f1",
    "true_positives",
    "false_positives",
    "false_negatives",
)
# The same test images as night cameras would see them: one overall number hides this failure.
DARK_METRIC_KEYS = ("map", "map_50", "precision", "recall", "f1", "false_negatives")


class ModelEvaluator:
    def __init__(self, config: ModelEvaluationConfig, tracker: ExperimentTracker | None = None) -> None:
        self.config = config
        self.device = select_device(config.device)
        self.tracker = tracker
        if self.tracker is None:
            self.tracker = NullTracker()

    def _log_to_tracker(self, metrics: dict[str, Any], failures: list[str]) -> None:
        c = self.config
        passed = not failures

        self.tracker.log_params(
            {
                "score_threshold": c.score_threshold,
                "iou_threshold": c.iou_threshold,
                "min_map_50": c.min_map_50,
                "min_recall": c.min_recall,
                "dark_brightness": metrics["dark"]["brightness"],
                "dark_blur_sigma": metrics["dark"]["blur_sigma"],
            }
        )

        for key in TEST_METRIC_KEYS:
            self.tracker.log_metric(f"test_{key}", float(metrics[key]))
        for key in DARK_METRIC_KEYS:
            self.tracker.log_metric(f"test_dark_{key}", float(metrics["dark"][key]))
        self.tracker.log_metric("gate_passed", 1.0 if passed else 0.0)

        self.tracker.set_tags(
            {
                "gate_passed": "true" if passed else "false",
                "gate_failures": "; ".join(failures) if failures else "none",
            }
        )
        self.tracker.log_artifact(c.metrics_file, artifact_path="evaluation")
        self.tracker.log_artifact(c.predictions_file, artifact_path="evaluation")
        self.tracker.log_artifacts(c.visualizations_dir, artifact_path="evaluation/visualizations")

    @torch.inference_mode()
    def _predict(self, model: torch.nn.Module, loader: DataLoader) -> list[dict[str, Any]]:
        results = []
        for images, targets in loader:
            outputs = model([image.to(self.device) for image in images])
            for output, target in zip(outputs, targets, strict=True):
                results.append(
                    {
                        "image_id": int(target["image_id"]),
                        "gt_boxes": target["boxes"],
                        "gt_labels": target["labels"],
                        "pred_boxes": output["boxes"].float().cpu(),
                        "pred_scores": output["scores"].float().cpu(),
                        "pred_labels": output["labels"].cpu(),
                    }
                )
        return results

    @staticmethod
    def _compute_map(results: list[dict[str, Any]]) -> dict[str, float]:
        # every prediction, no score threshold: mAP sweeps all thresholds itself
        metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
        metric.update(
            [{"boxes": r["pred_boxes"], "scores": r["pred_scores"], "labels": r["pred_labels"]} for r in results],
            [{"boxes": r["gt_boxes"], "labels": r["gt_labels"]} for r in results],
        )
        computed = metric.compute()
        return {key: float(computed[key]) for key in ("map", "map_50", "map_75", "mar_100")}

    def _compute_operating_point(self, results: list[dict[str, Any]]) -> dict[str, float]:
        """Precision/recall at the score threshold the API will use. Adds tp/fp/fn to each result."""
        totals = {"tp": 0, "fp": 0, "fn": 0}
        for r in results:
            keep = r["pred_scores"] >= self.config.score_threshold
            tp, fp, fn = match_detections(
                r["pred_boxes"][keep], r["pred_scores"][keep], r["gt_boxes"], self.config.iou_threshold
            )
            r.update(tp=tp, fp=fp, fn=fn)
            totals["tp"] += tp
            totals["fp"] += fp
            totals["fn"] += fn
        return {
            **precision_recall_f1(totals["tp"], totals["fp"], totals["fn"]),
            "true_positives": totals["tp"],
            "false_positives": totals["fp"],
            "false_negatives": totals["fn"],
        }

    def _evaluate_dark_slice(self, model: torch.nn.Module, dataset: GunDetectionDataset) -> dict[str, Any]:
        """Same images, same boxes, same metric code; only the pixels are darker and blurred."""
        dark = DarkenedDataset(dataset, DARK_BRIGHTNESS, DARK_BLUR_SIGMA)
        loader = DataLoader(dark, batch_size=self.config.batch_size, shuffle=False, collate_fn=detection_collate)
        results = self._predict(model, loader)
        computed = {**self._compute_map(results), **self._compute_operating_point(results)}
        return {
            **{key: computed[key] for key in DARK_METRIC_KEYS},
            "brightness": DARK_BRIGHTNESS,
            "blur_sigma": DARK_BLUR_SIGMA,
            "images_with_no_detection": sum(1 for r in results if r["tp"] + r["fp"] == 0),
        }

    def _quality_gate(self, metrics: dict[str, Any]) -> list[str]:
        failures = []
        if metrics["map_50"] < self.config.min_map_50:
            failures.append(f"map_50 {metrics['map_50']:.4f} < min_map_50 {self.config.min_map_50}")
        if metrics["recall"] < self.config.min_recall:
            failures.append(f"recall {metrics['recall']:.4f} < min_recall {self.config.min_recall}")
        return failures

    def _predictions_payload(self, dataset: GunDetectionDataset, results: list[dict[str, Any]]) -> list[dict]:
        payload = []
        for r in results:
            sample = dataset.samples[r["image_id"]]
            payload.append(
                {
                    "stem": sample["stem"],
                    "image": sample["image"],
                    "gt_boxes": [[round(v, 2) for v in box] for box in r["gt_boxes"].tolist()],
                    "predictions": [
                        {"box": [round(v, 2) for v in box], "score": round(score, 4)}
                        for box, score in zip(r["pred_boxes"].tolist(), r["pred_scores"].tolist(), strict=True)
                    ],
                    "tp": r["tp"],
                    "fp": r["fp"],
                    "fn": r["fn"],
                }
            )
        return payload

    def _draw(self, image: torch.Tensor, result: dict[str, Any]) -> np.ndarray:
        rgb = (image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for box in result["gt_boxes"].tolist():
            cv2.rectangle(canvas, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), GREEN, 2)
        for box, score in zip(result["pred_boxes"].tolist(), result["pred_scores"].tolist(), strict=True):
            if score < self.config.score_threshold:
                continue
            x1, y1, x2, y2 = (int(v) for v in box)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), RED, 2)
            cv2.putText(canvas, f"{score:.2f}", (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 1)
        return canvas

    def _save_visualizations(self, dataset: GunDetectionDataset, results: list[dict[str, Any]]) -> None:
        out_dir = self.config.visualizations_dir
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)

        # the most informative images are the ones the model got most wrong
        worst = sorted(results, key=lambda r: (r["fp"] + r["fn"], r["fn"]), reverse=True)
        for rank, r in enumerate(worst[: self.config.num_visualizations], start=1):
            image, _ = dataset[r["image_id"]]
            stem = dataset.samples[r["image_id"]]["stem"]
            path = out_dir / f"{rank:02d}_{stem}.jpg"
            ok, buffer = cv2.imencode(".jpg", self._draw(image, r))
            if not ok:
                raise CustomException(f"Failed to encode visualization for {stem}")
            buffer.tofile(path)  # instead of cv2.imwrite: works with non-ASCII Windows paths

    def initiate_model_evaluation(self) -> ModelEvaluationArtifact:
        c = self.config
        model, metadata = load_model_for_inference(c.model_file, self.device)
        logger.info(f"Evaluating {metadata['backbone']} from epoch {metadata.get('epoch')} on {self.device}")

        dataset = GunDetectionDataset(c.test_file, c.raw_data_dir, transforms=None)  # no augmentation
        loader = DataLoader(dataset, batch_size=c.batch_size, shuffle=False, collate_fn=detection_collate)

        results = self._predict(model, loader)
        metrics: dict[str, Any] = {
            **self._compute_map(results),
            **self._compute_operating_point(results),
            "score_threshold": c.score_threshold,
            "iou_threshold": c.iou_threshold,
            "num_images": len(results),
            "num_gt_boxes": sum(len(r["gt_boxes"]) for r in results),
            "model_epoch": metadata.get("epoch"),
            "dark": self._evaluate_dark_slice(model, dataset),  # measured, not gated (yet)
        }
        failures = self._quality_gate(metrics)
        metrics["passed"] = not failures
        metrics["gate_failures"] = failures

        # write everything before the gate decides: a failed run must still be inspectable
        write_json(c.predictions_file, self._predictions_payload(dataset, results))
        self._save_visualizations(dataset, results)
        write_json(c.metrics_file, metrics)
        self._log_to_tracker(metrics, failures)

        dark = metrics["dark"]
        logger.info(
            f"Test mAP {metrics['map']:.4f} | mAP@0.5 {metrics['map_50']:.4f} | "
            f"P {metrics['precision']:.3f} R {metrics['recall']:.3f} F1 {metrics['f1']:.3f} "
            f"@ score>={c.score_threshold}"
        )
        logger.info(
            f"Dark slice (x{dark['brightness']}, blur {dark['blur_sigma']}): mAP@0.5 {dark['map_50']:.4f} | "
            f"R {dark['recall']:.3f} | images with no detection: {dark['images_with_no_detection']}/{len(results)}"
        )
        if failures:
            message = f"Model failed the quality gate: {'; '.join(failures)}. See {c.metrics_file}"
            logger.error(message)
            raise CustomException(message)

        return ModelEvaluationArtifact(
            metrics_file=c.metrics_file,
            predictions_file=c.predictions_file,
            visualizations_dir=c.visualizations_dir,
            map=metrics["map"],
            map_50=metrics["map_50"],
            precision=metrics["precision"],
            recall=metrics["recall"],
            dark_map_50=metrics["dark"]["map_50"],
        )
