import json
import math
import statistics
from pathlib import Path


def load_inputs(root):
    root = Path(root)
    coco = json.loads((root / "annotations.json").read_text(encoding="utf-8-sig"))
    raw = json.loads((root / "training_metrics.json").read_text(encoding="utf-8-sig"))
    for key in ("images", "annotations", "categories"):
        if not isinstance(coco.get(key), list):
            raise ValueError(f"COCO requires list: {key}")
    if isinstance(raw, dict):
        raw = raw.get("history", raw.get("metrics", raw))
    if isinstance(raw, dict):
        columns = {k: v for k, v in raw.items() if isinstance(v, list)}
        if not columns or len({len(v) for v in columns.values()}) != 1:
            raise ValueError(
                "Metrics must be epoch records or equal-length metric arrays"
            )
        raw = [
            dict(epoch=i + 1, **{k: v[i] for k, v in columns.items() if k != "epoch"})
            | ({"epoch": columns["epoch"][i]} if "epoch" in columns else {})
            for i in range(len(next(iter(columns.values()))))
        ]
    if not isinstance(raw, list) or not all(isinstance(r, dict) for r in raw):
        raise ValueError("Metrics must contain epoch records")
    return coco, raw


def number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


class Auditor:
    def __init__(self, coco, metrics):
        self.coco, self.metrics = coco, metrics
        self.images = {i["id"]: i for i in coco["images"]}
        self.annotations = coco["annotations"]
        self.categories = {c["id"]: c["name"] for c in coco["categories"]}

    def _check(self, a):
        issues = []
        image = self.images.get(a.get("image_id"))
        b = a.get("bbox")
        if image is None:
            issues.append("unknown image ID")
        if a.get("category_id") not in self.categories:
            issues.append("unknown category ID")
        if not isinstance(b, list) or len(b) != 4 or not all(number(v) for v in b):
            return issues + ["bbox must contain four finite numbers"], None
        x, y, w, h = b
        if w <= 0 or h <= 0:
            issues.append("non-positive dimensions")
        if x < 0 or y < 0:
            issues.append("negative origin")
        if image:
            iw, ih = image.get("width"), image.get("height")
            if not all(number(v) and v > 0 for v in (iw, ih)):
                issues.append("invalid image dimensions")
            elif x + w > iw + 1e-6 or y + h > ih + 1e-6:
                issues.append("outside image bounds")
        area = w * h
        return issues, area

    def _ref(self, a):
        return {
            "annotation_id": a.get("id"),
            "image_id": a.get("image_id"),
            "file_name": self.images.get(a.get("image_id"), {}).get("file_name"),
            "bbox": a.get("bbox"),
        }

    def get_dataset_statistics(self):
        """Count all images, annotations, pothole annotations and annotations by category."""
        counts = {str(k): {"name": v, "count": 0} for k, v in self.categories.items()}
        for a in self.annotations:
            k = str(a.get("category_id"))
            counts.setdefault(k, {"name": "unknown", "count": 0})["count"] += 1
        return {
            "images": len(self.coco["images"]),
            "annotations": len(self.annotations),
            "pothole_annotations": sum(
                v["count"] for v in counts.values() if "pothole" in v["name"].lower()
            ),
            "categories": counts,
            "unique_image_ids": len(self.images),
            "unique_annotation_ids": len({a.get("id") for a in self.annotations}),
        }

    def find_small_bounding_boxes(self, relative_threshold: float = 0.005):
        """Find valid boxes smaller than a fraction of image area; 0.005 means 0.5 percent."""
        if not 0 < relative_threshold <= 1:
            return {"error": "threshold must be in (0, 1]"}
        rows = []
        skipped = 0
        for a in self.annotations:
            issues, area = self._check(a)
            if issues:
                skipped += 1
                continue
            im = self.images[a["image_id"]]
            ratio = area / (im["width"] * im["height"])
            if ratio < relative_threshold:
                rows.append(
                    self._ref(a) | {"area_px2": area, "relative_percent": 100 * ratio}
                )
        return {
            "threshold_percent": 100 * relative_threshold,
            "count": len(rows),
            "skipped_invalid": skipped,
            "flagged": rows,
        }

    def calculate_average_bbox_area(self):
        """Calculate exact mean bounding box area in square pixels over geometrically valid annotations."""
        areas = [
            area
            for a in self.annotations
            for issues, area in [self._check(a)]
            if not issues
        ]
        return {
            "average_area_px2": statistics.mean(areas) if areas else None,
            "valid_count": len(areas),
            "excluded_count": len(self.annotations) - len(areas),
        }

    def find_invalid_bounding_boxes(self):
        """Find invalid coordinates, dimensions, references and inconsistent bbox-only stored areas."""
        rows = []
        for a in self.annotations:
            issues, area = self._check(a)
            if area is not None and not a.get("segmentation"):
                stored = a.get("area")
                if not number(stored) or not math.isclose(
                    stored, area, rel_tol=1e-4, abs_tol=0.01
                ):
                    issues.append("bbox-only stored area missing or inconsistent")
            if issues:
                rows.append(self._ref(a) | {"issues": issues})
        return {"count": len(rows), "flagged": rows}

    def find_unannotated_images(self):
        """Find images without any annotation records; absence may be intentional."""
        seen = {a.get("image_id") for a in self.annotations}
        rows = [
            {"image_id": i, "file_name": v.get("file_name")}
            for i, v in self.images.items()
            if i not in seen
        ]
        return {"count": len(rows), "images": rows}

    def analyze_training_metrics(self):
        """Compare training and validation loss and flag possible overfitting after best validation epoch."""
        rows = []
        for i, r in enumerate(self.metrics):
            t = r.get("train_loss", r.get("training_loss", r.get("loss")))
            v = r.get("val_loss", r.get("validation_loss"))
            e = r.get("epoch", i + 1)
            if number(t) and number(v) and number(e):
                rows.append((e, t, v))
        rows.sort()
        if len(rows) < 3:
            return {"status": "insufficient paired losses", "paired_epochs": len(rows)}
        best = min(range(len(rows)), key=lambda i: rows[i][2])
        b = rows[best]
        last = rows[-1]
        flag = len(rows) - best - 1 >= 2 and last[1] < b[1] and last[2] > b[2]
        return {
            "paired_epochs": len(rows),
            "best_validation_epoch": b[0],
            "best_validation_loss": b[2],
            "final_epoch": last[0],
            "final_train_loss": last[1],
            "final_validation_loss": last[2],
            "train_loss_change_after_best": last[1] - b[1],
            "validation_loss_change_after_best": last[2] - b[2],
            "possible_overfitting": flag,
            "rule": "At least two later epochs, lower final train loss and higher final validation loss than best validation epoch. Heuristic, not proof.",
        }
