"""COCO box-only dataset. Split original photos before online augmentation."""

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def transform(image, boxes, size, augment):
    h, w = image.shape[:2]
    # Coordinates use continuous image edges. Reflect about the resized image center.
    matrix = np.array([[size / w, 0, 0], [0, size / h, 0], [0, 0, 1]], dtype=float)
    if augment:
        scale = np.random.uniform(0.85, 1.1)
        flip = -1 if np.random.random() < 0.5 else 1
        shift = np.random.uniform(-0.05, 0.05, 2) * size
        sx, sy = scale * flip, scale
        affine = np.array(
            [
                [sx, 0, (1 - sx) * size / 2 + shift[0]],
                [0, sy, (1 - sy) * size / 2 + shift[1]],
                [0, 0, 1],
            ]
        )
        matrix = affine @ matrix
    # OpenCV locates pixel centers at integer coordinates.
    raster = matrix[:2].copy()
    raster[:, 2] += matrix[:2, :2] @ np.array([0.5, 0.5]) - 0.5
    rgb = cv2.warpAffine(image, raster, (size, size))
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    corners = boxes.reshape(-1, 2, 2)
    coords = (corners @ matrix[:2, :2].T + matrix[:2, 2]).clip(0, size)
    lo, hi = coords.min(axis=1), coords.max(axis=1)
    boxes = np.concatenate([lo, hi], axis=1)[(hi > lo).all(axis=1)]
    tensor = (
        torch.from_numpy(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float()
        / 255
    )
    return tensor, torch.tensor(boxes, dtype=torch.float32)


class PotholeDataset(Dataset):
    def __init__(self, root, ids, augment=False, size=640):
        self.root = Path(root)
        coco = json.loads(
            (self.root / "annotations.json").read_text(encoding="utf-8-sig")
        )
        self.images = [r for r in coco["images"] if r["id"] in ids]
        self.boxes = defaultdict(list)
        for ann in coco["annotations"]:
            x, y, w, h = ann["bbox"]
            self.boxes[ann["image_id"]].append([x, y, x + w, y + h])
        self.augment, self.size = augment, size

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        row = self.images[index]
        image = cv2.imread(
            str(self.root / "images" / row["file_name"]),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
        )
        if image is None or image.shape[:2] != (row["height"], row["width"]):
            raise ValueError(f"Image missing or dimensions differ: {row['file_name']}")
        return transform(image, self.boxes[row["id"]], self.size, self.augment)


def collate(batch):
    images, boxes = zip(*batch)
    return torch.stack(images), boxes
