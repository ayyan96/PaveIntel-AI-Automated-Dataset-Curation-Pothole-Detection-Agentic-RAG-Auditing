"""Train the recovered custom detector from scratch on a seeded split."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from collect_and_annotate import validate
from dataset import PotholeDataset, collate
from model import PotholeDetector, decode_predictions
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.ops import complete_box_iou_loss
from torchvision.utils import draw_bounding_boxes


def detector_loss(pred, targets, anchors, size):
    decoded, _ = decode_predictions(pred, anchors, size)
    gh, gw = pred.shape[1:3]
    labels = torch.zeros_like(pred[..., 4])
    locations, actual = [], []
    for batch, boxes in enumerate(targets):
        occupied = set()
        for box in boxes:
            wh = box[2:] - box[:2]
            center = (box[:2] + box[2:]) / 2
            x = min(gw - 1, int(center[0] * gw / size))
            y = min(gh - 1, int(center[1] * gh / size))
            inter = torch.minimum(anchors, wh.to(anchors.device)).prod(1)
            iou = inter / (anchors.prod(1) + wh.prod().item() - inter)
            for anchor in iou.argsort(descending=True).tolist():
                loc = (batch, y, x, anchor)
                if loc not in occupied:
                    occupied.add(loc)
                    locations.append(loc)
                    actual.append(box)
                    labels[loc] = 1
                    break
    positive = labels.bool()
    logits = pred[..., 4]
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    focal = (1 - torch.exp(-bce)).square() * bce
    obj = focal[positive].sum() / positive.sum().clamp_min(1)
    obj += 0.5 * focal[~positive].sum() / (~positive).sum().clamp_min(1)
    if locations:
        box_loss = complete_box_iou_loss(
            decoded[tuple(zip(*locations))],
            torch.stack(actual).to(pred.device),
            reduction="mean",
        )
        return 5 * box_loss + obj
    return obj


def epoch(model, loader, anchors, size, device, optimizer=None):
    model.train(optimizer is not None)
    total = 0
    with torch.set_grad_enabled(optimizer is not None):
        for images, targets in loader:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            loss = detector_loss(model(images.to(device)), targets, anchors, size)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total += loss.item() * len(images)
    return total / len(loader.dataset)


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    coco = json.loads((args.data / "annotations.json").read_text(encoding="utf-8-sig"))
    validate(coco, args.data / "images")
    ids = sorted(i["id"] for i in coco["images"])
    random.shuffle(ids)
    if len(ids) < 3 or args.size < 32 or args.size % 32 or args.epochs < 1:
        raise ValueError(
            "Need at least three images, positive epochs and a multiple-of-32 size"
        )
    holdout = max(1, len(ids) // 10)
    splits = dict(
        test=ids[:holdout],
        validation=ids[holdout : 2 * holdout],
        train=ids[2 * holdout :],
    )
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "split.json").write_text(json.dumps(splits))
    loaders = {
        name: DataLoader(
            PotholeDataset(args.data, set(splits[name]), name == "train", args.size),
            batch_size=args.batch,
            shuffle=name == "train",
            collate_fn=collate,
        )
        for name in ("train", "validation")
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PotholeDetector().to(device)
    config = json.loads(
        (Path(__file__).parent / "reference_run/anchors.json").read_text()
    )
    anchors = (
        torch.tensor(config["anchors"], device=device)
        * args.size
        / config["image_size"]
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2)
    best, stale, history = float("inf"), 0, []
    with SummaryWriter(str(args.out / "tensorboard")) as writer:
        for i in range(1, args.epochs + 1):
            train_loss = epoch(
                model, loaders["train"], anchors, args.size, device, optimizer
            )
            val_loss = epoch(model, loaders["validation"], anchors, args.size, device)
            row = dict(
                epoch=i,
                train_loss=train_loss,
                val_loss=val_loss,
                learning_rate=optimizer.param_groups[0]["lr"],
            )
            print(row, flush=True)
            history.append(row)
            (args.out / "training_metrics.json").write_text(
                json.dumps(history, indent=2, allow_nan=False)
            )
            writer.add_scalars("loss", {"train": train_loss, "validation": val_loss}, i)
            image, boxes = loaders["train"].dataset[0]
            writer.add_image(
                "augmented_training_example",
                draw_bounding_boxes((255 * image).byte(), boxes),
                i,
            )
            scheduler.step(val_loss)
            if val_loss < best:
                best, stale = val_loss, 0
                torch.save(
                    dict(
                        model_state_dict=model.state_dict(),
                        anchors=anchors.cpu(),
                        image_size=args.size,
                        epoch=i,
                        num_anchors=len(anchors),
                        confidence_threshold=0.9,
                        nms_threshold=0.45,
                    ),
                    args.out / "best.pt",
                )
            else:
                stale += 1
                if stale >= args.patience:
                    break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/training"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())
