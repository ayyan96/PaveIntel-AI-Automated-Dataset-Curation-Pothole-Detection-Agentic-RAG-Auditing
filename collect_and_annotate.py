"""Collect high-resolution Commons images and produce validated COCO boxes."""

import argparse
import hashlib
import io
import json
import os
import time
from pathlib import Path
from urllib.parse import urlencode

from PIL import Image, ImageOps

AGENT = (
    "PotholeDatasetAuditor/1.0 (research dataset; https://www.kaggle.com/ayyanpasware)"
)


def collect(root, count, query):
    from playwright.sync_api import TimeoutError as PlaywrightTimeout
    from playwright.sync_api import sync_playwright

    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "sources.json"
    sources = json.loads(manifest.read_text()) if manifest.exists() else {}
    visited = {item["url"] for item in sources.values()}
    continuation = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=os.getenv("PLAYWRIGHT_CHANNEL") or None)
        page = browser.new_page(user_agent=os.getenv("COMMONS_USER_AGENT", AGENT))
        while len(sources) < count:
            params = dict(
                action="query",
                generator="search",
                gsrsearch=query,
                gsrnamespace=6,
                gsrlimit=50,
                prop="imageinfo",
                iiprop="url|mime|size",
                iiurlwidth=1280,
                format="json",
                **continuation,
            )
            response = page.goto(
                "https://commons.wikimedia.org/w/api.php?" + urlencode(params)
            )
            if not response.ok:
                raise RuntimeError(f"Commons search returned HTTP {response.status}")
            payload = response.json()
            if "error" in payload:
                raise RuntimeError(payload["error"])
            for item in payload.get("query", {}).get("pages", {}).values():
                info = item["imageinfo"][0]
                if (
                    info["mime"] not in ("image/jpeg", "image/png")
                    or min(info["width"], info["height"]) < 720
                ):
                    continue
                url = info["url"]
                if url in visited:
                    continue
                visited.add(url)
                download = (
                    info.get("thumburl", url)
                    if min(info.get("thumbwidth", 0), info.get("thumbheight", 0)) >= 720
                    else url
                )
                try:
                    result = page.request.get(download, timeout=60000)
                    if result.status == 429:
                        delay = int(result.headers.get("retry-after", "60"))
                        result.dispose()
                        time.sleep(delay)
                        result = page.request.get(download, timeout=60000)
                except PlaywrightTimeout:
                    print(f"Skipping timed-out image: {url}", flush=True)
                    continue
                if not result.ok:
                    print(f"Skipping HTTP {result.status}: {url}", flush=True)
                    result.dispose()
                    continue
                data = result.body()
                result.dispose()
                name = hashlib.sha256(data).hexdigest() + ".jpg"
                if name in sources:
                    continue
                with Image.open(io.BytesIO(data)) as image:
                    ImageOps.exif_transpose(image).convert("RGB").save(
                        root / name, quality=95
                    )
                sources[name] = {"url": url, "page": info["descriptionurl"]}
                temp = manifest.with_suffix(".tmp")
                temp.write_text(json.dumps(sources, indent=2))
                temp.replace(manifest)
                if len(sources) >= count:
                    break
            continuation = payload.get("continue")
            if not continuation:
                break
    if len(sources) < count:
        raise ValueError(
            f"Collected {len(sources)} of {count}. Resume with a broader --query."
        )


def validate(coco, image_dir):
    from audit_tools import Auditor

    audit = Auditor(coco, [])
    stats = audit.get_dataset_statistics()
    if (
        not stats["images"]
        or stats["images"] != stats["unique_image_ids"]
        or stats["annotations"] != stats["unique_annotation_ids"]
    ):
        raise ValueError("Empty image list or duplicate COCO IDs")
    if audit.find_invalid_bounding_boxes()["count"]:
        raise ValueError("Invalid COCO annotation geometry or reference")
    for row in coco["images"]:
        with Image.open(image_dir / row["file_name"]) as im:
            if im.size != (row["width"], row["height"]):
                raise ValueError(f"Incorrect dimensions for image {row['id']}")
            im.verify()
    return stats


def annotate(root, output):
    import torch
    from torchvision.ops import nms
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    model_id = os.getenv("GROUNDING_DINO_MODEL", "IDEA-Research/grounding-dino-tiny")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(model_id)
    model = (
        AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
    )
    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "pothole"}],
    }
    for image_id, path in enumerate(sorted(root.glob("*.jpg")), 1):
        with Image.open(path) as raw:
            image = raw.convert("RGB")
        coco["images"].append(
            dict(
                id=image_id, file_name=path.name, width=image.width, height=image.height
            )
        )
        inputs = processor(images=image, text="pothole.", return_tensors="pt").to(
            device
        )
        with torch.inference_mode():
            result = processor.post_process_grounded_object_detection(
                model(**inputs),
                inputs.input_ids,
                threshold=0.30,
                text_threshold=0.25,
                target_sizes=[(image.height, image.width)],
            )[0]
        boxes, scores = result["boxes"].clone(), result["scores"]
        boxes[:, ::2].clamp_(0, image.width)
        boxes[:, 1::2].clamp_(0, image.height)
        valid = (boxes[:, 2:] > boxes[:, :2]).all(1)
        boxes, scores = boxes[valid], scores[valid]
        for idx in nms(boxes, scores, 0.5):
            x, y, right, bottom = boxes[idx].tolist()
            w, h = right - x, bottom - y
            coco["annotations"].append(
                dict(
                    id=len(coco["annotations"]) + 1,
                    image_id=image_id,
                    category_id=1,
                    bbox=[x, y, w, h],
                    area=w * h,
                    iscrowd=0,
                    score=float(scores[idx]),
                )
            )
    print(validate(coco, root))
    output.write_text(json.dumps(coco), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("collected"))
    parser.add_argument("--query", default="intitle:pothole")
    parser.add_argument("--count", type=int, default=150)
    parser.add_argument(
        "--mode", choices=["all", "collect", "annotate", "validate"], default="all"
    )
    args = parser.parse_args()
    images = args.root / "images"
    annotations = args.root / "annotations.json"
    if args.mode in ("all", "collect"):
        collect(images, args.count, args.query)
    if args.mode in ("all", "annotate"):
        annotate(images, annotations)
    if args.mode == "validate":
        print(validate(json.loads(annotations.read_text(encoding="utf-8-sig")), images))
