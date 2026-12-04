import argparse
import json
from pathlib import Path

import cv2
import torch
from model import PotholeDetector, postprocess_predictions
from torchvision.transforms import ToTensor


class PotholeInference:
    def __init__(self, model_path):

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)

        self.image_size = checkpoint["image_size"]

        self.confidence = checkpoint["confidence_threshold"]

        self.nms_threshold = checkpoint["nms_threshold"]

        self.anchors = torch.as_tensor(
            checkpoint["anchors"], dtype=torch.float32, device=self.device
        )

        self.model = PotholeDetector(num_anchors=checkpoint["num_anchors"]).to(
            self.device
        )

        self.model.load_state_dict(checkpoint["model_state_dict"])

        self.model.eval()

    @torch.inference_mode()
    def predict(self, image_path):

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")

        h, w = image.shape[:2]

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        interpolation = (
            cv2.INTER_AREA
            if self.image_size < w and self.image_size < h
            else cv2.INTER_LINEAR
        )

        resized = cv2.resize(
            rgb, (self.image_size, self.image_size), interpolation=interpolation
        )

        tensor = ToTensor()(resized).unsqueeze(0).to(self.device)

        raw = self.model(tensor)

        prediction = postprocess_predictions(
            raw,
            self.anchors,
            conf_threshold=self.confidence,
            image_size=self.image_size,
            nms_threshold=self.nms_threshold,
        )[0]

        boxes = prediction["boxes"].cpu().clone()
        scores = prediction["scores"].cpu()

        boxes[:, [0, 2]] *= w / self.image_size
        boxes[:, [1, 3]] *= h / self.image_size

        detections = []

        for box, score in zip(boxes, scores):
            detections.append(
                {
                    "class": "pothole",
                    "bbox_xyxy": box.tolist(),
                    "confidence": float(score.item()),
                }
            )

        return {
            "image": str(image_path),
            "detected_potholes": len(detections),
            "detections": detections,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--image", required=True)

    parser.add_argument(
        "--model",
        default=str(
            Path(__file__).parent / "reference_run" / "pothole_detector_final.pth"
        ),
    )

    args = parser.parse_args()

    detector = PotholeInference(args.model)

    result = detector.predict(args.image)

    print(json.dumps(result, indent=4))
