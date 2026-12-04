import torch
import torch.nn as nn
from torchvision.ops import nms

IMAGE_SIZE = 640


# Custom Convolution Block
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x):

        return self.block(x)


# Custom CNN Object Detector
class PotholeDetector(nn.Module):
    def __init__(self, num_anchors=3):

        super().__init__()

        self.num_anchors = num_anchors
        self.num_classes = 1
        self.num_outputs = 5

        self.backbone = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256),
            ConvBlock(256, 512),
        )

        self.neck = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
        )

        self.detection_head = nn.Conv2d(
            in_channels=256,
            out_channels=(self.num_anchors * self.num_outputs),
            kernel_size=1,
        )

    def forward(self, x):

        x = self.backbone(x)

        x = self.neck(x)

        x = self.detection_head(x)

        batch_size, _, height, width = x.shape

        x = x.reshape(batch_size, self.num_anchors, self.num_outputs, height, width)

        x = x.permute(0, 3, 4, 1, 2).contiguous()

        return x


# Bounding Box Decoder
def decode_predictions(predictions, anchors, image_size=640):

    predictions = predictions.float()

    device = predictions.device

    batch_size, gh, gw, na, _ = predictions.shape

    anchors = anchors.to(device=device, dtype=torch.float32).view(1, 1, 1, na, 2)

    stride_x = image_size / gw
    stride_y = image_size / gh

    grid_y, grid_x = torch.meshgrid(
        torch.arange(gh, device=device), torch.arange(gw, device=device), indexing="ij"
    )

    grid = torch.stack([grid_x, grid_y], dim=-1).float().view(1, gh, gw, 1, 2)

    stride = predictions.new_tensor([stride_x, stride_y])

    centers = (torch.sigmoid(predictions[..., :2]) + grid) * stride

    dimensions = torch.exp(predictions[..., 2:4].clamp(-6, 6)) * anchors

    top_left = centers - dimensions / 2

    bottom_right = centers + dimensions / 2

    boxes = torch.cat([top_left, bottom_right], dim=-1)

    objectness = torch.sigmoid(predictions[..., 4])

    return boxes, objectness


# Confidence Filtering and NMS
def postprocess_predictions(
    predictions,
    anchors,
    conf_threshold=0.25,
    nms_threshold=0.45,
    max_detections=100,
    image_size=IMAGE_SIZE,
):

    boxes, scores = decode_predictions(predictions, anchors, image_size)

    results = []

    for batch_idx in range(predictions.shape[0]):
        image_boxes = boxes[batch_idx].reshape(-1, 4)

        image_scores = scores[batch_idx].reshape(-1)

        image_boxes = image_boxes.clamp(min=0, max=image_size)

        valid = (
            (image_boxes[:, 2] > image_boxes[:, 0])
            & (image_boxes[:, 3] > image_boxes[:, 1])
            & torch.isfinite(image_boxes).all(dim=1)
            & torch.isfinite(image_scores)
        )

        keep = valid & (image_scores >= conf_threshold)

        image_boxes = image_boxes[keep]

        image_scores = image_scores[keep]

        keep_indices = nms(image_boxes, image_scores, nms_threshold)[:max_detections]

        image_boxes = image_boxes[keep_indices]

        image_scores = image_scores[keep_indices]

        labels = torch.ones(
            len(image_boxes), dtype=torch.int64, device=image_boxes.device
        )

        results.append({"boxes": image_boxes, "scores": image_scores, "labels": labels})

    return results
