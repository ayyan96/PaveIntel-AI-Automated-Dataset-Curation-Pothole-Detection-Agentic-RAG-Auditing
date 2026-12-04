import unittest
from unittest.mock import patch

import numpy as np
import torch
from dataset import transform
from train import detector_loss


class GeometryTests(unittest.TestCase):
    def test_reflection_and_resize(self):
        image = np.zeros((32, 64, 3), dtype=np.uint8)
        image[4:12, 8:20] = 255
        with (
            patch("dataset.np.random.uniform", side_effect=[1, np.zeros(2)]),
            patch("dataset.np.random.random", return_value=0),
        ):
            pixels, boxes = transform(image, [[8, 4, 20, 12]], 64, True)
        torch.testing.assert_close(boxes, torch.tensor([[44.0, 8.0, 56.0, 24.0]]))
        self.assertGreater(pixels[0, 12, 50].item(), 0.99)
        self.assertEqual(pixels[0, 12, 10].item(), 0)

    def test_empty_image_backpropagates(self):
        pred = torch.zeros(1, 2, 2, 1, 5, requires_grad=True)
        loss = detector_loss(pred, [torch.empty(0, 4)], torch.tensor([[12.0, 8.0]]), 64)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertGreater(pred.grad[..., 4].sum().item(), 0)

    def test_collision_uses_second_anchor(self):
        pred = torch.zeros(1, 2, 2, 2, 5, requires_grad=True)
        boxes = torch.tensor([[0.0, 0.0, 14.0, 14.0], [2.0, 2.0, 16.0, 16.0]])
        loss = detector_loss(
            pred, [boxes], torch.tensor([[12.0, 12.0], [22.0, 22.0]]), 64
        )
        loss.backward()
        self.assertTrue((pred.grad[0, 0, 0, :, 4] < 0).all())
