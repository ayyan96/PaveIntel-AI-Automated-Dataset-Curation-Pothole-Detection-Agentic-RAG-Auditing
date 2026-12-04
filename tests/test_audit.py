import unittest

from audit_tools import Auditor


class Tests(unittest.TestCase):
    def setUp(self):
        self.a = Auditor(
            {
                "images": [
                    {"id": 1, "width": 100, "height": 100},
                    {"id": 2, "width": 100, "height": 100},
                ],
                "categories": [{"id": 1, "name": "pothole"}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [0, 0, 2, 2],
                        "area": 4,
                    },
                    {
                        "id": 2,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [90, 90, 20, 20],
                        "area": 400,
                    },
                ],
            },
            [
                {"epoch": i, "train_loss": t, "val_loss": v}
                for i, t, v in [(1, 3, 3), (2, 2, 1), (3, 1, 2), (4, 0.5, 3)]
            ],
        )

    def test_counts(self):
        self.assertEqual(self.a.get_dataset_statistics()["pothole_annotations"], 2)

    def test_small(self):
        self.assertEqual(self.a.find_small_bounding_boxes()["count"], 1)

    def test_invalid(self):
        self.assertEqual(self.a.find_invalid_bounding_boxes()["count"], 1)

    def test_average(self):
        self.assertEqual(self.a.calculate_average_bbox_area()["average_area_px2"], 4)

    def test_missing(self):
        self.assertEqual(self.a.find_unannotated_images()["count"], 1)

    def test_training(self):
        self.assertTrue(self.a.analyze_training_metrics()["possible_overfitting"])
