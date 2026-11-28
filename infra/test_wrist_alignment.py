import base64
import unittest

import cv2
import mujoco
import numpy as np

from policy.camera_geometry import project
from policy.wrist_alignment import wrist_offset


class WristAlignmentTest(unittest.TestCase):
    def setUp(self):
        from itertools import product

        self.vertices = np.array(list(product((-.030, .030), (-.020, .020), (-.003, .003))))
        coordinates = " ".join(str(x) for x in self.vertices.ravel())
        self.model = mujoco.MjModel.from_xml_string(f"""
            <mujoco>
              <asset><mesh name="part" vertex="{coordinates}"/></asset>
              <worldbody><geom name="part_sample_visual" type="mesh" mesh="part"/></worldbody>
            </mujoco>""")
        self.camera = np.r_[0., 0., 1., np.eye(3).ravel(), 61.1]
        self.prior = np.array([0., 0., .75])

    def offset(self, image):
        encoded, jpeg = cv2.imencode(".jpg", image)
        self.assertTrue(encoded)
        return wrist_offset(self.model, "sample", self.prior, np.eye(3), self.camera,
                            base64.b64encode(jpeg))

    def test_bounded_board_plane_correction(self):
        true_xy = np.array([.007, -.002])
        xy, _ = project(self.vertices + self.prior + np.r_[true_xy, 0.], self.camera)
        rgb = np.zeros((360, 640), np.uint8)
        outline = cv2.convexHull(np.rint(xy * [640, 360] - .5).astype(np.int32))
        cv2.fillConvexPoly(rgb, outline, 200)
        delta = self.offset(rgb)
        self.assertIsNotNone(delta)
        self.assertLessEqual(np.linalg.norm(delta), .00600001)
        self.assertLess(np.linalg.norm(true_xy - delta), .003)

    def test_no_match_on_constant_wrist_image(self):
        self.assertIsNone(self.offset(np.zeros((360, 640), np.uint8)))
