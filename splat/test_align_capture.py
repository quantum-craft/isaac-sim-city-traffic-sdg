"""Test of the alignment fit without Isaac Sim: a synthetic capture with a known frame.

A flat ground, a car-sized box, some clutter and a ring of 81 cameras are built in a clean frame
(Z up, ground at z = 0, the car along X), then moved into an arbitrary "capture frame" (rotated,
shifted, shrunk). fit() only sees the capture frame and has to find the way back.

    python -m unittest splat/test_align_capture.py        (numpy only)
"""
import os
import runpy
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
align = runpy.run_path(os.path.join(HERE, "align_capture.py"), init_globals={"_NO_MAIN": True})


def look_at(eye, target):
    """Camera-to-world matrix, USD row-vector form: rows are right, up, -forward, position."""
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3], m[3, :3] = r, np.cross(r, f), -f, eye
    return m


def synthetic_capture(seed=1):
    rng = np.random.default_rng(seed)
    # ground: few, large, flat Gaussians
    n = 4000
    ground = np.c_[rng.uniform(-8, 8, (n, 2)), rng.normal(0.0, 0.01, n)]
    g_scale = np.c_[rng.uniform(0.08, 0.25, (n, 2)), np.full(n, 0.005)]
    # car: points on the surface of a 4.6 x 1.8 x 1.4 m box, long axis along X, turned 25 degrees
    m = 6000
    car = rng.uniform(-0.5, 0.5, (m, 3)) * [4.6, 1.8, 1.4]
    face = rng.integers(0, 3, m)
    car[np.arange(m), face] = np.sign(car[np.arange(m), face]) * np.array([2.3, 0.9, 0.7])[face]
    car[:, 2] += 0.75
    yaw = np.radians(25.0)
    heading = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    rot = np.array([[np.cos(yaw), np.sin(yaw), 0], [-np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    car = car @ rot
    c_scale = np.full((m, 3), 0.02)
    # clutter: faint Gaussians floating above the ground
    k = 3000
    clutter = np.c_[rng.uniform(-8, 8, (k, 2)), rng.uniform(0.2, 6.0, k)]
    pos = np.r_[ground, car, clutter]
    scales = np.r_[g_scale, c_scale, np.full((k, 3), 0.1)]
    opacity = np.r_[np.full(n, 0.9), np.full(m, 0.95), rng.uniform(0.05, 0.4, k)]
    # cameras: a ring around the car, hand-held heights, looking at the car
    ang = np.linspace(0, 2 * np.pi, 81, endpoint=False)
    eyes = np.c_[4.5 * np.cos(ang), 4.5 * np.sin(ang), rng.uniform(0.8, 2.0, 81)]
    cams = np.array([look_at(e, np.array([0.0, 0.0, 0.7])) for e in eyes])
    # the arbitrary capture frame: p_capture = scale * (p @ R) + t
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    R = q if np.linalg.det(q) > 0 else -q
    scale, t = 0.92, np.array([1.3, -0.7, 2.1])
    pos_c = scale * (pos @ R) + t
    cams_c = cams.copy()
    cams_c[:, :3, :3] = cams[:, :3, :3] @ R
    cams_c[:, 3, :3] = scale * (cams[:, 3, :3] @ R) + t
    truth = {"up": np.array([0.0, 0.0, 1.0]) @ R, "heading": heading @ R, "origin": t, "scale": scale,
             "ground": slice(0, n)}
    return pos_c, opacity, scales * scale, cams_c, truth


def angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


class AlignmentFit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pos, opacity, scales, cams, cls.truth = synthetic_capture()
        cls.al = align["fit"](cls.pos, opacity, scales, cams)

    def test_up_direction(self):
        self.assertLess(angle_deg(np.array(self.al["up"]), self.truth["up"]), 0.5)

    def test_heading_is_the_cars_long_axis(self):
        a = angle_deg(np.array(self.al["forward"]), self.truth["heading"])
        self.assertLess(min(a, 180.0 - a), 2.0)          # the sign of the axis is FRONT_SIGN's business

    def test_origin_is_under_the_point_the_cameras_look_at(self):
        d = np.linalg.norm(np.array(self.al["origin"]) - self.truth["origin"])
        self.assertLess(d, 0.05)

    def test_frame_is_right_handed_and_orthonormal(self):
        f, l, u = (np.array(self.al[k]) for k in ("forward", "left", "up"))
        self.assertTrue(np.allclose(np.cross(f, l), u, atol=1e-9))
        self.assertTrue(np.allclose([f @ f, l @ l, u @ u, f @ l, f @ u, l @ u], [1, 1, 1, 0, 0, 0], atol=1e-9))

    def test_matrix_puts_the_ground_at_zero_and_scales(self):
        m = np.array(align["matrix_rows"](self.al, scale=1.0 / self.truth["scale"]))
        p = np.c_[self.pos, np.ones(len(self.pos))] @ m
        z = p[self.truth["ground"], 2]
        self.assertLess(abs(float(np.median(z))), 0.01)
        self.assertLess(float(z.std()), 0.02)
        # metres again: the car's box is 1.4 m tall, its top 1.45 m above the ground
        self.assertAlmostEqual(float(p[4000:10000, 2].max()), 1.45, delta=0.03)


if __name__ == "__main__":
    unittest.main()
