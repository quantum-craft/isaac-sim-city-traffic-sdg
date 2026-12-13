"""Fit the ground plane and the captured car's axis of a 3D Gaussian splat capture.

A capture comes out of structure-from-motion in its own frame: the origin, the up direction and
(without a calibrated reference) the scale are arbitrary. Before anything simulated can stand in
it, the capture has to be moved into the stage frame: Z up, ground at z = 0, metres.

This script reads the Gaussians and the capture cameras from the sample, fits

  * the up direction and ground height: the plane that holds the most Gaussian area below the
    lowest camera, searched around the mean "up" of the capture cameras, then refined;
  * a horizontal reference: the long axis of the captured car (principal direction of the
    Gaussians at door height around the point the cameras look at); the stage origin is that
    point, dropped onto the ground;

and writes splat/alignment.json, which build_splat_scene.py turns into one transform on the
prim that references the capture. The file is committed, so this script only has to be run again
for another capture.

Run in Isaac Sim (Window > Script Editor):

    import runpy; runpy.run_path(r'<repo>/splat/align_capture.py')

Only numpy is used for the fit, so fit() can also be called outside Isaac Sim on saved arrays.
"""
import json
import os

import numpy as np

SAMPLE = "/Isaac/Samples/Scene_ParticleField/valiant_auto.usdz"   # under the Isaac Sim asset root
GAUSSIANS = "/World/gaussians/NuRec/track_00000_background/background_gaussians"
CAMERA = "/World/rig_trajectories/sensor_rig_0/camera1"
RIG = "/World/rig_trajectories/sensor_rig_0"
FRONT_SIGN = 1.0     # +1 / -1: which end of the fitted axis is the car's front (checked by eye)


def fit(pos, opacity, scales, cam_mats, front_sign=FRONT_SIGN):
    """pos (N,3) world positions, opacity (N,), scales (N,3), cam_mats (M,4,4) camera-to-world
    matrices in USD row-vector form (camera looks down -Z, +Y is up). Returns a dict."""
    pos = np.asarray(pos, np.float64)
    cam_pos = cam_mats[:, 3, :3]
    cam_up = cam_mats[:, 1, :3]
    cam_fwd = -cam_mats[:, 2, :3]
    prior = cam_up.mean(0)
    prior /= np.linalg.norm(prior)

    # the point the cameras look at: closest point to all optical axes (least squares)
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for c, f in zip(cam_pos, cam_fwd):
        P = np.eye(3) - np.outer(f, f)
        A += P
        b += P @ c
    focus = np.linalg.solve(A, b)

    # ground: Gaussians on flat ground are few and large, so weigh each by its area
    s = np.sort(scales, axis=1)
    area = np.minimum(s[:, 1] * s[:, 2], 0.05)
    near = (np.linalg.norm(pos - focus, axis=1) < 6.0) & (opacity > 0.3)
    P, W = pos[near], area[near]
    t1 = np.cross(prior, [1.0, 0.0, 0.0])
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(prior, t1)
    best = (0.0, prior, 0.0)
    for a in np.radians(np.arange(-24.0, 24.01, 1.0)):
        for bb in np.radians(np.arange(-24.0, 24.01, 1.0)):
            n = prior + np.tan(a) * t1 + np.tan(bb) * t2
            n /= np.linalg.norm(n)
            h = P @ n
            top = (cam_pos @ n).min() - 0.1          # the ground is below every camera
            low = h < top
            if low.sum() < 100:
                continue
            hist, edges = np.histogram(h[low], bins=np.arange(h[low].min(), top, 0.02), weights=W[low])
            if len(hist) and hist.max() > best[0]:
                i = int(hist.argmax())
                best = (float(hist[i]), n, float(edges[i]) + 0.01)
    _, n, off = best
    for _ in range(5):                               # refine: weighted plane through the inliers
        inl = np.abs(P @ n - off) < 0.03
        Q, w = P[inl], W[inl][:, None]
        c0 = (Q * w).sum(0) / w.sum()
        n2 = np.linalg.svd((Q - c0) * np.sqrt(w), full_matrices=False)[2][2]
        n = n2 if n2 @ prior > 0 else -n2
        off = float(c0 @ n)
    height = pos @ n - off
    residual = P[inl] @ n - off

    # horizontal reference: the car's long axis at door height
    foot = focus - (focus @ n - off) * n             # focus point dropped onto the ground
    x0 = np.cross(n, [0.0, 0.0, 1.0])
    x0 /= np.linalg.norm(x0)
    y0 = np.cross(n, x0)
    u, v = (pos - foot) @ x0, (pos - foot) @ y0
    solid = opacity > 0.5
    door = solid & (height > 0.55) & (height < 0.95) & (np.hypot(u, v) < 2.6)
    uv = np.stack([u[door], v[door]], 1)
    mid = np.median(uv, 0)
    ax = np.linalg.svd(uv - mid, full_matrices=False)[2][0] * front_sign
    origin = foot                                    # stage origin: on the ground under the focus point
    ex = ax[0] * x0 + ax[1] * y0
    ey = np.cross(n, ex)
    cam_h = cam_pos @ n - off
    return {
        "up": n.tolist(), "origin": origin.tolist(), "forward": ex.tolist(), "left": ey.tolist(),
        "check": {
            "gaussians": int(len(pos)),
            "ground_inliers": int(inl.sum()),
            "ground_residual_rms_mm": round(float(residual.std() * 1000), 1),
            "up_vs_mean_camera_up_deg": round(float(np.degrees(np.arccos(np.clip(n @ prior, -1, 1)))), 2),
            "camera_height_m_min_median_max": [round(float(x), 2) for x in np.percentile(cam_h, [0, 50, 100])],
            "solid_gaussians_more_than_10cm_below_ground_within_6m_pct":
                round(float(100 * (height[near & solid] < -0.1).mean()), 1),
        },
    }


def matrix_rows(al, scale=1.0):
    """Row-vector 4x4 (USD convention) that takes capture coordinates to stage coordinates."""
    ex, ey, ez, o = (np.array(al[k]) for k in ("forward", "left", "up", "origin"))
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = ex * scale, ey * scale, ez * scale
    m[3, :3] = -np.array([o @ ex, o @ ey, o @ ez]) * scale
    return m.tolist()


def main():
    import carb
    from isaacsim.storage.native import get_assets_root_path
    from pxr import Usd, UsdGeom

    here = os.path.dirname(os.path.abspath(globals().get("__file__", "")))
    if not os.path.exists(os.path.join(here, "build_splat_scene.py")):
        raise RuntimeError("Run with: import runpy; runpy.run_path(r'<repo>/splat/align_capture.py')")
    stage = Usd.Stage.Open(get_assets_root_path() + SAMPLE)
    g = stage.GetPrimAtPath(GAUSSIANS)
    w = np.array(UsdGeom.Xformable(g).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    pos = np.array(g.GetAttribute("positions").Get(), np.float64) @ w[:3, :3] + w[3, :3]
    cam = stage.GetPrimAtPath(CAMERA)
    times = stage.GetPrimAtPath(RIG).GetAttribute("xformOp:transform").GetTimeSamples()
    mats = np.array([np.array(UsdGeom.Xformable(cam).ComputeLocalToWorldTransform(Usd.TimeCode(t))) for t in times])
    al = fit(pos, np.array(g.GetAttribute("opacities").Get()), np.array(g.GetAttribute("scales").Get()), mats)
    al["sample"] = SAMPLE
    with open(os.path.join(here, "alignment.json"), "w") as f:
        json.dump(al, f, indent=1)
    carb.log_warn(f"[splat] alignment written: {json.dumps(al['check'])}")
    print(json.dumps(al, indent=1))


try:
    import omni.usd  # noqa: F401
    _IN_ISAAC_SIM = True
except ImportError:                      # imported outside Isaac Sim, for fit() and matrix_rows()
    _IN_ISAAC_SIM = False
if _IN_ISAAC_SIM and not globals().get("_NO_MAIN"):
    main()
