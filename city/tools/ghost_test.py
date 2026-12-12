"""Ghosting A/B test: play the city, view a CCTV camera, and capture the viewport under
several render settings. Results: city/ghost_test/<config>_<k>.png and ghost_test/log.txt."""
import asyncio
import os
import time

import carb
import omni.kit.app
import omni.timeline
from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport


REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(globals().get("__file__", "")))))
if not os.path.exists(os.path.join(REPO, "city", "traffic_behavior.py")):
    raise RuntimeError("Run with: import runpy; runpy.run_path(r'<repo>\\city\\tools\\<this file>')")
OUT = os.path.join(REPO, "output", "ghost_test")
CAM = "/World/Cameras/overview"
CONFIGS = [
    ("a_base", {}),
    ("b_dlss_quality", {"/rtx/post/dlss/execMode": 2}),
    ("c_dlaa", {"/rtx/post/aa/op": 4}),
    ("d_taa", {"/rtx/post/aa/op": 1}),
    ("e_fxaa", {"/rtx/post/aa/op": 2}),
    ("f_aa_off", {"/rtx/post/aa/op": 0}),
    ("g_usd_writeback", {"/physics/updateToUsd": True}),
    ("h_legacy_realtime", {"/rtx/rendermode": "RaytracedLighting"}),
    ("i_dlaa_usd", {"/rtx/post/aa/op": 4, "/physics/updateToUsd": True}),
]


async def frames(app, n):
    for _ in range(n):
        await app.next_update_async()


async def main():
    os.makedirs(OUT, exist_ok=True)
    s = carb.settings.get_settings()
    app = omni.kit.app.get_app()
    log = open(os.path.join(OUT, "log.txt"), "w", encoding="utf-8")
    vp = get_active_viewport()
    vp.camera_path = CAM
    tl = omni.timeline.get_timeline_interface()
    if not tl.is_playing():
        tl.play()
    await frames(app, 240)
    for name, cfg in CONFIGS:
        old = {k: s.get(k) for k in cfg}
        for k, v in cfg.items():
            s.set(k, v)
        await frames(app, 90)
        for k in range(3):
            t0 = time.perf_counter()
            await frames(app, 30)
            fps = 30 / (time.perf_counter() - t0)
            path = os.path.join(OUT, f"{name}_{k}.png")
            cap = capture_viewport_to_file(vp, path)
            await cap.wait_for_result()
            log.write(f"{name} {k} fps={fps:.1f} {cfg} now={ {kk: s.get(kk) for kk in cfg} }\n")
            log.flush()
        for k, v in old.items():
            s.set(k, v)
    log.write("done\n")
    log.close()
    print("ghost test done")


asyncio.ensure_future(main())
