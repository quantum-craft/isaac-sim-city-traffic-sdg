"""A/B test of the capture settings: for each config, Play the city for 120 s from its start
state, Stop, then copy stats.json and a few CCTV frames to city/ab/<config>/."""
import asyncio
import os
import shutil

import carb
import omni.kit.app
import omni.timeline
from omni.kit.viewport.utility import get_active_viewport


REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(globals().get("__file__", "")))))
if not os.path.exists(os.path.join(REPO, "city", "traffic_behavior.py")):
    raise RuntimeError("Run with: import runpy; runpy.run_path(r'<repo>\\city\\tools\\<this file>')")
OUT_CITY = os.path.join(REPO, "output", "city")
AB = os.path.join(REPO, "output", "ab")
DURATION = 120.0
CONFIGS = [  # (name, runtime overrides of traffic_behavior.py knobs)
    ("off_p0_s4", {"freezeMode": "off", "preroll": 0, "rtSubframes": 4}),
    ("pause_p6_s8", {"freezeMode": "pause", "preroll": 6, "rtSubframes": 8}),
    ("hold_p6_s8", {"freezeMode": "hold", "preroll": 6, "rtSubframes": 8}),
]
FRAMES = ["rgb_cam4_0005.png", "rgb_cam0_0003.png", "rgb_cam7_0004.png", "rgb_cam2_0006.png"]


async def run_once(app, tl):
    tl.play()
    for _ in range(120):
        await app.next_update_async()
        if tl.is_playing():
            break
    while not tl.is_stopped() and tl.get_current_time() < DURATION:  # captures pause briefly
        await app.next_update_async()
    tl.stop()
    for _ in range(30):
        await app.next_update_async()


async def main():
    s = carb.settings.get_settings()
    app = omni.kit.app.get_app()
    tl = omni.timeline.get_timeline_interface()
    if tl.is_playing():
        tl.stop()
        for _ in range(10):
            await app.next_update_async()
    get_active_viewport().camera_path = "/World/Cameras/overview"
    for name, knobs in CONFIGS:
        for k, v in knobs.items():
            s.set(f"/linker/traffic/{k}", v)
        await run_once(app, tl)
        dst = os.path.join(AB, name)
        os.makedirs(dst, exist_ok=True)
        for f in ["stats.json"] + FRAMES:
            src = os.path.join(OUT_CITY, f)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(dst, f))
        print("ab done:", name)
    for k in ("freeze", "freezeMode", "preroll", "rtSubframes"):
        s.destroy_item(f"/linker/traffic/{k}")
    print("ab all done")


asyncio.ensure_future(main())
