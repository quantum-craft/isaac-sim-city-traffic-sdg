"""Measure the traffic-data mode: for each config, Play the city from its start state for
DURATION seconds of timeline time, Stop, then copy stats.json and a few CCTV frames to
output/data_runs/<config>/.

    import runpy; runpy.run_path(r'<repo>\\city\\tools\\run_data.py')      (stage built and stopped)
"""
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
OUT = os.path.join(REPO, "output", "data_runs")
DURATION = 420.0
CONFIGS = [  # (name, runtime overrides of traffic_behavior.py knobs)
    ("replay_scale_0.12", {"dataMode": "replay", "flowScale": 0.12, "frameSeconds": 20.0}),
    ("off", {"dataMode": "off"}),
]
FRAMES = ["annotated_cam4_0005.png", "annotated_cam0_0003.png", "annotated_cam7_0004.png", "rgb_cam2_0006.png"]


async def run_once(app, tl):
    tl.play()
    for _ in range(120):  # play() takes effect on a later frame
        await app.next_update_async()
        if tl.is_playing():
            break
    while not tl.is_stopped() and tl.get_current_time() < DURATION:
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
    only = s.get("/citytraffic/only")   # optional: run just one config, e.g. "replay_scale_0.12"
    for name, knobs in CONFIGS:
        if only and name != only:
            continue
        for k, v in knobs.items():
            s.set(f"/citytraffic/{k}", v)
        await run_once(app, tl)
        dst = os.path.join(OUT, name)
        os.makedirs(dst, exist_ok=True)
        for f in ["stats.json"] + FRAMES:
            src = os.path.join(OUT_CITY, f)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(dst, f))
        for k in knobs:
            s.destroy_item(f"/citytraffic/{k}")
        print("data run done:", name)
    with open(os.path.join(OUT, "done.txt"), "w") as fh:
        fh.write("all runs finished\n")
    print("data runs all done")


asyncio.ensure_future(main())
