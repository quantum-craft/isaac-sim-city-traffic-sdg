"""Play the loaded city from its start state for 120 s of timeline time, then Stop
(Stop writes out_city/stats.json). Viewport shows the overview camera."""
import asyncio

import omni.kit.app
import omni.timeline
from omni.kit.viewport.utility import get_active_viewport

DURATION = 120.0


async def main():
    app = omni.kit.app.get_app()
    tl = omni.timeline.get_timeline_interface()
    if tl.is_playing():
        tl.stop()
        for _ in range(10):
            await app.next_update_async()
    get_active_viewport().camera_path = "/World/Cameras/overview"
    tl.play()
    for _ in range(120):  # play() takes effect on a later frame
        await app.next_update_async()
        if tl.is_playing():
            break
    while not tl.is_stopped() and tl.get_current_time() < DURATION:  # captures pause briefly
        await app.next_update_async()
    tl.stop()
    print("run_120s done")


asyncio.ensure_future(main())
