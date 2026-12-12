"""Shade on the sidewalks: what share of the walkway area is in shadow at a given date and hour, from
the buildings alone and with the street trees.

Method: look at the city from the sun. An orthographic camera sits far away in the sun's direction and
looks back along it. Whatever sidewalk that camera sees is in sunlight; sidewalk it cannot see is in
shadow. The camera renders two Replicator annotators, semantic segmentation (which pixels are sidewalk)
and distance to the image plane (where each pixel is in the world), and the sunlit pixels are dropped
onto a ground grid. Each hour is rendered twice, with the trees hidden and shown.

Run in Window > Script Editor (Isaac Sim 6.2) on a built, stopped city with SCENERY = "textured":
    import runpy; runpy.run_path(r'C:\\path\\to\\isaac-sim-city-traffic-sdg\\city\\tools\\shade_analysis.py')
Results: <repo>/output/shade/shade.json and one map per case (shade_<date>_<hour>.png).

The sun position is computed for the centre of the mapped area (Taoyuan) with the street grid turned
as in city/data/mapping_taoyuan.json. Only the grid and its orientation are real: building heights and
tree positions are this demo's, so the percentages describe the method, not Taoyuan.
"""
import asyncio
import datetime
import json
import math
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(globals().get("__file__", "")))))
OUT = os.path.join(REPO, "output", "shade")
CASES = [("2026-06-21", (9, 12, 15)), ("2026-12-21", (9, 12, 15))]   # local date, local hours (UTC+8)
UTC_OFFSET_H = 8
RES = 2048            # pixels across the sun-view image (at 4096 the DLSS stage failed to initialise)
CELL = 0.5            # m, ground grid
SETTLE_FRAMES = 6     # app updates between a change (sun, trees) and the render
GRID, SPACING, ROAD_W, SIDEWALK_W = 5, 55.0, 8.0, 3.0   # as in build_city.py
ORIGIN = -(GRID - 1) * SPACING / 2.0
HALF = (GRID - 1) * SPACING / 2.0 + 45.0                # the city reaches this far from the centre


def sun_position(when_utc, lat_deg, lon_deg):
    """(azimuth clockwise from north, elevation), degrees. Low-precision formulas of the Astronomical
    Almanac: good to about 0.01 degree between 1950 and 2050."""
    n = (when_utc - datetime.datetime(2000, 1, 1, 12, tzinfo=datetime.timezone.utc)).total_seconds() / 86400.0
    g = math.radians((357.528 + 0.9856003 * n) % 360)
    lam = math.radians((280.460 + 0.9856474 * n) % 360 + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g))
    eps = math.radians(23.439 - 0.0000004 * n)
    ra = math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam))
    dec = math.asin(math.sin(eps) * math.sin(lam))
    gmst_h = (18.697374558 + 24.06570982441908 * n) % 24
    ha = math.radians((gmst_h * 15 + lon_deg) % 360) - ra
    lat = math.radians(lat_deg)
    el = math.asin(math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(ha))
    az = math.atan2(-math.sin(ha), math.tan(dec) * math.cos(lat) - math.sin(lat) * math.cos(ha))
    return math.degrees(az) % 360, math.degrees(el)


def to_stage(az_deg, el_deg, grid_angle_deg):
    """Unit vector from the ground towards the sun, in stage axes. The stage's +X is the street-grid axis
    that lies `grid_angle_deg` counter-clockwise from east."""
    az, el, th = math.radians(az_deg), math.radians(el_deg), math.radians(grid_angle_deg)
    e, n, u = math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)
    return np.array([e * math.cos(th) + n * math.sin(th), -e * math.sin(th) + n * math.cos(th), u])


def walkway_mask():
    """Ground cells (CELL m) that are sidewalk next to a road: between the kerb and SIDEWALK_W from it."""
    n = int(round(2 * HALF / CELL))
    c = -HALF + (np.arange(n) + 0.5) * CELL
    lines = ORIGIN + np.arange(GRID) * SPACING
    d = np.abs(c[:, None] - lines[None, :]).min(1)          # distance of each coordinate to the nearest road axis
    dx, dy = d[None, :], d[:, None]                          # rows = y, columns = x
    near = np.minimum(dx, dy)
    return (near >= ROAD_W / 2) & (near <= ROAD_W / 2 + SIDEWALK_W), c


def lit_cells(seg, ids, depth, cam_pos, right, up, forward, width_m, mask_shape):
    """Ground cells hit by at least one sunlit sidewalk pixel of the sun-view image."""
    h, w = seg.shape
    px = width_m / w
    sidewalk = np.isin(seg, ids) & np.isfinite(depth)
    ii, jj = np.nonzero(sidewalk)
    xc = (jj + 0.5 - w / 2) * px
    yc = (h / 2 - (ii + 0.5)) * px
    world = cam_pos[None, :] + xc[:, None] * right[None, :] + yc[:, None] * up[None, :] + depth[ii, jj][:, None] * forward[None, :]
    on_ground = np.abs(world[:, 2] - 0.08) < 0.25            # the top of the sidewalk slabs
    world = world[on_ground]
    # a pixel covers px / sin(elevation) of ground along the sun's direction: with a low sun that is more
    # than one cell, so each pixel is dropped at three points along its footprint
    along = -forward[:2] / max(np.linalg.norm(forward[:2]), 1e-9)
    reach = px / max(-forward[2], 0.05) / 3.0
    lit = np.zeros(mask_shape, dtype=bool)
    for k in (-1.0, 0.0, 1.0):
        gx = np.floor((world[:, 0] + k * reach * along[0] + HALF) / CELL).astype(int)
        gy = np.floor((world[:, 1] + k * reach * along[1] + HALF) / CELL).astype(int)
        ok = (gx >= 0) & (gx < mask_shape[1]) & (gy >= 0) & (gy < mask_shape[0])
        lit[gy[ok], gx[ok]] = True
    return lit, int(len(world)), int(len(ii))


async def main():
    import carb
    import cv2
    import omni.kit.app
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from pxr import Gf, Usd, UsdGeom

    os.makedirs(OUT, exist_ok=True)
    stage = omni.usd.get_context().get_stage()
    trees = stage.GetPrimAtPath("/World/City/trees")
    if not trees:
        raise RuntimeError("no /World/City/trees: build the city with SCENERY = 'textured' first")
    mapping = json.load(open(os.path.join(REPO, "city", "data", "mapping_taoyuan.json"), encoding="utf-8"))
    lat, lon, angle = mapping["centre"]["lat"], mapping["centre"]["lon"], mapping["grid_angle_deg"]
    mask, _ = walkway_mask()
    cam = UsdGeom.Camera.Define(stage, "/World/Cameras/sun_view")
    cam.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
    width_m = 2 * HALF * 1.5                                 # wide enough for a low sun
    cam.CreateHorizontalApertureAttr(width_m * 10.0)         # orthographic apertures are in tenths of a stage unit
    cam.CreateVerticalApertureAttr(width_m * 10.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(1.0, 4000.0))
    xform = UsdGeom.Xformable(cam.GetPrim())
    xform.ClearXformOpOrder()
    op = xform.AddTransformOp()
    rp = rep.create.render_product("/World/Cameras/sun_view", (RES, RES))
    seg_ann = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False})
    depth_ann = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
    seg_ann.attach([rp])
    depth_ann.attach([rp])
    app = omni.kit.app.get_app()
    timeline = omni.timeline.get_timeline_interface()
    if timeline.is_playing():
        raise RuntimeError("stop the simulation first: the analysis needs a still city")
    sun_light = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Lights/sun"))
    sun_order = sun_light.GetXformOpOrderAttr().Get()        # put back at the end
    rows = []

    def save():
        # written after every case, so a renderer failure half-way keeps what was measured
        with open(os.path.join(OUT, "shade.json"), "w", encoding="utf-8") as fh:
            json.dump({"walkway_cells": int(mask.sum()), "cell_m": CELL, "walkway_area_m2": float(mask.sum() * CELL * CELL),
                       "grid_angle_deg": angle, "lat": lat, "lon": lon, "image_px": RES, "rows": rows}, fh, indent=1)

    try:
        for date, hours in CASES:
            for hour in hours:
                y, m, d = (int(v) for v in date.split("-"))
                when = datetime.datetime(y, m, d, hour, tzinfo=datetime.timezone.utc) - datetime.timedelta(hours=UTC_OFFSET_H)
                az, el = sun_position(when, lat, lon)
                if el < 8.0:
                    continue
                to_sun = to_stage(az, el, angle)
                forward = -to_sun
                right = np.cross(forward, [0.0, 0.0, 1.0])
                right /= np.linalg.norm(right)
                up = np.cross(right, forward)
                pos = to_sun * 1500.0
                view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*pos.tolist()), Gf.Vec3d(0, 0, 0), Gf.Vec3d(*up.tolist()))
                op.Set(view.GetInverse())
                # the scene's own sun follows, so the viewport shows the shadows being measured
                sun_light.ClearXformOpOrder()
                sun_light.AddTransformOp(opSuffix="shade").Set(view.GetInverse())
                result = {"date": date, "hour": hour, "sun_azimuth_deg": round(az, 1), "sun_elevation_deg": round(el, 1)}
                maps = {}
                for name, show in (("buildings", False), ("buildings_and_trees", True)):
                    UsdGeom.Imageable(trees).GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if show else UsdGeom.Tokens.invisible)
                    for _ in range(SETTLE_FRAMES):
                        await app.next_update_async()
                    # delta_time=0.0 renders without advancing the timeline. With the default, the step
                    # presses Play, which starts the traffic simulation in the middle of the analysis
                    # (and crashed Kit while the trees were hidden). Annotators give no data without a step.
                    await asyncio.wait_for(rep.orchestrator.step_async(rt_subframes=4, delta_time=0.0, pause_timeline=False),
                                           timeout=120)
                    if timeline.is_playing():
                        raise RuntimeError("the simulation started during the analysis: stop it and run again")
                    seg = seg_ann.get_data()
                    ids = [int(k) for k, v in seg["info"]["idToLabels"].items() if "sidewalk" in str(v.get("class", ""))]
                    lit, hits, seen = lit_cells(np.asarray(seg["data"]), ids, np.asarray(depth_ann.get_data()), pos, right, up,
                                          forward, width_m, mask.shape)
                    maps[name] = lit
                    result[f"shade_pct_{name}"] = round(100.0 * (1.0 - (lit & mask).sum() / mask.sum()), 1)
                    result[f"sunlit_pixels_{name}"] = hits
                    result[f"sidewalk_pixels_{name}"] = seen     # before the on-the-ground test: a check on the depth
                result["shade_points_added_by_trees"] = round(result["shade_pct_buildings_and_trees"] - result["shade_pct_buildings"], 1)
                rows.append(result)
                carb.log_warn("[shade] " + json.dumps(result))
                # map: sunlit / shaded by buildings / shaded by trees only, on the walkway cells
                img = np.full(mask.shape + (3,), 245, np.uint8)
                img[mask & maps["buildings_and_trees"]] = (120, 215, 250)                              # sunlit (BGR)
                img[mask & ~maps["buildings"]] = (120, 105, 95)                                        # building shadow
                img[mask & maps["buildings"] & ~maps["buildings_and_trees"]] = (70, 150, 60)           # tree shadow
                cv2.imwrite(os.path.join(OUT, f"shade_{date}_{hour:02d}.png"), img[::-1])
                save()
    finally:
        # leave the stage as it was found: trees shown, the sun where the build put it, no extra camera
        UsdGeom.Imageable(trees).GetVisibilityAttr().Set(UsdGeom.Tokens.inherited)
        if sun_order:
            sun_light.GetXformOpOrderAttr().Set(sun_order)
        else:
            sun_light.ClearXformOpOrder()
        seg_ann.detach([rp])
        depth_ann.detach([rp])
        rp.destroy()
        for _ in range(3):
            await app.next_update_async()
        stage.RemovePrim("/World/Cameras/sun_view")
    save()
    carb.log_warn(f"[shade] done: {len(rows)} cases -> {OUT}")


try:
    import omni.kit.app  # noqa: F401  (only inside Isaac Sim)

    async def _run():
        try:
            await main()
        except Exception:
            import traceback

            import carb

            os.makedirs(OUT, exist_ok=True)
            with open(os.path.join(OUT, "error.txt"), "w", encoding="utf-8") as fh:
                fh.write(traceback.format_exc())
            carb.log_error("[shade] failed:\n" + traceback.format_exc())

    asyncio.ensure_future(_run())
except ImportError:
    pass
