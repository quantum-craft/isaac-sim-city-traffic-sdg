"""Build a small city traffic scene for Isaac Sim 6.2 and attach the traffic Behavior Script.

Run once in Window > Script Editor (Ctrl+Enter), with your clone's path:
    import runpy; runpy.run_path(r'C:\\path\\to\\isaac-sim-city-traffic-sdg\\city\\build_city.py')
Then press Play. Stop resets cars and pedestrians to their start positions.

Layout (metres, Z up, right-hand traffic like Taiwan):
  - GRID x GRID intersections on a square grid, SPACING apart, two-lane roads
  - sidewalks around every block, zebra crossings on every intersection arm
  - a traffic signal per approach, buildings in the blocks
  - cars and pedestrians are PhysX rigid bodies (they collide); their motion is
    computed by traffic_behavior.py on every fixed physics step
  - ten pole-mounted CCTV cameras spread over the city + one overview camera
  - /World/TrafficData: real vehicle-detector data bound to the stage (see traffic_data.py).
    One prim per detector link and per directed street segment; the Behavior Script writes the
    measured values to their attributes and the traffic follows them. DATA_MODE below, or the
    Traffic Data panel, switches between a recorded replay, the live feed and off.
"""

import json
import math
import os
import random

import carb
import omni.kit.app
import omni.kit.commands
import omni.usd
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, Vt


def _here(expect):
    """Folder of this file. Needs runpy.run_path(...), which sets __file__ to this file;
    exec(open(...).read()) in the Script Editor sets __file__ to a temp script instead."""
    here = os.path.dirname(os.path.abspath(globals().get("__file__", "")))
    if not os.path.exists(os.path.join(here, expect)):
        raise RuntimeError(
            "Cannot locate the repository. Run this file with\n"
            "    import runpy; runpy.run_path(r'<path to this file>')\n"
            "in Window > Script Editor."
        )
    return here


HERE = _here("traffic_behavior.py")                           # <repo>/city
BEHAVIOR_PATH = os.path.join(HERE, "traffic_behavior.py").replace("\\", "/")
OUT_DIR = os.path.join(os.path.dirname(HERE), "output", "city")  # <repo>/output/city

GRID = 5             # intersections per axis
SPACING = 55.0       # m between intersections
ROAD_W = 8.0         # two lanes, 4 m each
LANE_OFF = 1.9       # lane centre offset from road centre line
SIDEWALK_W = 3.0
N_CARS = 80
N_PEDS = 120
SEED = 7
CAPTURE_INTERVAL = 10.0  # simulated seconds between capture rounds
MAX_CAPTURES = 10        # rounds -> 10 cameras x 10 rounds = 100 images

# real traffic data (see traffic_data.py and city/README.md)
DATA_MODE = "replay"     # "replay": recorded detector data, "live": the open-data feed, "off": closed 80-car network
REPLAY_FILE = "data/replay_taoyuan_20261212_afternoon.jsonl"   # relative to this folder
MAPPING_FILE = "data/mapping_taoyuan.json"
FLOW_SCALE = 0.12        # simulated cars per measured passenger-car unit (one lane and short greens here)
FRAME_SECONDS = 20.0     # replay: simulated seconds per recorded minute (60 = real time)
N_SPARE = 80             # extra cars parked in a depot under the city, used when traffic enters
DEPOT_Z = -30.0
STOP_D, EXIT_D = 11.0, 7.5   # stop line / lane start distance from a junction centre (as in traffic_behavior.py)

rng = random.Random(SEED)
ORIGIN = -(GRID - 1) * SPACING / 2.0
H = ROAD_W / 2 + 1.0                      # stop line distance from node centre
CORNER = ROAD_W / 2 + SIDEWALK_W / 2      # sidewalk corner offset from node centre


def node_xy(i, j):
    return (ORIGIN + i * SPACING, ORIGIN + j * SPACING)


# ---------------------------------------------------------------- helpers
def set_label(prim, label):
    """Semantic class label read by Replicator annotators."""
    try:
        from pxr import UsdSemantics

        api = UsdSemantics.LabelsAPI.Apply(prim, "class")
        api.CreateLabelsAttr().Set([label])
        return
    except Exception:
        pass
    import Semantics  # older Omniverse schema

    sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
    sem.CreateSemanticTypeAttr().Set("class")
    sem.CreateSemanticDataAttr().Set(label)


def xform(stage, path, t=(0, 0, 0), yaw=0.0):
    x = UsdGeom.Xform.Define(stage, path)
    x.AddTranslateOp().Set(Gf.Vec3d(*t))
    x.AddRotateZOp().Set(float(yaw))
    return x


def box(stage, path, center, size, color, yaw=0.0):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    c.AddTranslateOp().Set(Gf.Vec3d(*center))
    if yaw:
        c.AddRotateZOp().Set(float(yaw))
    c.AddScaleOp().Set(Gf.Vec3f(*size))
    c.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*color)]))
    return c


def look_at_matrix(eye, target):
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
    return view.GetInverse()


def camera(stage, path, eye, target, focal):
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateVerticalApertureAttr(20.955 * 9 / 16)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 2000.0))
    cam.AddTransformOp().Set(look_at_matrix(eye, target))
    return cam


def rigid(prim, mass, locked_rot):
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
    px = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    px.CreateLockedRotAxisAttr(locked_rot)  # bit0 X, bit1 Y, bit2 Z
    px.CreateLinearDampingAttr(0.0)
    px.CreateAngularDampingAttr(0.5)
    px.CreateSleepThresholdAttr(0.0)  # never sleep: the script drives them


def make_car(stage, k, pos, yaw, edge, col, parked):
    car = xform(stage, f"/World/Traffic/Cars/car_{k:03d}", pos, yaw)
    p = car.GetPrim()
    rigid(p, 1500.0, 3)  # lock roll + pitch, free yaw
    body = box(stage, f"{p.GetPath()}/body", (0, 0, 0.6), (4.4, 1.8, 1.0), col)
    UsdPhysics.CollisionAPI.Apply(body.GetPrim())
    box(stage, f"{p.GetPath()}/cabin", (-0.3, 0, 1.4), (2.4, 1.6, 0.6), tuple(c * 0.6 + 0.1 for c in col))
    for w, (wx, wy) in enumerate([(1.4, 0.95), (1.4, -0.95), (-1.4, 0.95), (-1.4, -0.95)]):
        cyl = UsdGeom.Cylinder.Define(stage, f"{p.GetPath()}/wheel_{w}")
        cyl.CreateRadiusAttr(0.34)
        cyl.CreateHeightAttr(0.25)
        cyl.CreateAxisAttr("Y")
        cyl.AddTranslateOp().Set(Gf.Vec3d(wx, wy, 0.34))
        cyl.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.05, 0.05, 0.05)]))
    set_label(p, "car")
    p.CreateAttribute("traffic:edge", Sdf.ValueTypeNames.Int4).Set(Gf.Vec4i(*edge))
    # every car has a slot in the depot: cars that leave the city are parked there until one enters again
    slot = (-60.0 + (k % 16) * 8.0, -20.0 + (k // 16) * 4.0, DEPOT_Z)
    p.CreateAttribute("traffic:depot", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*slot))
    p.CreateAttribute("traffic:parked", Sdf.ValueTypeNames.Bool).Set(bool(parked))
    return slot


def build_traffic_data(stage):
    """/World/TrafficData: configuration, one prim per detector link and one per directed street segment."""
    path = os.path.join(HERE, MAPPING_FILE)
    if not os.path.exists(path):
        carb.log_warn(f"[city] no detector mapping at {path}: traffic data off")
        return 0
    with open(path, encoding="utf-8") as fh:
        m = json.load(fh)
    T = Sdf.ValueTypeNames
    root = xform(stage, "/World/TrafficData").GetPrim()
    for name, typ, val in [
        ("data:mode", T.String, DATA_MODE), ("data:replayFile", T.String, REPLAY_FILE),
        ("data:mappingFile", T.String, MAPPING_FILE), ("data:flowScale", T.Double, FLOW_SCALE),
        ("data:frameSeconds", T.Double, FRAME_SECONDS), ("data:overlay", T.Bool, True),
        ("data:source", T.String, m["source"]["live"]), ("data:provider", T.String, m["source"]["provider"]),
        ("data:license", T.String, m["source"]["license"]), ("data:time", T.String, ""),
        ("sim:activeCars", T.Int, 0), ("sim:entered", T.Int, 0), ("sim:exited", T.Int, 0),
        ("sim:unserved", T.Int, 0), ("sim:gehPctUnder5", T.Double, -1.0),
    ]:
        root.CreateAttribute(name, typ).Set(val)

    def geometry(ek):
        a, b = [tuple(int(v) for v in part.split(",")) for part in ek.split(">")]
        A, d = node_xy(*a), (b[0] - a[0], b[1] - a[1])
        return a, b, A, d, (d[1], -d[0])  # r: the right-hand side of the direction of travel

    def name(key):
        return "e_" + key.replace(">", "_").replace(",", "_") if ">" in key else "vd_" + "".join(c if c.isalnum() else "_" for c in key)

    # a thin strip along the kerb of every lane, coloured by the measured speed while playing
    span = SPACING - EXIT_D - STOP_D
    for ek, seg in m["segments"].items():
        a, b, A, d, r = geometry(ek)
        mid = EXIT_D + span / 2
        c = (A[0] + d[0] * mid + r[0] * (ROAD_W / 2 - 0.35), A[1] + d[1] * mid + r[1] * (ROAD_W / 2 - 0.35), 0.015)
        strip = box(stage, f"/World/TrafficData/Edges/{name(ek)}", c, (span, 0.5, 0.03) if d[0] else (0.5, span, 0.03), (0.4, 0.4, 0.4))
        sp = strip.GetPrim()
        set_label(sp, "road")
        sp.CreateAttribute("flow:edge", T.Int4).Set(Gf.Vec4i(a[0], a[1], b[0], b[1]))
        sp.CreateAttribute("flow:road", T.String).Set(seg.get("road", ""))
        sp.CreateAttribute("flow:detectors", T.Int).Set(len(seg["direct"]))
        for attr in ("flow:pcuPerMin", "flow:speedKmh", "flow:simVehPerMin"):
            sp.CreateAttribute(attr, T.Double).Set(0.0)
        sp.CreateAttribute("flow:quality", T.Int).Set(-1)

    # a roadside pole per detector link, at its place along the street segment it measures
    taken = {}
    for key, st in m["stations"].items():
        ek = st["edges"][0]
        a, b, A, d, r = geometry(ek)
        t = st["frac"] if d[0] + d[1] > 0 else 1.0 - st["frac"]
        along = EXIT_D + t * span
        while any(abs(along - o) < 2.5 for o in taken.get(ek, [])):
            along += 3.0
        taken.setdefault(ek, []).append(along)
        side = ROAD_W / 2 + 0.7
        pos = (A[0] + d[0] * along + r[0] * side, A[1] + d[1] * along + r[1] * side, 0.0)
        sx = xform(stage, f"/World/TrafficData/Stations/{name(key)}", pos, math.degrees(math.atan2(d[1], d[0])))
        sp = sx.GetPrim()
        box(stage, f"{sp.GetPath()}/pole", (0, 0, 2.6), (0.12, 0.12, 5.2), (0.3, 0.3, 0.32))
        box(stage, f"{sp.GetPath()}/arm", (0, 1.2, 5.1), (0.1, 2.4, 0.1), (0.3, 0.3, 0.32))
        box(stage, f"{sp.GetPath()}/sensor", (0, 2.3, 4.95), (0.45, 0.3, 0.25), (0.85, 0.85, 0.2))
        for attr, typ, val in [
            ("vd:id", T.String, st["vdid"]), ("vd:linkId", T.String, st["link"]), ("vd:road", T.String, st["road"]),
            ("vd:roadEn", T.String, st.get("road_en", "")),
            ("vd:lon", T.Double, st["lon"]), ("vd:lat", T.Double, st["lat"]),
            ("vd:bearing", T.Double, -1.0 if st["bearing"] is None else float(st["bearing"])),
            ("vd:edge", T.Int4, Gf.Vec4i(a[0], a[1], b[0], b[1])), ("vd:ok", T.Bool, False), ("vd:time", T.String, ""),
            ("vd:vehPerMin", T.Double, 0.0), ("vd:pcuPerMin", T.Double, 0.0), ("vd:speedKmh", T.Double, -1.0),
            ("vd:occupancyPct", T.Double, -1.0),
        ]:
            sp.CreateAttribute(attr, typ).Set(val)
    if DATA_MODE == "off":
        UsdGeom.Imageable(root).MakeInvisible()
    return len(m["stations"])


def enable_panel():
    """Enable the Traffic Data panel (a Kit extension in <repo>/exts)."""
    try:
        mgr = omni.kit.app.get_app().get_extension_manager()
        mgr.add_path(os.path.join(os.path.dirname(HERE), "exts"))
        mgr.set_extension_enabled_immediate("citytwin.traffic.data", True)
    except Exception as e:
        carb.log_warn(f"[city] Traffic Data panel not enabled: {e}")


def attach_behavior(prim):
    """Attach traffic_behavior.py as a Python Behavior Script (Property > Add > Python Scripting)."""
    mgr = omni.kit.app.get_app().get_extension_manager()
    # the legacy omni.kit.scripting and the new omni.behavior.scripting must not run together
    if mgr.is_extension_enabled("omni.kit.scripting"):
        mgr.set_extension_enabled_immediate("omni.kit.scripting", False)
    mgr.set_extension_enabled_immediate("omni.behavior.scripting.core", True)
    from omni.behavior.scripting.core import OmniScriptingSchema

    api = OmniScriptingSchema.OmniScriptingAPI.Apply(prim)
    api.CreateOmniScriptingScriptsAttr().Set(Sdf.AssetPathArray([Sdf.AssetPath(BEHAVIOR_PATH)]))
    how = "OmniScriptingAPI schema"
    val = prim.GetAttribute("omni:scripting:scripts").Get()
    carb.log_warn(f"[city] behavior attached via {how}: {val}")


# ---------------------------------------------------------------- build
def build():
    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = xform(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    # physics scene: fixed 60 Hz step, like Carla's fixed_delta_seconds = 1/60
    scene = UsdPhysics.Scene.Define(stage, "/World/physicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateTimeStepsPerSecondAttr(60)

    # lights
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/sky")
    dome.CreateIntensityAttr(900.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/Lights/sun")
    sun.CreateIntensityAttr(3500.0)
    sun.CreateAngleAttr(1.0)
    sun.AddTransformOp().Set(look_at_matrix((60, -40, 80), (0, 0, 0)))

    extent = (GRID - 1) * SPACING + 2 * 45.0
    # ground = asphalt everywhere; single static collider
    g = box(stage, "/World/City/ground", (0, 0, -0.5), (extent, extent, 1.0), (0.18, 0.18, 0.2))
    UsdPhysics.CollisionAPI.Apply(g.GetPrim())
    set_label(g.GetPrim(), "road")

    # blocks: sidewalk slab (visual) + buildings, including an outer ring of blocks
    edges = [ORIGIN - SPACING] + [ORIGIN + k * SPACING for k in range(GRID)] + [ORIGIN + GRID * SPACING]
    bidx = 0
    for bi in range(len(edges) - 1):
        for bj in range(len(edges) - 1):
            x0 = edges[bi] + ROAD_W / 2
            x1 = edges[bi + 1] - ROAD_W / 2
            y0 = edges[bj] + ROAD_W / 2
            y1 = edges[bj + 1] - ROAD_W / 2
            outer = bi in (0, len(edges) - 2) or bj in (0, len(edges) - 2)
            if outer:  # clip outer ring to the ground extent
                x0, x1 = max(x0, -extent / 2), min(x1, extent / 2)
                y0, y1 = max(y0, -extent / 2), min(y1, extent / 2)
            cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
            sw = box(stage, f"/World/City/blocks/sidewalk_{bidx}", (cx, cy, 0.04), (w, h, 0.08), (0.62, 0.62, 0.6))
            set_label(sw.GetPrim(), "sidewalk")
            # buildings inside the sidewalk ring, 2x2 lots
            ix0, ix1 = x0 + SIDEWALK_W + 1.0, x1 - SIDEWALK_W - 1.0
            iy0, iy1 = y0 + SIDEWALK_W + 1.0, y1 - SIDEWALK_W - 1.0
            if ix1 - ix0 > 6 and iy1 - iy0 > 6:
                mx, my = (ix0 + ix1) / 2, (iy0 + iy1) / 2
                for k, (ax, bx, ay, by) in enumerate(
                    [(ix0, mx, iy0, my), (mx, ix1, iy0, my), (ix0, mx, my, iy1), (mx, ix1, my, iy1)]
                ):
                    if rng.random() < 0.15:
                        continue  # empty lot / plaza
                    bw, bh = (bx - ax) - 2.0, (by - ay) - 2.0
                    ht = rng.uniform(8, 18) if outer else rng.uniform(12, 45)
                    shade = rng.uniform(0.45, 0.8)
                    b = box(
                        stage,
                        f"/World/City/buildings/b_{bidx}_{k}",
                        ((ax + bx) / 2, (ay + by) / 2, ht / 2),
                        (bw, bh, ht),
                        (shade, shade * rng.uniform(0.92, 1.0), shade * rng.uniform(0.85, 1.0)),
                    )
                    set_label(b.GetPrim(), "building")
            bidx += 1

    # road markings: centre lines and zebra crossings
    lo, hi = ORIGIN - 45.0, ORIGIN + (GRID - 1) * SPACING + 45.0
    for k in range(GRID):
        c = ORIGIN + k * SPACING
        box(stage, f"/World/City/marks/cl_x_{k}", ((lo + hi) / 2, c, 0.01), (hi - lo, 0.15, 0.02), (0.9, 0.75, 0.1))
        box(stage, f"/World/City/marks/cl_y_{k}", (c, (lo + hi) / 2, 0.01), (0.15, hi - lo, 0.02), (0.9, 0.75, 0.1))
    for i in range(GRID):
        for j in range(GRID):
            nx, ny = node_xy(i, j)
            for arm, (dx, dy) in enumerate([(1, 0), (-1, 0), (0, 1), (0, -1)]):
                # crossing across the arm, centred 2.5 m outside the junction box
                cx, cy = nx + dx * (ROAD_W / 2 + 2.0), ny + dy * (ROAD_W / 2 + 2.0)
                for s in range(6):
                    off = -ROAD_W / 2 + 0.6 + s * (ROAD_W - 1.2) / 5
                    px, py = (cx, cy + off) if dx else (cx + off, cy)
                    size = (2.8, 0.5, 0.02) if dx else (0.5, 2.8, 0.02)
                    box(stage, f"/World/City/marks/zebra_{i}_{j}_{arm}_{s}", (px, py, 0.012), size, (0.92, 0.92, 0.92))

    # traffic signals: one lamp per approach, on the right-hand corner before the junction
    for i in range(GRID):
        for j in range(GRID):
            nx, ny = node_xy(i, j)
            for name, (dx, dy) in {"E": (1, 0), "W": (-1, 0), "N": (0, 1), "S": (0, -1)}.items():
                # traffic heading (dx,dy) approaches from -(dx,dy); its right side is (dy,-dx)
                px = nx - dx * (ROAD_W / 2 + 1.0) + dy * (ROAD_W / 2 + 0.8)
                py = ny - dy * (ROAD_W / 2 + 1.0) - dx * (ROAD_W / 2 + 0.8)
                box(stage, f"/World/Signals/pole_{i}_{j}_{name}", (px, py, 2.0), (0.15, 0.15, 4.0), (0.2, 0.2, 0.2))
                lamp = box(stage, f"/World/Signals/lamp_{i}_{j}_{name}", (px, py, 4.3), (0.5, 0.5, 0.7), (0.9, 0.1, 0.1))
                set_label(lamp.GetPrim(), "traffic_light")

    # cars: one per directed lane, random position along the lane
    lanes = []
    for i in range(GRID):
        for j in range(GRID):
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if 0 <= i + di < GRID and 0 <= j + dj < GRID:
                    lanes.append((i, j, i + di, j + dj))
    rng.shuffle(lanes)
    palette = [(0.92, 0.92, 0.92), (0.08, 0.08, 0.09), (0.6, 0.62, 0.65), (0.7, 0.08, 0.08),
               (0.1, 0.2, 0.55), (0.35, 0.35, 0.38), (0.95, 0.75, 0.05)]
    for k in range(N_CARS):
        a_i, a_j, b_i, b_j = lanes[k % len(lanes)]
        ax, ay = node_xy(a_i, a_j)
        bx, by = node_xy(b_i, b_j)
        dx, dy = (bx - ax) / SPACING, (by - ay) / SPACING
        rx, ry = dy, -dx
        frac = rng.uniform(0.1, 0.9)
        along = 8.0 + frac * (SPACING - 8.0 - 12.0)  # between junction exit and stop line
        x, y = ax + dx * along + rx * LANE_OFF, ay + dy * along + ry * LANE_OFF
        yaw = math.degrees(math.atan2(dy, dx))
        make_car(stage, k, (x, y, 0.0), yaw, (a_i, a_j, b_i, b_j), rng.choice(palette), False)

    # pedestrians: on sidewalk segments between corner points
    seg = []
    for i in range(GRID):
        for j in range(GRID):
            for sx in (-1, 1):
                for sy in (-1, 1):
                    if sx == 1 and i + 1 < GRID:
                        seg.append(((i, j, 1, sy), (i + 1, j, -1, sy)))
                    if sy == 1 and j + 1 < GRID:
                        seg.append(((i, j, sx, 1), (i, j + 1, sx, -1)))
    clothes = [(0.8, 0.2, 0.2), (0.2, 0.3, 0.7), (0.2, 0.55, 0.3), (0.85, 0.8, 0.7), (0.15, 0.15, 0.15), (0.9, 0.55, 0.1)]
    for k in range(N_PEDS):
        c0, c1 = rng.choice(seg)
        if rng.random() < 0.5:
            c0, c1 = c1, c0
        p0 = node_xy(c0[0], c0[1])
        p1 = node_xy(c1[0], c1[1])
        p0 = (p0[0] + c0[2] * CORNER, p0[1] + c0[3] * CORNER)
        p1 = (p1[0] + c1[2] * CORNER, p1[1] + c1[3] * CORNER)
        t = rng.uniform(0.05, 0.95)
        x, y = p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t
        ped = xform(stage, f"/World/Traffic/Peds/ped_{k:03d}", (x, y, 0.0))
        p = ped.GetPrim()
        rigid(p, 70.0, 7)  # stay upright
        cap = UsdGeom.Capsule.Define(stage, f"{p.GetPath()}/body")
        cap.CreateRadiusAttr(0.25)
        cap.CreateHeightAttr(1.2)
        cap.CreateAxisAttr("Z")
        cap.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.86))
        cap.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*rng.choice(clothes))]))
        UsdPhysics.CollisionAPI.Apply(cap.GetPrim())
        head = UsdGeom.Sphere.Define(stage, f"{p.GetPath()}/head")
        head.CreateRadiusAttr(0.13)
        head.AddTranslateOp().Set(Gf.Vec3d(0, 0, 1.62))
        head.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.85, 0.68, 0.55)]))
        set_label(p, "person")
        p.CreateAttribute("traffic:from", Sdf.ValueTypeNames.Int4).Set(Gf.Vec4i(*c0))
        p.CreateAttribute("traffic:to", Sdf.ValueTypeNames.Int4).Set(Gf.Vec4i(*c1))

    # spare cars in a depot under the city: with data-driven demand, cars that enter at the boundary are
    # taken from here and cars that leave are put back (below the ground, so no camera sees them)
    depot = box(stage, "/World/City/depot", (0, 0, DEPOT_Z - 0.5), (160.0, 80.0, 1.0), (0.2, 0.2, 0.2))
    UsdPhysics.CollisionAPI.Apply(depot.GetPrim())
    for k in range(N_CARS, N_CARS + N_SPARE):
        slot = (-60.0 + (k % 16) * 8.0, -20.0 + (k // 16) * 4.0, DEPOT_Z)
        make_car(stage, k, slot, 0.0, (0, 0, 1, 0), rng.choice(palette), True)

    # cameras: overview + two pole-mounted CCTV views of busy junctions
    camera(stage, "/World/Cameras/overview", (-170, -150, 120), (0, 0, 0), 24.0)
    camera(stage, "/World/Cameras/top", (0, -20, 380), (0, 0, 0), 14.0)   # whole network from above
    # 10 CCTV cameras spread over the city: on a pole above the sidewalk, looking down an
    # approach arm into a junction. (junction, approach side, distance m, height m, focal mm)
    sw = ROAD_W / 2 + SIDEWALK_W / 2  # sidewalk centre line offset from the road centre
    cctv = [
        ((0, 0), "E", 24, 9.0, 14), ((2, 0), "S", 26, 10.0, 16), ((4, 1), "W", 22, 8.0, 14),
        ((1, 1), "S", 24, 9.0, 14), ((3, 2), "E", 24, 9.0, 14), ((2, 2), "N", 28, 11.0, 18),
        ((0, 3), "W", 22, 7.0, 12), ((4, 3), "N", 25, 9.0, 15), ((1, 4), "E", 26, 10.0, 16),
        ((3, 4), "W", 23, 8.0, 14),
    ]
    cam_paths = []
    for k, ((i, j), side, dist, height, focal) in enumerate(cctv):
        nx, ny = node_xy(i, j)
        # camera stands on the approach arm `side` of the junction, on the kerb-side sidewalk
        eye = {"S": (nx - sw, ny - dist), "N": (nx + sw, ny + dist),
               "W": (nx - dist, ny + sw), "E": (nx + dist, ny - sw)}[side]
        look = (nx + (eye[0] - nx) * -0.1, ny + (eye[1] - ny) * -0.1, 0.0)  # just past the junction centre
        path = f"/World/Cameras/cctv_{k}"
        camera(stage, path, (eye[0], eye[1], height), look, float(focal))
        cam_paths.append(path)

    # traffic controller prim: parameters + the Behavior Script
    ctrl = xform(stage, "/World/Traffic")
    cp = ctrl.GetPrim()
    for name, typ, val in [
        ("traffic:grid", Sdf.ValueTypeNames.Int, GRID),
        ("traffic:spacing", Sdf.ValueTypeNames.Double, SPACING),
        ("traffic:roadWidth", Sdf.ValueTypeNames.Double, ROAD_W),
        ("traffic:laneOffset", Sdf.ValueTypeNames.Double, LANE_OFF),
        ("traffic:sidewalkWidth", Sdf.ValueTypeNames.Double, SIDEWALK_W),
        ("traffic:seed", Sdf.ValueTypeNames.Int, SEED),
        ("traffic:captureInterval", Sdf.ValueTypeNames.Double, CAPTURE_INTERVAL),
        ("traffic:maxCaptures", Sdf.ValueTypeNames.Int, MAX_CAPTURES),
        ("traffic:outDir", Sdf.ValueTypeNames.String, OUT_DIR),
        ("traffic:cameras", Sdf.ValueTypeNames.StringArray, cam_paths),
    ]:
        cp.CreateAttribute(name, typ).Set(val)

    n_links = build_traffic_data(stage)
    attach_behavior(cp)
    enable_panel()

    try:
        from omni.kit.viewport.utility import get_active_viewport

        get_active_viewport().camera_path = "/World/Cameras/overview"
    except Exception as e:
        carb.log_warn(f"[city] viewport camera not set: {e}")

    os.makedirs(HERE, exist_ok=True)
    stage.GetRootLayer().Export(os.path.join(HERE, "city.usda"))
    n = sum(1 for _ in stage.Traverse())
    carb.log_warn(f"[city] built: {GRID}x{GRID} junctions, {N_CARS} cars + {N_SPARE} spare, {N_PEDS} pedestrians, "
                  f"{n_links} detector links, data mode {DATA_MODE}, {n} prims. Press Play.")


build()
