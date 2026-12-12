"""City traffic Behavior Script (attached to /World/Traffic by build_city.py).

Tick model, chosen to mirror CARLA synchronous mode:
  - The Behavior Script owns the lifecycle: on_play / on_stop follow the Play button.
  - All agent logic runs in a PhysX step callback at a fixed dt (1/60 s), the analogue of
    CARLA's fixed_delta_seconds + world.tick(). Every step: read all body poses in one
    batch (omni.physics.tensors), decide speeds, write all velocities in one batch.
  - Cars and pedestrians are rigid bodies: the script sets their velocity, PhysX resolves
    contacts, so bumping and pushing are real collisions.
  - on_update (render-rate, only while playing) is the "sensor listen" side: every
    captureInterval simulated seconds it freezes the world (FREEZE_MODE), renders the CCTV
    cameras and writes RGB, 2D boxes, semantic masks and an annotated preview.
  - While playing, the viewport and cameras render with DLAA instead of DLSS (no motion trails).

Real traffic data (optional, /World/TrafficData, see traffic_data.py): once a data frame
(one minute of vehicle-detector readings) is due, the script writes it to the detector and
street-segment prims, and the simulation follows it: cars enter at the ends of the boundary
roads at the measured rate, turn in proportion to the measured flow downstream, cruise at the
measured speed and leave at the boundary. Passing cars are counted per segment and compared
with the measurement (GEH). With data:mode = off the traffic is the closed 80-car network.
"""

import asyncio
import json
import math
import os
import random
import time
import traceback

import carb
import numpy as np
import omni.physx
from omni.behavior.scripting.core import BehaviorScript
from pxr import Gf, Sdf, Vt

CYCLE = 28.0  # signal cycle (s): x green 0-9, x yellow 9-11, all red 11-14, y green 14-23, y yellow 23-25, all red 25-28
H_STOP = 11.0  # car centre stop distance from junction centre
H_EXIT = 7.5   # car centre lane-start distance after the junction
V_CAR = 11.0   # m/s (~40 km/h)
V_TURN = 5.0
V_PED = 1.3
PED_DT = 1.0 / 60.0  # the pedestrian logic runs on the fixed physics step
CCTV_DEFAULT = ["/World/Cameras/cctv_0", "/World/Cameras/cctv_1"]
RES = (1280, 720)
GATE_RP = True    # CCTV render products only render during a capture step
USE_FABRIC = True  # PhysX writes poses to Fabric instead of USD (much less per-frame USD traffic)
# Sensor readout on a frozen world (CARLA sync mode: the world does not advance while sensors render).
# FREEZE_MODE:
#   "hold"  - default. The logic clock stops and every body is held at zero velocity while PhysX keeps
#             stepping, so the renderer sees a static scene with valid (zero) motion and its temporal
#             history converges. Velocities are saved first and restored on release, and the first
#             logic step after release uses the saved velocities, so the traffic continues exactly as
#             if nothing happened (A/B, 120 s: contacts 4/18 and mean speed equal to no-freeze).
#   "pause" - pause the timeline instead. Physics untouched, but RTX temporal history does not
#             converge on a paused timeline (moving cars stayed semi-transparent even with 24 subframes).
#   "off"   - capture on the moving world (cars smear).
FREEZE_MODE = "hold"
FREEZE_SETTLE_STEPS = 2
RT_SUBFRAMES = 8
# Gated CCTV render products keep a denoiser/upscaler history that is 10 s old; render them for a
# few frames of the moving world first so the history is current before the frozen readout.
PREROLL_FRAMES = 6
# Render overrides applied while playing and restored on Stop. In RTX Real-Time 2.0 only DLSS (3)
# and DLAA (4) are accepted for /rtx/post/aa/op. DLSS (Performance) upscales from a low internal
# resolution and leaves trails behind small fast cars; DLAA renders at native resolution.
RENDER_OVERRIDES = {"/rtx/post/aa/op": 4}

# ---- real traffic data
DATA_ROOT = "/World/TrafficData"
STUB_SPAWN = 40.0     # cars enter / leave this far outside a boundary junction (the stubs are 45 m long)
SPAWN_CLEAR = 9.0     # a car enters only when no other car is within this distance of the entry point
SPAWN_V = 6.0         # entry speed (m/s)
MAX_PENDING = 5       # arrivals waiting outside one entry; more than that is counted as unserved demand
STRAIGHT_BIAS = 2.0   # turning weights = measured flow downstream, straight on counted double (assumption)
MIN_FLOW = 0.5        # pcu/min floor for turning weights, so no direction is impossible
# Measured speeds are clamped to this cruise range (m/s). The upper end is 45 km/h: the stop-line and
# car-following rules were tuned for V_CAR, and above about 14 m/s a car can no longer stop in time.
V_DATA_MIN, V_DATA_MAX = 4.0, 12.5
GEH_WARMUP = 60.0     # s before counting starts: the start state is random, not data
GEH_MIN_WINDOW = 300.0  # s of counting before the panel shows a GEH figure (short windows are mostly noise)
DEPOT_FAR = 1.0e5     # where parked cars are for the traffic logic (far away from everything)
# strip colour by measured speed (km/h): free / slow / congested. Thresholds are this demo's choice.
SPEED_COLORS = ((40.0, (0.15, 0.75, 0.25)), (25.0, (0.95, 0.7, 0.1)), (0.0, (0.85, 0.15, 0.1)))
LAMP_COLORS = {"green": (0.1, 0.9, 0.2), "yellow": (0.95, 0.75, 0.05), "red": (0.9, 0.1, 0.1)}


def _signal(phase, axis):
    if axis == "x":
        return "green" if phase < 9 else "yellow" if phase < 11 else "red"
    return "green" if 14 <= phase < 23 else "yellow" if 23 <= phase < 25 else "red"


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _speed_color(kmh, quality=0):
    for limit, col in SPEED_COLORS:
        if kmh >= limit:
            break
    if quality:  # value filled in from other detectors: washed out
        col = tuple(0.45 * c + 0.3 for c in col)
    return col


def _geh(sim_per_h, measured_per_h):
    """GEH statistic for two hourly flows; below 5 counts as a good match."""
    tot = sim_per_h + measured_per_h
    return math.sqrt(2.0 * (sim_per_h - measured_per_h) ** 2 / tot) if tot > 0 else 0.0


def _knob(name, default):
    """Tuning knobs can be overridden at runtime without editing this file, e.g.
    carb.settings.get_settings().set("/citytraffic/freezeMode", "off")."""
    v = carb.settings.get_settings().get(f"/citytraffic/{name}")
    return type(default)(v) if v is not None else default


class TrafficBehavior(BehaviorScript):
    # ------------------------------------------------------------ lifecycle
    def on_init(self):
        self._sub = None
        self._sim_view = None
        self._cars_view = None
        self._peds_view = None
        self._rps = []
        self._playing = False
        self._fallback = False
        self._busy = False
        self._rp_on = False
        self._rp_frames = 0
        self._paused = False
        self._cap_paused = False
        self._hold = False
        self._release = False
        self._held_steps = 0
        self._cars, self._peds = [], []
        self._data = None
        self._demand = False
        self._tele = []
        self._edge_v = {}
        self._edge_flow = {}

    def on_play(self):
        if self._paused and self._sub is not None:
            # resume after a pause (ours for a capture, or the user's): keep all state
            self._paused = False
            return
        try:
            self._load_params()
            self._init_data()
            self._init_agents()
            self._init_capture()
            self._set_fabric(USE_FABRIC)
            self._apply_render_overrides(True)
            self._log_render_settings()
            self._busy = False
            self._paused = self._cap_paused = False
            self._hold = self._release = False
            self._held_steps = 0
            self._sub = omni.physx.get_physx_interface().subscribe_physics_step_events(self._on_physics_step)
            self._playing = True
            self._log(f"play: {len(self._cars)} cars ({self._n_active()} on the road), {len(self._peds)} peds, "
                      f"{len(self._nodes)} junctions, freeze={self.k_freeze} preroll={self.k_preroll} "
                      f"subframes={self.k_subframes}, data={self._data['mode'] if self._data else 'off'}")
        except Exception:
            self._log("on_play failed\n" + traceback.format_exc())

    def on_pause(self):
        self._paused = True

    def on_stop(self):
        self._playing = False
        self._paused = self._cap_paused = False
        self._hold = self._release = False
        self._sub = None
        self._sim_view = self._cars_view = self._peds_view = None
        self._teardown_capture()
        self._set_fabric(False)
        self._apply_render_overrides(False)
        self._stop_data()
        try:
            self._set_all_lamps("red")
            self._write_stats(final=True)
        except Exception:
            pass
        self._log("stop")

    def on_destroy(self):
        # Called on script hot-reload / prim removal, possibly off the main thread:
        # only drop references here. Destroying Replicator render products from this
        # context deadlocked Kit (omni.syntheticdata destroy_node during reload).
        self._playing = False
        self._sub = None
        self._sim_view = self._cars_view = self._peds_view = None
        self._rps = []
        src = (self._data or {}).get("source")
        if src is not None:
            src.stop()

    # ------------------------------------------------------------ setup
    def _attr(self, name):
        return self.prim.GetAttribute(f"traffic:{name}").Get()

    def _load_params(self):
        self.G = int(self._attr("grid"))
        self.S = float(self._attr("spacing"))
        self.RW = float(self._attr("roadWidth"))
        self.LO = float(self._attr("laneOffset"))
        self.SW = float(self._attr("sidewalkWidth"))
        self.C = self.RW / 2 + self.SW / 2
        self.O = -(self.G - 1) * self.S / 2
        self.cap_dt = float(self._attr("captureInterval"))
        self.cap_max = int(self._attr("maxCaptures"))
        self.out_dir = self._attr("outDir")
        cams = self._attr("cameras")
        self.cams = [str(c) for c in cams] if cams else list(CCTV_DEFAULT)
        os.makedirs(self.out_dir, exist_ok=True)
        self.rng = random.Random(int(self._attr("seed")))
        self._nodes = [(i, j) for i in range(self.G) for j in range(self.G)]
        self._offset = {n: self.rng.uniform(0, CYCLE) for n in self._nodes}
        self._lamp_state = {}
        self._t = 0.0
        self._steps = 0
        self._logic_ms = 0.0
        self._wall0 = time.perf_counter()
        self._n_cap = 0
        self._next_cap = self.cap_dt
        self._cap_counts = {"car": 0, "person": 0}
        self._contacts = set()
        self._contact_events = {"car_car": 0, "car_person": 0}
        self._contacts_hint = 0
        self._cap_wall, self._held_total, self._steps_during_capture, self._not_ready = 0.0, 0, 0, 0
        self.k_freeze = _knob("freezeMode", FREEZE_MODE)
        self.k_preroll = _knob("preroll", PREROLL_FRAMES)
        self.k_subframes = _knob("rtSubframes", RT_SUBFRAMES)

    def _node_xy(self, n):
        return np.array([self.O + n[0] * self.S, self.O + n[1] * self.S])

    def _in_grid(self, n):
        return 0 <= n[0] < self.G and 0 <= n[1] < self.G

    def _phase(self, node):
        return (self._t + self._offset[node]) % CYCLE

    # ------------------------------------------------------------ cars
    def _extend_route(self, car):
        a, b = car["edge"]
        d1 = np.array([b[0] - a[0], b[1] - a[1]], float)
        options = []
        for dd in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            c = (b[0] + dd[0], b[1] + dd[1])
            if c != a and (self._in_grid(c) or self._demand):  # with data-driven demand cars may leave the grid
                options.append(c)
        straight = (b[0] + int(d1[0]), b[1] + int(d1[1]))
        if self._demand:
            c = self.rng.choices(options, weights=[self._turn_weight(b, o, o == straight) for o in options])[0]
        else:
            c = straight if straight in options and self.rng.random() < 0.5 else self.rng.choice(options)
        d2 = np.array([c[0] - b[0], c[1] - b[1]], float)
        r1, r2 = np.array([d1[1], -d1[0]]), np.array([d2[1], -d2[0]])
        B = self._node_xy(b)
        p0 = B - d1 * H_STOP + r1 * self.LO
        p2 = B + d2 * H_EXIT + r2 * self.LO
        ctrl = (p0 + p2) / 2 if np.allclose(d1, d2) else p0 + d1 * float(np.dot(p2 - p0, d1))
        axis = "x" if abs(d1[0]) > 0 else "y"
        cross = d1[0] * d2[1] - d1[1] * d2[0]  # > 0: left turn (x east, y north)
        car["wps"].append({"p": p0, "kind": "stop", "node": b, "axis": axis, "turn": not np.allclose(d1, d2),
                           "left": cross > 0.5, "d1": d1, "r1": r1, "edge": (a, b)})
        for t in (0.25, 0.5, 0.75):
            q = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * ctrl + t * t * p2
            car["wps"].append({"p": q, "kind": "curve", "edge": (b, c)})
        car["wps"].append({"p": p2, "kind": "lane", "edge": (b, c)})
        car["edge"] = (b, c)
        if not self._in_grid(c):  # leaving: drive to the end of the stub, where the car is taken off the road
            car["wps"].append({"p": B + d2 * STUB_SPAWN + r2 * self.LO, "kind": "exit", "edge": (b, c)})
            car["exiting"] = True

    def _turn_weight(self, b, c, straight):
        """Weight of continuing from junction b towards c. No turning counts are published, so the
        measured flow downstream stands in for them."""
        if self._in_grid(c):
            f = max(self._edge_flow.get((b, c), MIN_FLOW), MIN_FLOW)
        else:  # leaving the network: what the last segment in that direction carries
            f = max(self._edge_flow.get(((2 * b[0] - c[0], 2 * b[1] - c[1]), b), MIN_FLOW), MIN_FLOW)
        return f * (STRAIGHT_BIAS if straight else 1.0)

    def _n_active(self):
        return sum(1 for c in self._cars if not c.get("parked"))

    def _init_agents(self):
        stage = self.stage
        self._cars, self._peds = [], []
        car_root = stage.GetPrimAtPath("/World/Traffic/Cars")
        for p in sorted(car_root.GetChildren(), key=lambda q: q.GetName()):
            e = p.GetAttribute("traffic:edge").Get()
            car = {"path": str(p.GetPath()), "edge": ((e[0], e[1]), (e[2], e[3])), "wps": [], "v": 0.0,
                   "stuck": 0.0, "ghost": 0.0}
            car["edge0"] = car["edge"]
            depot = p.GetAttribute("traffic:depot")
            car["depot"] = tuple(depot.Get()) if depot else None
            parked = p.GetAttribute("traffic:parked")
            if parked and parked.Get():
                car["parked"] = True  # spare car waiting in the depot under the city
            else:
                self._extend_route(car)
                self._extend_route(car)
            self._cars.append(car)
        ped_root = stage.GetPrimAtPath("/World/Traffic/Peds")
        for p in sorted(ped_root.GetChildren(), key=lambda q: q.GetName()):
            f = tuple(p.GetAttribute("traffic:from").Get())
            t = tuple(p.GetAttribute("traffic:to").Get())
            self._peds.append({"path": str(p.GetPath()), "prev": f, "target": t, "cross": None,
                               "jit": self.rng.uniform(-0.6, 0.6), "v": self.rng.uniform(0.9, 1.6)})
        self._lamps = {}
        for n in self._nodes:
            for name in "EWNS":
                prim = stage.GetPrimAtPath(f"/World/Signals/lamp_{n[0]}_{n[1]}_{name}")
                if prim:
                    self._lamps.setdefault((n, "x" if name in "EW" else "y"), []).append(prim)

    # ------------------------------------------------------------ pedestrians
    def _corner_xy(self, c, jit=0.0):
        base = self._node_xy((c[0], c[1]))
        return base + np.array([c[2] * (self.C + jit), c[3] * (self.C + jit)])

    def _ped_options(self, c):
        i, j, sx, sy = c
        opts = []
        if sx == 1 and i + 1 < self.G:
            opts.append(((i + 1, j, -1, sy), None))
        if sx == -1 and i - 1 >= 0:
            opts.append(((i - 1, j, 1, sy), None))
        if sy == 1 and j + 1 < self.G:
            opts.append(((i, j + 1, sx, -1), None))
        if sy == -1 and j - 1 >= 0:
            opts.append(((i, j - 1, sx, 1), None))
        opts.append(((i, j, -sx, sy), "x"))  # walk along x across the y-road
        opts.append(((i, j, sx, -sy), "y"))  # walk along y across the x-road
        return opts

    def _ped_next(self, ped):
        here = ped["target"]
        opts = [o for o in self._ped_options(here) if o[0] != ped["prev"]] or self._ped_options(here)
        weights = [0.6 if o[1] else 1.0 for o in opts]
        nxt, cross = self.rng.choices(opts, weights=weights)[0]
        ped["prev"], ped["target"], ped["cross"] = here, nxt, cross
        ped["waiting"] = cross is not None

    def _ped_may_cross(self, ped):
        node = (ped["prev"][0], ped["prev"][1])
        ph = self._phase(node)
        if ped["cross"] == "x":
            return ph < 6.0  # x traffic green with >= 3 s left: y-road traffic is stopped
        return 14.0 <= ph < 20.0

    # ------------------------------------------------------------ physics tick
    def _ensure_views(self):
        if self._cars_view is not None or self._fallback:
            return True
        try:
            self._create_tensor_views()
        except Exception:
            self._fallback = True
            self._log("tensor API unavailable, using per-body PhysX/USD fallback\n" + traceback.format_exc())
            if self._demand:  # entering and leaving cars are moved with the tensor API
                self._demand = False
                self._log("data-driven demand disabled (needs the tensor API); speeds and colours still follow the data")
                for car in self._cars:
                    if not car.get("parked"):
                        car.update(edge=car["edge0"], wps=[])
                        car.pop("exiting", None)
                        self._extend_route(car)
                        self._extend_route(car)
        return True

    def _create_tensor_views(self):
        import omni.physics.tensors as pt

        stage_id = self.usd_context.get_stage_id()
        self._sim_view = pt.create_simulation_view("numpy", stage_id=stage_id)
        self._sim_view.set_subspace_roots("/")
        self._cars_view = self._sim_view.create_rigid_body_view("/World/Traffic/Cars/car_*")
        self._peds_view = self._sim_view.create_rigid_body_view("/World/Traffic/Peds/ped_*")
        for view, agents, name in ((self._cars_view, self._cars, "cars"), (self._peds_view, self._peds, "peds")):
            paths = list(getattr(view, "prim_paths", []) or [])
            if paths:
                order = {a["path"]: k for k, a in enumerate(agents)}
                agents[:] = [agents[order[p]] for p in paths]
            self._log(f"tensor view {name}: count={getattr(view, 'count', '?')} paths_matched={bool(paths)}")

    def _on_physics_step(self, dt):
        if not self._playing:
            return
        t0 = time.perf_counter()
        try:
            self._ensure_views()
            if self._hold:
                self._hold_step()
                return
            self._t += dt
            self._steps += 1
            self._update_lamps()
            if self._fallback:
                car_tf, car_vel = self._read_bodies(self._cars)
                ped_tf, ped_vel = self._read_bodies(self._peds)
            else:
                car_tf = self._cars_view.get_transforms()
                car_vel = self._cars_view.get_velocities()
                ped_tf = self._peds_view.get_transforms()
                ped_vel = self._peds_view.get_velocities()
            if self._release:
                # first step after a capture hold: continue from the velocities saved before it
                car_vel, ped_vel = self._saved_vel
                self._release = False
            if self._demand:
                car_tf = np.array(car_tf, dtype=np.float32, copy=True)   # entering / leaving cars are written here
                car_vel = np.array(car_vel, dtype=np.float32, copy=True)
                self._demand_step(car_tf, car_vel)
            new_car_vel = self._step_cars(car_tf, car_vel, ped_tf, dt)
            new_ped_vel = self._step_peds(ped_tf, ped_vel)
            if self._fallback:
                self._write_velocities(self._cars, new_car_vel)
                self._write_velocities(self._peds, new_ped_vel)
            else:
                if self._tele:  # cars that entered or left this step: move the bodies
                    self._cars_view.set_transforms(car_tf, np.array(sorted(set(self._tele)), dtype=np.int32))
                    self._tele = []
                self._cars_view.set_velocities(new_car_vel, np.arange(len(self._cars), dtype=np.int32))
                self._peds_view.set_velocities(new_ped_vel, np.arange(len(self._peds), dtype=np.int32))
            if self._data is not None and self._steps % 30 == 0:
                self._data_tick(30 * dt)
            if self._steps == 1:
                self._log(f"first step ok (fallback={self._fallback})")
            if self._steps % 300 == 0:
                self._write_stats()
        except Exception:
            self._playing = False
            self._log("physics step failed, traffic stopped\n" + traceback.format_exc())
        self._logic_ms += (time.perf_counter() - t0) * 1000.0

    def _read_bodies(self, agents):
        px = omni.physx.get_physx_interface()
        tf = np.zeros((len(agents), 7), dtype=np.float32)
        vel = np.zeros((len(agents), 6), dtype=np.float32)
        for k, a in enumerate(agents):
            r = px.get_rigidbody_transformation(a["path"])
            tf[k, 0:3] = r["position"]
            tf[k, 3:7] = r["rotation"]  # x, y, z, w
            v = self.stage.GetPrimAtPath(a["path"]).GetAttribute("physics:velocity").Get()
            if v is not None:
                vel[k, 0:3] = (v[0], v[1], v[2])
        return tf, vel

    def _write_velocities(self, agents, out):
        with Sdf.ChangeBlock():
            for k, a in enumerate(agents):
                prim = self.stage.GetPrimAtPath(a["path"])
                prim.GetAttribute("physics:velocity").Set(Gf.Vec3f(float(out[k, 0]), float(out[k, 1]), float(out[k, 2])))
                prim.GetAttribute("physics:angularVelocity").Set(Gf.Vec3f(0.0, 0.0, math.degrees(float(out[k, 5]))))

    def _set_vel(self, car_vel, ped_vel):
        if self._fallback:
            self._write_velocities(self._cars, car_vel)
            self._write_velocities(self._peds, ped_vel)
        else:
            self._cars_view.set_velocities(car_vel, np.arange(len(self._cars), dtype=np.int32))
            self._peds_view.set_velocities(ped_vel, np.arange(len(self._peds), dtype=np.int32))

    def _hold_step(self):
        """One PhysX step of a capture hold: save velocities on the first step, then keep every body still."""
        if self._held_steps == 0:
            if self._fallback:
                _, cv = self._read_bodies(self._cars)
                _, pv = self._read_bodies(self._peds)
            else:
                cv = np.array(self._cars_view.get_velocities(), dtype=np.float32, copy=True)
                pv = np.array(self._peds_view.get_velocities(), dtype=np.float32, copy=True)
            self._saved_vel = (cv, pv)
        self._set_vel(np.zeros((len(self._cars), 6), np.float32), np.zeros((len(self._peds), 6), np.float32))
        self._held_steps += 1

    def _end_hold(self):
        # Bodies stay at zero velocity until the next logic step, which reads the unchanged poses,
        # takes the saved velocities as the current state and commands new ones as usual.
        if self._hold and self._held_steps > 0:
            self._release = True
        self._hold = False

    def _step_cars(self, tf, vel, ped_tf, dt):
        n = len(self._cars)
        pos = np.asarray(tf[:, :2], dtype=np.float64)
        qx, qy, qz, qw = (np.asarray(tf[:, k], dtype=np.float64) for k in (3, 4, 5, 6))
        yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        fwd = np.stack([np.cos(yaw), np.sin(yaw)], 1)
        left = np.stack([-np.sin(yaw), np.cos(yaw)], 1)
        speed = np.einsum("ij,ij->i", np.asarray(vel[:, :2], dtype=np.float64), fwd)
        parked = np.array([bool(c.get("parked")) for c in self._cars])
        if parked.any():  # spare cars are in the depot: keep them out of everybody's way
            pos[parked, 0] = DEPOT_FAR + 50.0 * np.arange(n)[parked]
            pos[parked, 1] = DEPOT_FAR
            speed[parked] = 0.0

        # obstacles ahead (cars + pedestrians) in each car's lane corridor
        ped_xy = np.asarray(ped_tf[:, :2], dtype=np.float64)
        on_road = self._on_carriageway(ped_xy)
        obst = np.concatenate([pos, ped_xy], 0)
        lat_lim = np.concatenate([np.full(n, 1.8), np.where(on_road, 1.5, -1.0)])
        rel = obst[None, :, :] - pos[:, None, :]
        f = np.einsum("ijk,ik->ij", rel, fwd)
        l = np.abs(np.einsum("ijk,ik->ij", rel, left))
        mask = (f > 0.5) & (f < 22.0) & (l < lat_lim[None, :])
        mask[np.arange(n), np.arange(n)] = False
        gap = np.where(mask, f, np.inf).min(1)
        if self._steps % 6 == 0:
            self._count_contacts(f, l, n)

        out = np.zeros((n, 6), dtype=np.float32)
        out[:, 2] = vel[:, 2]
        for k, car in enumerate(self._cars):
            if parked[k]:
                continue
            while len(car["wps"]) < 8 and not car.get("exiting"):
                self._extend_route(car)
            wp = car["wps"][0]
            to = wp["p"] - pos[k]
            dist = float(np.hypot(*to))
            v_des = self._edge_v.get(wp.get("edge"), V_CAR)  # measured speed of this street segment, if any
            held = False
            if wp["kind"] == "exit":
                if dist < 3.0:
                    self._park(k, car, tf, out)
                    continue
            elif wp["kind"] == "stop":
                state = _signal(self._phase(wp["node"]), wp["axis"])
                if state == "red" or (state == "yellow" and dist > 6.0):
                    v_des = min(v_des, max(0.0, (dist - 0.3) * 0.8))
                    held = dist < 25.0
                    if dist < 2.5:
                        v_des = 0.0
                elif dist < 4.0 and self._must_wait(k, wp, pos, fwd, speed):
                    v_des, held = 0.0, True
                else:
                    if wp["turn"] and dist < 15.0:
                        v_des = min(v_des, V_TURN + dist * 0.4)
                    if dist < 2.5:
                        if self._data is not None:
                            self._count_passage(wp["edge"])
                        car["wps"].pop(0)
                        continue_wp = car["wps"][0]
                        to = continue_wp["p"] - pos[k]
            elif dist < (1.8 if wp["kind"] == "curve" else 2.5):
                car["wps"].pop(0)
                to = car["wps"][0]["p"] - pos[k]
            if car["wps"][0]["kind"] == "curve":
                v_des = min(v_des, V_TURN)
            # car following / pedestrian yield
            if np.isfinite(gap[k]):
                # normal headway 7 m centre-to-centre; when breaking a junction deadlock, creep to 4.8 m
                min_gap = 4.8 if car["ghost"] > 0 else 7.0
                v_des = min(v_des, max(0.0, (gap[k] - min_gap) * 0.9))
            if car["ghost"] > 0:
                car["ghost"] -= dt
            # heading control
            err = _wrap(math.atan2(to[1], to[0]) - yaw[k])
            v_des *= max(0.25, math.cos(err)) if abs(err) < math.pi / 2 else 0.25
            # acceleration limits
            v = car["v"]
            v += float(np.clip(v_des - v, -6.0 * dt, 3.0 * dt))
            car["v"] = max(0.0, v)
            if car["v"] < 0.2:  # how long this car has been standing, for the stats
                car["still"] = car.get("still", 0.0) + dt
                car["xy"] = (round(float(pos[k, 0]), 1), round(float(pos[k, 1]), 1), wp["kind"], bool(held))
            else:
                car["still"] = 0.0
            # deadlock breaker: stopped for 12 s while not at a red light
            if car["v"] < 0.2 and not held and self._in_junction(pos[k]):
                car["stuck"] += dt
                if car["stuck"] > 15.0:
                    car["ghost"], car["stuck"] = 3.0, 0.0
            else:
                car["stuck"] = 0.0
            out[k, 0:2] = fwd[k] * car["v"]
            out[k, 5] = float(np.clip(2.5 * err, -1.2, 1.2)) * min(1.0, car["v"] / 2.0 + 0.2)
        self._last_speed = float(np.mean(np.maximum(speed[~parked], 0.0))) if not parked.all() else 0.0
        return out

    # ------------------------------------------------------------ real traffic data
    def _script_dir(self):
        f = globals().get("__file__")
        if not f:
            f = self.prim.GetAttribute("omni:scripting:scripts").Get()[0].path
        return os.path.dirname(os.path.abspath(f))

    def _init_data(self):
        """Read /World/TrafficData and open the data source. Any failure leaves the traffic in the closed
        network mode (data off) and is written to the log."""
        self._cars, self._peds = [], []
        self._data, self._demand, self._tele = None, False, []
        self._edge_v, self._edge_flow = {}, {}
        root = self.stage.GetPrimAtPath(DATA_ROOT)
        if not root:
            return
        get = lambda name, default: (lambda v: default if v is None else v)(root.GetAttribute(f"data:{name}").Get())
        mode = str(_knob("dataMode", str(get("mode", "off"))))
        try:
            from pxr import UsdGeom

            vis = UsdGeom.Imageable(root)
            vis.MakeVisible() if mode != "off" and get("overlay", True) else vis.MakeInvisible()
        except Exception:
            pass
        try:  # what the panel shows until the first data frame
            with Sdf.ChangeBlock():
                root.GetAttribute("data:time").Set("off" if mode == "off" else "")
                for name in ("sim:activeCars", "sim:entered", "sim:exited", "sim:unserved"):
                    root.GetAttribute(name).Set(0)
                root.GetAttribute("sim:gehPctUnder5").Set(-1.0)
        except Exception:
            pass
        if mode == "off":
            return
        try:
            import importlib.util

            here = self._script_dir()
            spec = importlib.util.spec_from_file_location("citytwin_traffic_data", os.path.join(here, "traffic_data.py"))
            td = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(td)
            full = lambda rel: rel if os.path.isabs(rel) else os.path.join(here, rel)
            with open(full(str(get("mappingFile", "data/mapping_taoyuan.json"))), encoding="utf-8") as fh:
                mapping = json.load(fh)
            if int(mapping["grid"]) != self.G:
                raise ValueError(f"mapping is for a {mapping['grid']}x{mapping['grid']} grid, the city is {self.G}x{self.G}")
            if mode == "live":
                source = td.LiveSource()
            else:
                source = td.ReplaySource(full(str(get("replayFile", ""))), float(_knob("frameSeconds", float(get("frameSeconds", 60.0)))))
            self._setup_data(td, mapping, source, mode, float(_knob("flowScale", float(get("flowScale", 0.3)))))
            self._data["root"] = root
            self._data["stations"] = {}
            for key in mapping["stations"]:
                prim = self.stage.GetPrimAtPath(f"{DATA_ROOT}/Stations/{td.prim_name(key)}")
                if prim:
                    self._data["stations"][key] = prim
            self._data["strips"] = {}
            for ek in mapping["segments"]:
                prim = self.stage.GetPrimAtPath(f"{DATA_ROOT}/Edges/{td.prim_name(ek)}")
                if prim:
                    self._data["strips"][ek] = prim
            source.start()
            self._data_tick(0.0)
            self._log(f"data: mode={mode}, {len(self._data['stations'])} detector links, flowScale={self._data['scale']}, "
                      f"source={getattr(source, 'path', getattr(source, 'url', ''))}")
        except Exception:
            self._data, self._demand = None, False
            self._edge_v, self._edge_flow = {}, {}
            self._log("traffic data unavailable, running the closed network\n" + traceback.format_exc())

    def _setup_data(self, td, mapping, source, mode, scale, demand=True):
        """Pure-logic part of the data mode (no USD), also used by the offline test."""
        G = self.G
        self._data = {"td": td, "mapping": mapping, "source": source, "mode": mode, "scale": float(scale),
                      "frame": None, "time": "", "edges": {}, "t0": self._t + GEH_WARMUP,
                      "count": {}, "expect": {}, "frame_count": {}, "entered": 0, "exited": 0, "arrivals": 0,
                      "unserved": 0, "stations": {}, "strips": {}, "root": None, "frames_seen": 0}
        self._drng = random.Random(self.rng.getrandbits(32))   # arrivals have their own stream
        self._demand = bool(demand)
        self._entries = []
        for i in range(G):
            for j in range(G):
                for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    a = (i - d[0], j - d[1])
                    if not self._in_grid(a):  # (i, j) is on the boundary and d points into the city
                        B, dv = self._node_xy((i, j)), np.array(d, float)
                        p = B - dv * STUB_SPAWN + np.array([d[1], -d[0]], float) * self.LO
                        self._entries.append({"a": a, "b": (i, j), "first": ((i, j), (i + d[0], j + d[1])), "p": p, "d": dv,
                                              "yaw": math.atan2(d[1], d[0]), "rate": 0.0, "next": math.inf, "pending": 0})

    def _apply_frame(self, seq, when, readings):
        """A new data frame: per-segment flow and speed for the logic, values and colours for the prims."""
        d = self._data
        td = d["td"]
        edges = td.edge_readings(readings, d["mapping"])
        d["frame"], d["time"], d["edges"] = seq, when or "", edges
        d["frames_seen"] += 1
        self._edge_flow, self._edge_v = {}, {}
        for ek, e in edges.items():
            a, b = td.parse_edge(ek)
            self._edge_flow[(a, b)] = e["pcu"]
            self._edge_v[(a, b)] = min(V_DATA_MAX, max(V_DATA_MIN, e["speed"] / 3.6))
        for en in self._entries:  # the stubs take the values of the first / last segment of their road
            b, c = en["first"]
            self._edge_v[(en["a"], b)] = self._edge_v.get((b, c), V_CAR)
            self._edge_v[(b, en["a"])] = self._edge_v.get((c, b), V_CAR)
            self._set_entry_rate(en)
        # simulated flow of the frame that just ended, per segment
        sim = {}
        now = dict(d["count"])
        span = self._t - d.get("frame_t", self._t)
        if span > 0:
            for key, n in now.items():
                sim[key] = (n - d["frame_count"].get(key, 0)) * 60.0 / span
        d["frame_count"], d["frame_t"] = now, self._t
        if not d["stations"] and not d["strips"]:
            return
        with Sdf.ChangeBlock():
            for key, prim in d["stations"].items():
                r = readings.get(key)
                ok = bool(r and r[td.OK])
                prim.GetAttribute("vd:ok").Set(ok)
                prim.GetAttribute("vd:time").Set(d["time"])
                if ok:
                    prim.GetAttribute("vd:vehPerMin").Set(float(r[td.VEH]))
                    prim.GetAttribute("vd:pcuPerMin").Set(float(r[td.PCU_MIN]))
                    prim.GetAttribute("vd:speedKmh").Set(float(r[td.SPEED] if r[td.SPEED] is not None else -1.0))
                    prim.GetAttribute("vd:occupancyPct").Set(float(r[td.OCC] if r[td.OCC] is not None else -1.0))
            for ek, prim in d["strips"].items():
                e = edges[ek]
                prim.GetAttribute("flow:pcuPerMin").Set(float(e["pcu"]))
                prim.GetAttribute("flow:speedKmh").Set(float(e["speed"]))
                prim.GetAttribute("flow:quality").Set(int(e["q"]))
                prim.GetAttribute("flow:simVehPerMin").Set(float(sim.get(td.parse_edge(ek), 0.0)))
                prim.GetAttribute("primvars:displayColor").Set(Vt.Vec3fArray([Gf.Vec3f(*_speed_color(e["speed"], e["q"]))]))

    def _set_entry_rate(self, en):
        rate = self._edge_flow.get(en["first"], 0.0) * self._data["scale"] / 60.0   # vehicles per second
        if rate != en["rate"]:
            en["rate"] = rate
            en["next"] = self._t + self._drng.expovariate(rate) if rate > 0 else math.inf

    def _data_tick(self, span):
        """Twice a simulated second: pick up a new data frame, integrate the expected counts, publish status."""
        d = self._data
        if d["root"] is not None:
            v = d["root"].GetAttribute("data:flowScale").Get()
            v = float(_knob("flowScale", float(v))) if v is not None else d["scale"]
            if v != d["scale"]:  # the panel changed the scale while playing
                d["scale"] = v
                for en in self._entries:
                    self._set_entry_rate(en)
        fr = d["source"].frame_at(self._t)
        if fr is not None and fr[0] != d["frame"]:
            self._apply_frame(*fr)
        if self._t >= d["t0"] and span > 0:
            k = d["scale"] * span / 60.0
            for edge, flow in self._edge_flow.items():
                d["expect"][edge] = d["expect"].get(edge, 0.0) + flow * k
        if d["root"] is not None and self._steps % 60 == 0:
            g = self._geh_summary()
            root = d["root"]
            with Sdf.ChangeBlock():
                root.GetAttribute("data:time").Set(d["time"])
                root.GetAttribute("sim:activeCars").Set(self._n_active())
                root.GetAttribute("sim:entered").Set(d["entered"])
                root.GetAttribute("sim:exited").Set(d["exited"])
                root.GetAttribute("sim:unserved").Set(d["unserved"])
                root.GetAttribute("sim:gehPctUnder5").Set(
                    float(g["pct_under_5"]) if g["segments"] and g["window_s"] >= GEH_MIN_WINDOW else -1.0)

    def _demand_step(self, tf, vel):
        """Cars enter at the ends of the boundary stubs at the measured rate (Poisson arrivals)."""
        d = self._data
        xy = None
        for en in self._entries:
            while self._t >= en["next"]:
                en["next"] += self._drng.expovariate(en["rate"])
                en["pending"] += 1
                d["arrivals"] += 1
            if en["pending"] > MAX_PENDING:
                d["unserved"] += en["pending"] - MAX_PENDING
                en["pending"] = MAX_PENDING
            if not en["pending"]:
                continue
            if xy is None:
                on = [k for k, c in enumerate(self._cars) if not c.get("parked")]
                xy = np.asarray(tf[on, :2], dtype=np.float64) if on else np.zeros((0, 2))
            if len(xy) and float(np.hypot(xy[:, 0] - en["p"][0], xy[:, 1] - en["p"][1]).min()) < SPAWN_CLEAR:
                continue  # the entry is occupied: the arrival waits outside
            k = next((i for i, c in enumerate(self._cars) if c.get("parked")), None)
            if k is None:  # no spare car left
                d["unserved"] += en["pending"]
                en["pending"] = 0
                continue
            car = self._cars[k]
            car.update(parked=False, edge=(en["a"], en["b"]), wps=[], v=SPAWN_V, stuck=0.0, ghost=0.0)
            car.pop("exiting", None)
            self._extend_route(car)
            self._extend_route(car)
            tf[k, 0:3] = (en["p"][0], en["p"][1], 0.0)
            tf[k, 3:7] = (0.0, 0.0, math.sin(en["yaw"] / 2), math.cos(en["yaw"] / 2))
            vel[k, :] = 0.0
            vel[k, 0:2] = en["d"] * SPAWN_V
            self._tele.append(k)
            en["pending"] -= 1
            d["entered"] += 1
            xy = np.concatenate([xy, en["p"][None, :]], 0)

    def _park(self, k, car, tf, out):
        """A car reached the end of an exit stub: take it off the road and put it in the depot."""
        car.update(parked=True, wps=[], v=0.0, stuck=0.0, ghost=0.0)
        car.pop("exiting", None)
        home = car.get("depot") or (0.0, 0.0, -30.0)
        tf[k, 0:3] = home
        tf[k, 3:7] = (0.0, 0.0, 0.0, 1.0)
        out[k, :] = 0.0
        self._tele.append(k)
        if self._data is not None:
            self._data["exited"] += 1

    def _count_passage(self, edge):
        d = self._data
        if self._t >= d["t0"]:
            d["count"][edge] = d["count"].get(edge, 0) + 1

    def _geh_summary(self):
        """Simulated against measured flow per street segment since the end of the warm-up.

        Measured = detector flow in pcu/min x flowScale, integrated over the same window. Only segments
        with their own working detector in the current frame count as measured; the rest is reported
        separately because their target value is itself an estimate.
        """
        d = self._data
        window = self._t - d["t0"]
        out = {"window_s": round(max(0.0, window), 1), "segments": 0, "pct_under_5": None, "median": None,
               "measured_segments": 0, "measured_pct_under_5": None, "measured_median": None,
               "sim_veh": 0, "expected_veh": 0.0, "worst": []}
        if window <= 0 or not d["edges"]:
            return out
        td, per_h = d["td"], 3600.0 / window
        rows = []
        for ek, e in d["edges"].items():
            edge = td.parse_edge(ek)
            n, x = d["count"].get(edge, 0), d["expect"].get(edge, 0.0)
            rows.append((_geh(n * per_h, x * per_h), ek, n, x, e["q"]))
        for name, sel in (("", rows), ("measured_", [r for r in rows if r[4] == 0])):
            if sel:
                g = sorted(r[0] for r in sel)
                out[name + "segments"] = len(sel)
                out[name + "pct_under_5"] = round(100.0 * sum(v < 5.0 for v in g) / len(g), 1)
                out[name + "median"] = round(g[len(g) // 2], 2)
                n, x = np.array([r[2] for r in sel], float), np.array([r[3] for r in sel], float)
                if len(sel) > 2 and n.std() > 0 and x.std() > 0:
                    out[name + "r"] = round(float(np.corrcoef(n, x)[0, 1]), 3)
        out["sim_veh"] = int(sum(r[2] for r in rows))
        out["expected_veh"] = round(sum(r[3] for r in rows), 1)
        out["worst"] = [{"segment": r[1], "geh": round(r[0], 1), "sim": r[2], "expected": round(r[3], 1), "quality": r[4]}
                        for r in sorted(rows, reverse=True)[:5]]
        return out

    def _data_stats(self):
        d = self._data
        if d is None:
            return {"mode": "off"}
        src = d["source"]
        speeds = [e["speed"] for e in d["edges"].values()]
        flows = [e["pcu"] for e in d["edges"].values()]
        return {
            "mode": d["mode"], "source": os.path.basename(src.path) if hasattr(src, "path") else getattr(src, "url", ""),
            "frame_time": d["time"], "frames_used": d["frames_seen"], "flow_scale": d["scale"],
            "demand_driven": self._demand, "cars_on_road": self._n_active(), "cars_in_depot": len(self._cars) - self._n_active(),
            "arrivals": d["arrivals"], "entered": d["entered"], "exited": d["exited"], "unserved": d["unserved"],
            "measured_mean_speed_kmh": round(sum(speeds) / len(speeds), 1) if speeds else None,
            "measured_total_pcu_per_min": round(sum(flows), 1) if flows else None,
            "segments_by_quality": {str(q): sum(1 for e in d["edges"].values() if e["q"] == q) for q in range(4)},
            "live_errors": getattr(src, "errors", 0),
            "geh": self._geh_summary(),
        }

    def _stop_data(self):
        d = self._data
        if d is not None:
            try:
                d["source"].stop()
            except Exception:
                pass

    def _nearest_line_dist(self, v):
        g = np.clip(np.round((v - self.O) / self.S), 0, self.G - 1)
        return np.abs(v - (self.O + g * self.S))

    def _on_carriageway(self, xy):
        """True where a point lies on a road surface (not on a sidewalk)."""
        dx = self._nearest_line_dist(xy[:, 0])
        dy = self._nearest_line_dist(xy[:, 1])
        return (dx < self.RW / 2 - 0.2) | (dy < self.RW / 2 - 0.2)

    def _in_junction(self, p):
        dx = self._nearest_line_dist(np.array([p[0]]))[0]
        dy = self._nearest_line_dist(np.array([p[1]]))[0]
        return dx < H_STOP and dy < H_STOP

    def _must_wait(self, k, wp, pos, fwd, speed):
        """At a green stop line: don't block the box, and yield left turns to oncoming traffic."""
        node = self._node_xy(wp["node"])
        rel = pos - node
        half = self.RW / 2 + 3.0
        inside = (np.abs(rel[:, 0]) < half) & (np.abs(rel[:, 1]) < half) & (speed < 1.5)
        inside[k] = False
        if inside.any():
            return True
        if wp.get("left"):
            d1, r1 = wp["d1"], wp["r1"]
            along = rel @ d1           # > 0: beyond the junction centre (far side)
            side = rel @ r1            # < 0: left of our lane = oncoming lanes
            toward = fwd @ (-d1)       # heading at us
            onc = (along > -3.0) & (along < 40.0) & (side < 0.0) & (side > -6.0) & (toward > 0.7)
            onc[k] = False
            for j in np.where(onc)[0]:
                wj = self._cars[j]["wps"][0]
                if wj["kind"] == "stop" and wj.get("left") and wj["node"] == wp["node"] and speed[j] < 1.0:
                    continue  # opposing left turns pass each other
                if speed[j] < 1.0 and along[j] > H_STOP + 4.0:
                    continue  # standing in a queue behind its leader: it cannot reach the junction yet
                return True
        return False

    def _count_contacts(self, f, l, n):
        """Body-on-body contacts (approximate box overlap in each car's frame), counted once per new pair."""
        af = np.abs(f)
        cc = (af[:, :n] < 4.5) & (l[:, :n] < 1.85)
        cc[np.arange(n), np.arange(n)] = False
        cp = (af[:, n:] < 2.5) & (l[:, n:] < 1.15)
        now = {("cc", min(a, b), max(a, b)) for a, b in zip(*np.where(cc))}
        now |= {("cp", int(a), int(b)) for a, b in zip(*np.where(cp))}
        for key in now - self._contacts:
            self._contact_events["car_car" if key[0] == "cc" else "car_person"] += 1
        self._contacts = now

    def _step_peds(self, tf, vel):
        out = np.zeros((len(self._peds), 6), dtype=np.float32)
        out[:, 2] = vel[:, 2]
        for k, ped in enumerate(self._peds):
            p = np.asarray(tf[k, :2], dtype=np.float64)
            goal = self._corner_xy(ped["target"], ped["jit"])
            to = goal - p
            dist = float(np.hypot(*to))
            if dist < 0.6:
                self._ped_next(ped)
                continue
            if ped.get("waiting"):
                if self._ped_may_cross(ped):
                    ped["waiting"] = False
                else:
                    continue  # wait at the kerb
            step = to / dist
            # A pedestrian walking into a standing car is held by PhysX while the car waits for the
            # pedestrian in front of it: neither would ever move. After a second of making no progress
            # the pedestrian walks around the obstacle, alternating sides.
            if ped.get("dodge", 0.0) > 0.0:
                ped["dodge"] -= PED_DT
                side = ped["dodge_side"]
                step = 0.35 * step + 0.94 * np.array([-step[1] * side, step[0] * side])
            elif float(np.hypot(vel[k, 0], vel[k, 1])) < 0.25 * ped["v"]:
                ped["blocked"] = ped.get("blocked", 0.0) + PED_DT
                if ped["blocked"] > 1.0:
                    ped["blocked"], ped["dodge"] = 0.0, 1.5
                    ped["dodge_side"] = -ped.get("dodge_side", -1.0)
            else:
                ped["blocked"] = 0.0
            out[k, 0:2] = step * ped["v"]
        return out

    # ------------------------------------------------------------ signals
    def _update_lamps(self):
        changes = []
        for (n, axis), prims in self._lamps.items():
            s = _signal(self._phase(n), axis)
            if self._lamp_state.get((n, axis)) != s:
                self._lamp_state[(n, axis)] = s
                changes.append((prims, s))
        if changes:
            with Sdf.ChangeBlock():
                for prims, s in changes:
                    for prim in prims:
                        prim.GetAttribute("primvars:displayColor").Set(Vt.Vec3fArray([Gf.Vec3f(*LAMP_COLORS[s])]))

    def _set_all_lamps(self, s):
        for prims in getattr(self, "_lamps", {}).values():
            for prim in prims:
                prim.GetAttribute("primvars:displayColor").Set(Vt.Vec3fArray([Gf.Vec3f(*LAMP_COLORS[s])]))

    # ------------------------------------------------------------ capture (Replicator)
    def _init_capture(self):
        import omni.replicator.core as rep

        rep.orchestrator.set_capture_on_play(False)
        self._rps = []
        for cam in self.cams:
            rp = rep.create.render_product(cam, RES)
            annots = {
                "rgb": rep.AnnotatorRegistry.get_annotator("rgb"),
                "bbox": rep.AnnotatorRegistry.get_annotator("bounding_box_2d_tight", init_params={"semanticTypes": ["class"]}),
                "seg": rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": True}),
            }
            for a in annots.values():
                a.attach([rp])
            self._rps.append((cam, rp, annots))
        self._set_rp_updates(not GATE_RP)

    def _set_rp_updates(self, on):
        for _, rp, _ in self._rps:
            try:
                rp.hydra_texture.set_updates_enabled(on)
            except Exception as e:
                if on:
                    self._log(f"render product gating unavailable: {e}")
        self._rp_on = on
        self._rp_frames = 0

    def _teardown_capture(self):
        for _, rp, annots in self._rps:
            for a in annots.values():
                try:
                    a.detach()
                except Exception:
                    pass
            try:
                rp.destroy()
            except Exception:
                pass
        self._rps = []

    def on_update(self, current_time, delta_time):
        if not self._playing or not self._rps or self._busy:
            return
        if self._n_cap >= self.cap_max or self._t < self._next_cap:
            return
        self._busy = True
        asyncio.ensure_future(self._capture_async())

    async def _capture_async(self):
        """Sensor side of the tick: refresh the CCTV render history on the moving world, pause the
        timeline (no PhysX steps), render RT_SUBFRAMES frames of the frozen scene, read the
        annotators, resume."""
        import omni.replicator.core as rep

        import omni.kit.app
        import omni.timeline

        app = omni.kit.app.get_app()
        tl = omni.timeline.get_timeline_interface()
        t0 = time.perf_counter()
        try:
            if GATE_RP:
                self._set_rp_updates(True)
            for _ in range(self.k_preroll):  # refresh temporal history on the moving world
                await app.next_update_async()
            if not self._playing:
                return
            if self.k_freeze == "hold":
                self._hold, self._held_steps = True, 0
                for _ in range(60):  # until PhysX has taken a couple of zero-velocity steps
                    if self._held_steps >= FREEZE_SETTLE_STEPS or not self._playing:
                        break
                    await app.next_update_async()
                steps0 = self._steps
                await rep.orchestrator.step_async(rt_subframes=self.k_subframes, pause_timeline=False)
                self._steps_during_capture = getattr(self, "_steps_during_capture", 0) + self._steps - steps0
                self._held_total = getattr(self, "_held_total", 0) + self._held_steps
            elif self.k_freeze == "pause":
                self._cap_paused = True
                tl.pause()
                await app.next_update_async()
                steps0 = self._steps
                await rep.orchestrator.step_async(rt_subframes=self.k_subframes, delta_time=0.0, pause_timeline=True)
                self._steps_during_capture = getattr(self, "_steps_during_capture", 0) + self._steps - steps0
            else:
                await rep.orchestrator.step_async(rt_subframes=self.k_subframes, pause_timeline=False)
            ok = self._capture()
            self._next_cap += self.cap_dt if ok else 0.25
        except Exception:
            self._log("capture failed\n" + traceback.format_exc())
            self._next_cap += self.cap_dt
        finally:
            if GATE_RP and self._rps:
                self._set_rp_updates(False)
            self._end_hold()
            if self._cap_paused:
                self._cap_paused = False
                if self._sub is not None and not tl.is_playing():
                    tl.play()
            self._busy = False
            self._cap_wall = getattr(self, "_cap_wall", 0.0) + time.perf_counter() - t0

    RENDER_KEYS = ("/rtx/rendermode", "/rtx/post/aa/op", "/rtx/post/dlss/execMode",
                   "/rtx-transient/dlssg/enabled", "/rtx/post/motionblur/enabled",
                   "/app/useFabricSceneDelegate", "/rtx/hydra/motionVectors/enabled")

    def _apply_render_overrides(self, on):
        s = carb.settings.get_settings()
        if on:
            self._render_saved = {k: s.get(k) for k in RENDER_OVERRIDES}
            for k, v in RENDER_OVERRIDES.items():
                s.set(k, v)
        else:
            for k, v in (getattr(self, "_render_saved", None) or {}).items():
                if v is not None:
                    s.set(k, v)
            self._render_saved = None

    def _log_render_settings(self):
        s = carb.settings.get_settings()
        self._log("render: " + ", ".join(f"{k}={s.get(k)}" for k in self.RENDER_KEYS))

    def _set_fabric(self, on):
        settings = carb.settings.get_settings()
        if on:
            try:
                import omni.kit.app

                mgr = omni.kit.app.get_app().get_extension_manager()
                mgr.set_extension_enabled_immediate("omni.physx.fabric", True)
                if not mgr.is_extension_enabled("omni.physx.fabric"):
                    raise RuntimeError("omni.physx.fabric not enabled")
                settings.set("/physics/updateToUsd", False)
                settings.set("/physics/updateVelocitiesToUsd", False)
                self._log("PhysX -> Fabric on (USD write-back off)")
            except Exception as e:
                self._log(f"Fabric unavailable, keeping USD write-back: {e}")
        else:
            settings.set("/physics/updateToUsd", True)
            settings.set("/physics/updateVelocitiesToUsd", True)

    def _capture(self):
        from PIL import Image, ImageDraw

        idx = self._n_cap
        colors = {"car": (255, 60, 60), "person": (60, 200, 255)}
        for ci, (cam, _, annots) in enumerate(self._rps):
            rgb = annots["rgb"].get_data()
            if rgb is None or getattr(rgb, "size", 0) == 0:
                self._not_ready = getattr(self, "_not_ready", 0) + 1
                if self._not_ready in (1, 30, 300):
                    self._log(f"capture {idx}: camera {ci} not ready (x{self._not_ready})")
                return False  # try again next update
            stem = f"cam{ci}_{idx:04d}"
            img = Image.fromarray(np.asarray(rgb)[:, :, :3])
            img.save(os.path.join(self.out_dir, f"rgb_{stem}.png"))
            seg = annots["seg"].get_data()
            Image.fromarray(np.asarray(seg["data"])).save(os.path.join(self.out_dir, f"semantic_{stem}.png"))
            with open(os.path.join(self.out_dir, f"semantic_labels_{stem}.json"), "w", encoding="utf-8") as fh:
                json.dump(seg["info"].get("idToLabels", {}), fh, ensure_ascii=False, default=str)
            bb = annots["bbox"].get_data()
            boxes = bb["data"]
            id2label = {int(k): v.get("class", str(v)) for k, v in bb["info"]["idToLabels"].items()}
            np.save(os.path.join(self.out_dir, f"bbox_{stem}.npy"), boxes)
            rows = []
            draw_img = img.copy()
            d = ImageDraw.Draw(draw_img)
            for b in boxes:
                name = id2label.get(int(b["semanticId"]), "?")
                rows.append({"class": name, "x_min": int(b["x_min"]), "y_min": int(b["y_min"]),
                             "x_max": int(b["x_max"]), "y_max": int(b["y_max"]),
                             "occlusion": float(b["occlusionRatio"])})
                if name in colors:
                    self._cap_counts[name] += 1
                    box = (int(b["x_min"]), int(b["y_min"]), int(b["x_max"]), int(b["y_max"]))
                    d.rectangle(box, outline=colors[name], width=2)
                    d.text((box[0] + 2, max(0, box[1] - 12)), name, fill=colors[name])
            with open(os.path.join(self.out_dir, f"bbox_{stem}.json"), "w", encoding="utf-8") as fh:
                json.dump({"sim_time": round(self._t, 3), "camera": cam, "boxes": rows}, fh, ensure_ascii=False)
            d.text((8, 8), f"{cam}  t={self._t:6.1f}s", fill=(255, 255, 255))
            draw_img.save(os.path.join(self.out_dir, f"annotated_{stem}.png"))
        self._n_cap += 1
        self._write_stats()
        return True

    # ------------------------------------------------------------ logging
    def _write_stats(self, final=False):
        if not hasattr(self, "out_dir"):
            return
        wall = time.perf_counter() - self._wall0
        stats = {
            "sim_time_s": round(self._t, 2),
            "wall_time_s": round(wall, 2),
            "real_time_factor": round(self._t / wall, 3) if wall > 0 else None,
            "physics_steps": self._steps,
            "logic_ms_per_step": round(self._logic_ms / max(1, self._steps), 3),
            "cars": self._n_active(),
            "pedestrians": len(self._peds),
            "junctions": len(self._nodes),
            "mean_car_speed_mps": round(getattr(self, "_last_speed", 0.0), 2),
            "captures_per_camera": self._n_cap,
            "cameras": len(self.cams),
            "images": self._n_cap * len(self.cams),
            "boxes_drawn": self._cap_counts,
            "contact_events": self._contact_events,
            "cars_standing_over_60s": [list(c["xy"]) + [round(c["still"])] for c in self._cars
                                       if not c.get("parked") and c.get("still", 0.0) > 60.0][:20],
            "logic_steps_during_capture": getattr(self, "_steps_during_capture", 0),
            "physics_steps_held_for_capture": getattr(self, "_held_total", 0),
            "capture_wall_s": round(getattr(self, "_cap_wall", 0.0), 2),
            "freeze_for_capture": self.k_freeze,
            "rt_subframes": self.k_subframes,
            "preroll_frames": self.k_preroll,
            "render_overrides": RENDER_OVERRIDES,
            "traffic_data": self._data_stats(),
            "final": final,
        }
        with open(os.path.join(self.out_dir, "stats.json"), "w", encoding="utf-8") as fh:
            json.dump(stats, fh, indent=2)

    def _log(self, msg):
        carb.log_warn(f"[traffic] {msg}")
        try:
            out = getattr(self, "out_dir", None) or os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "city")
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "behavior_log.txt"), "a", encoding="utf-8") as fh:
                fh.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
        except Exception:
            pass
