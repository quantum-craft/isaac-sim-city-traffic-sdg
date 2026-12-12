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
LAMP_COLORS = {"green": (0.1, 0.9, 0.2), "yellow": (0.95, 0.75, 0.05), "red": (0.9, 0.1, 0.1)}


def _signal(phase, axis):
    if axis == "x":
        return "green" if phase < 9 else "yellow" if phase < 11 else "red"
    return "green" if 14 <= phase < 23 else "yellow" if 23 <= phase < 25 else "red"


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _knob(name, default):
    """Tuning knobs can be overridden at runtime without editing this file, e.g.
    carb.settings.get_settings().set("/linker/traffic/freeze", False)."""
    v = carb.settings.get_settings().get(f"/linker/traffic/{name}")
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

    def on_play(self):
        if self._paused and self._sub is not None:
            # resume after a pause (ours for a capture, or the user's): keep all state
            self._paused = False
            return
        try:
            self._load_params()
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
            self._log(f"play: {len(self._cars)} cars, {len(self._peds)} peds, {len(self._nodes)} junctions, "
                      f"freeze={self.k_freeze} preroll={self.k_preroll} subframes={self.k_subframes}")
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
            if self._in_grid(c) and c != a:
                options.append(c)
        straight = (b[0] + int(d1[0]), b[1] + int(d1[1]))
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
                           "left": cross > 0.5, "d1": d1, "r1": r1})
        for t in (0.25, 0.5, 0.75):
            q = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * ctrl + t * t * p2
            car["wps"].append({"p": q, "kind": "curve"})
        car["wps"].append({"p": p2, "kind": "lane"})
        car["edge"] = (b, c)

    def _init_agents(self):
        stage = self.stage
        self._cars, self._peds = [], []
        car_root = stage.GetPrimAtPath("/World/Traffic/Cars")
        for p in sorted(car_root.GetChildren(), key=lambda q: q.GetName()):
            e = p.GetAttribute("traffic:edge").Get()
            car = {"path": str(p.GetPath()), "edge": ((e[0], e[1]), (e[2], e[3])), "wps": [], "v": 0.0,
                   "stuck": 0.0, "ghost": 0.0}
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
            new_car_vel = self._step_cars(car_tf, car_vel, ped_tf, dt)
            new_ped_vel = self._step_peds(ped_tf, ped_vel)
            if self._fallback:
                self._write_velocities(self._cars, new_car_vel)
                self._write_velocities(self._peds, new_ped_vel)
            else:
                self._cars_view.set_velocities(new_car_vel, np.arange(len(self._cars), dtype=np.int32))
                self._peds_view.set_velocities(new_ped_vel, np.arange(len(self._peds), dtype=np.int32))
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
            while len(car["wps"]) < 8:
                self._extend_route(car)
            wp = car["wps"][0]
            to = wp["p"] - pos[k]
            dist = float(np.hypot(*to))
            v_des = V_CAR
            held = False
            if wp["kind"] == "stop":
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
            # deadlock breaker: stopped for 12 s while not at a red light
            if car["v"] < 0.2 and not held and self._in_junction(pos[k]):
                car["stuck"] += dt
                if car["stuck"] > 15.0:
                    car["ghost"], car["stuck"] = 3.0, 0.0
            else:
                car["stuck"] = 0.0
            out[k, 0:2] = fwd[k] * car["v"]
            out[k, 5] = float(np.clip(2.5 * err, -1.2, 1.2)) * min(1.0, car["v"] / 2.0 + 0.2)
        self._last_speed = float(np.mean(np.maximum(speed, 0.0)))
        return out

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
            out[k, 0:2] = to / dist * ped["v"]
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
            "cars": len(self._cars),
            "pedestrians": len(self._peds),
            "junctions": len(self._nodes),
            "mean_car_speed_mps": round(getattr(self, "_last_speed", 0.0), 2),
            "captures_per_camera": self._n_cap,
            "cameras": len(self.cams),
            "images": self._n_cap * len(self.cams),
            "boxes_drawn": self._cap_counts,
            "contact_events": self._contact_events,
            "logic_steps_during_capture": getattr(self, "_steps_during_capture", 0),
            "physics_steps_held_for_capture": getattr(self, "_held_total", 0),
            "capture_wall_s": round(getattr(self, "_cap_wall", 0.0), 2),
            "freeze_for_capture": self.k_freeze,
            "rt_subframes": self.k_subframes,
            "preroll_frames": self.k_preroll,
            "render_overrides": RENDER_OVERRIDES,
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
