"""Offline test of the traffic logic in traffic_behavior.py, no Isaac Sim needed.

Stubs out omni/pxr, spawns the same cars and pedestrians as build_city.py and integrates
them kinematically at the same fixed 1/60 s step.

    python offline_traffic_test.py                      closed network, 80 cars, 240 s
    python offline_traffic_test.py --data data/replay_taoyuan_20261212_afternoon.jsonl
                                                        data-driven demand from a replay file

Checks that traffic keeps flowing, cars stay on the roads and do not overlap; in data mode
also how many cars enter and leave and how the simulated flow per street segment compares
with the measured flow (GEH).
"""
import argparse
import contextlib
import importlib.util
import json
import math
import os
import random
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def stub(name, **kw):
    m = types.ModuleType(name)
    m.__dict__.update(kw)
    sys.modules[name] = m
    return m


class _Script:
    def __init__(self, *a):
        self.on_init()


class _Gf:
    class Vec3f:
        def __init__(self, *a):
            pass


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


stub("carb", log_warn=lambda *a: None, settings=types.SimpleNamespace(
    get_settings=lambda: types.SimpleNamespace(get=lambda k: None)))
stub("omni").physx = stub("omni.physx")
stub("omni.behavior")
stub("omni.behavior.scripting")
stub("omni.behavior.scripting.core", BehaviorScript=_Script)
stub("pxr", Gf=_Gf, Sdf=types.SimpleNamespace(ChangeBlock=contextlib.nullcontext), Vt=types.SimpleNamespace(Vec3fArray=lambda x: x))
tb = load("tb", "traffic_behavior.py")

ap = argparse.ArgumentParser()
ap.add_argument("--data", help="replay file (JSON lines); switches on data-driven demand")
ap.add_argument("--mapping", default=os.path.join(HERE, "data", "mapping_taoyuan.json"))
ap.add_argument("--scale", type=float, default=0.12, help="flowScale: simulated cars per measured pcu (as in build_city.py)")
ap.add_argument("--frame-seconds", type=float, default=20.0, help="simulated seconds per recorded frame (as in build_city.py)")
ap.add_argument("--seconds", type=float, default=240.0)
ap.add_argument("--spare", type=int, default=80, help="spare cars in the depot (data mode)")
ap.add_argument("--seed", type=int, default=7, help="seed of the traffic logic (routes, signal offsets, arrivals); the layout stays")
ap.add_argument("--json", help="write the data-mode summary to this file")
args = ap.parse_args()

# --- the same spawn as build_city.py
G, S, RW, LO, SW = 5, 55.0, 8.0, 1.9, 3.0
N_CARS, N_PEDS = 80, 120
rng = random.Random(7)
O = -(G - 1) * S / 2
nxy = lambda i, j: (O + i * S, O + j * S)
lanes = [(i, j, i + di, j + dj) for i in range(G) for j in range(G)
         for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)) if 0 <= i + di < G and 0 <= j + dj < G]
rng.shuffle(lanes)
b = tb.TrafficBehavior()
b.G, b.S, b.RW, b.LO, b.SW = G, S, RW, LO, SW
b.C, b.O = RW / 2 + SW / 2, O
b.rng = random.Random(args.seed)
b._nodes = [(i, j) for i in range(G) for j in range(G)]
b._offset = {n: b.rng.uniform(0, tb.CYCLE) for n in b._nodes}
b._t, b._steps, b._lamps, b._lamp_state = 0.0, 0, {}, {}
b._contacts, b._contact_events = set(), {"car_car": 0, "car_person": 0}
if args.data:
    td = load("td", "traffic_data.py")
    with open(args.mapping, encoding="utf-8") as fh:
        mapping = json.load(fh)
    source = td.ReplaySource(args.data, args.frame_seconds)
    b._setup_data(td, mapping, source, "replay", args.scale)
    b._data_tick(0.0)

cars, P, Y = [], [], []
for k in range(N_CARS):
    ai, aj, bi, bj = lanes[k % len(lanes)]
    ax, ay = nxy(ai, aj)
    bx, by = nxy(bi, bj)
    dx, dy = (bx - ax) / S, (by - ay) / S
    along = 8.0 + rng.uniform(0.1, 0.9) * (S - 20.0)
    P.append([ax + dx * along + dy * LO, ay + dy * along - dx * LO])
    Y.append(math.atan2(dy, dx))
    c = {"path": f"c{k}", "edge": ((ai, aj), (bi, bj)), "wps": [], "v": 0.0, "stuck": 0.0, "ghost": 0.0}
    c["edge0"] = c["edge"]
    b._extend_route(c)
    b._extend_route(c)
    cars.append(c)
n_spare = args.spare if args.data else 0
for k in range(n_spare):
    cars.append({"path": f"s{k}", "edge": ((0, 0), (1, 0)), "wps": [], "v": 0.0, "stuck": 0.0, "ghost": 0.0,
                 "parked": True, "depot": (0.0, 0.0, -30.0)})
    P.append([0.0, 0.0])
    Y.append(0.0)
b._cars = cars
peds, Q = [], []
C = b.C
seg = []
for i in range(G):
    for j in range(G):
        for sx in (-1, 1):
            for sy in (-1, 1):
                if sx == 1 and i + 1 < G:
                    seg.append(((i, j, 1, sy), (i + 1, j, -1, sy)))
                if sy == 1 and j + 1 < G:
                    seg.append(((i, j, sx, 1), (i, j + 1, sx, -1)))
for k in range(N_PEDS):
    c0, c1 = rng.choice(seg)
    if rng.random() < 0.5:
        c0, c1 = c1, c0
    p0 = np.array(nxy(c0[0], c0[1])) + np.array([c0[2] * C, c0[3] * C])
    p1 = np.array(nxy(c1[0], c1[1])) + np.array([c1[2] * C, c1[3] * C])
    t = rng.uniform(0.05, 0.95)
    Q.append(list(p0 + (p1 - p0) * t))
    peds.append({"path": f"p{k}", "prev": c0, "target": c1, "cross": None, "jit": b.rng.uniform(-0.6, 0.6), "v": b.rng.uniform(0.9, 1.6)})
b._peds = peds

# --- integrate
n = len(cars)
P, Y, Q = np.array(P), np.array(Y), np.array(Q)
V, VP = np.zeros((n, 6)), np.zeros((N_PEDS, 6))
dt, T = 1 / 60, args.seconds
dist_travel, minsep, active_log, speed_log = np.zeros(n), [], [], []
for step in range(int(T / dt)):
    b._t += dt
    b._steps += 1
    tf = np.zeros((n, 7))
    tf[:, :2], tf[:, 5], tf[:, 6] = P, np.sin(Y / 2), np.cos(Y / 2)
    ptf = np.zeros((N_PEDS, 7))
    ptf[:, :2], ptf[:, 6] = Q, 1
    if b._demand:
        b._demand_step(tf, V)
    nv = b._step_cars(tf, V, ptf, dt)
    npv = b._step_peds(ptf, VP)
    for k in b._tele:  # cars that entered or left this step
        P[k] = tf[k, :2]
        Y[k] = 2 * math.atan2(tf[k, 5], tf[k, 6])
    b._tele = []
    P += nv[:, :2] * dt
    Y += nv[:, 5] * dt
    dist_travel += np.hypot(nv[:, 0], nv[:, 1]) * dt
    Q += npv[:, :2] * dt
    V, VP = nv.astype(float), npv.astype(float)
    if b._data is not None and b._steps % 30 == 0:
        b._data_tick(30 * dt)
    if step % 60 == 0:
        on = np.array([not c.get("parked") for c in cars])
        active_log.append(int(on.sum()))
        speed_log.append(b._last_speed)
        if on.sum() > 1:
            A = P[on]
            d = np.hypot(*(A[:, None, :] - A[None, :, :]).transpose(2, 0, 1))
            np.fill_diagonal(d, 1e9)
            minsep.append(d.min())

on = np.array([not c.get("parked") for c in cars])


def offroad(p):
    gx, gy = (p[:, 0] - O) / S, (p[:, 1] - O) / S
    dxl = np.abs(p[:, 0] - (O + np.round(gx).clip(0, G - 1) * S))
    dyl = np.abs(p[:, 1] - (O + np.round(gy).clip(0, G - 1) * S))
    return np.minimum(dxl, dyl)


if not args.data:
    print("mean dist per car (m) in", int(T), "s:", dist_travel.mean().round(1), " min:", dist_travel.min().round(1), " max:", dist_travel.max().round(1))
    print("cars travelled < 50 m:", int((dist_travel < 50).sum()))
print("min car-car centre separation over time (m):", np.round(np.percentile(minsep, [0, 10, 50]), 2))
print("max car distance from nearest road centreline (m):", offroad(P[on]).max().round(2))
lim = -O + (tb.STUB_SPAWN + 5 if args.data else 10)
print("cars outside the road network:", int((np.abs(P[on]) > lim).any(1).sum()))
print("ped speed mean:", np.hypot(VP[:, 0], VP[:, 1]).mean().round(2), " peds waiting:", sum(1 for p in peds if p.get("waiting")))
print("ghosts used:", sum(1 for c in cars if c["ghost"] > 0))
print("contact events (approx. box overlap, new pairs):", b._contact_events)
if args.data:
    st = b._data_stats()
    g = st["geh"]
    a = np.array(active_log)
    half = a[len(a) // 2:]
    print(f"data: {os.path.basename(args.data)}  frames used: {st['frames_used']}  flowScale: {st['flow_scale']}  "
          f"measured: {st['measured_total_pcu_per_min']} pcu/min over 80 segments, mean speed {st['measured_mean_speed_kmh']} km/h")
    print(f"cars on the road: start {a[0]}, second half mean {half.mean():.0f} (min {half.min()}, max {half.max()}); "
          f"mean speed second half {np.mean(speed_log[len(speed_log) // 2:]):.2f} m/s")
    print(f"arrivals {st['arrivals']}, entered {st['entered']}, left {st['exited']}, unserved {st['unserved']} "
          f"({100.0 * st['unserved'] / max(1, st['arrivals']):.1f}% of arrivals)")
    print(f"GEH over {g['window_s']} s: all {g['segments']} segments {g['pct_under_5']}% under 5 "
          f"(median {g['median']}, r {g.get('r')}); {g['measured_segments']} with their own detector "
          f"{g['measured_pct_under_5']}% under 5 (median {g['measured_median']}, r {g.get('measured_r')})")
    print(f"vehicles counted {g['sim_veh']} vs expected {g['expected_veh']}  ratio {g['sim_veh'] / max(1e-9, g['expected_veh']):.2f}")
    for w in g["worst"]:
        print("  worst:", w)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"args": vars(args), "active_per_s": active_log, "stats": st}, fh, indent=1)
