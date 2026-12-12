"""Real traffic data for the city simulation: fetch, clean, map onto the street grid, replay.

Standard library only, so the same code runs inside Isaac Sim (Behavior Script), in the
recorder and in the offline tests.

Data source: Taoyuan City vehicle-detector (VD) open data in Taiwan's real-time traffic data
standard V2.0 (Open Government Data License, version 1.0).
  live feed:   one row per detector x link x lane x vehicle type: Volume (vehicles in the last
               collection interval), LaneSpeed (km/h), Occupancy (%), Status (0 = normal)
  static feed: detector position (WGS84) and road name
The catalogue lists the live feed as updated every minute; in the recording of 2026-12-12 its
DataCollectTime advanced every two minutes. The feed has no interval field, so this code treats
Volume as vehicles per minute. If the interval is two minutes, real flows are half the values
shown here, and the same simulated traffic needs twice the flowScale.

Pipeline:
  parse_vd_live()   raw XML -> one cleaned reading per detector link (direction of travel)
  build_mapping()   detectors of the densest area -> directed street segments of the grid
  edge_readings()   one frame of readings -> flow and speed for every directed segment,
                    with a fallback chain where a segment has no working detector
  ReplaySource / LiveSource   where frames come from
"""

import gzip
import json
import math
import re
import threading
import time
import urllib.request
import xml.etree.ElementTree as ET

LIVE_URL = ("https://opendata.tycg.gov.tw/api/dataset/6449c1a9-f99b-4c66-8498-062e159641d6"
            "/resource/c7ea1c3a-05ab-4ddd-b601-07d74f10f5b7/download")
STATIC_URL = ("https://opendata.tycg.gov.tw/api/dataset/eee1cc30-aa46-4420-b099-5cd51fc0f1a4"
              "/resource/4cdc358d-dd7b-4087-83c5-46e4f3323036/download")

# Passenger-car units per vehicle type (M motorcycle, S car, L bus/truck, T trailer).
# The simulation has cars only, so mixed traffic is converted to car equivalents. These
# weights are an assumption of this demo, not a calibrated value.
PCU = {"M": 0.3, "S": 1.0, "L": 2.0, "T": 3.0}
MAX_SPEED_KMH = 150.0   # the feed uses -99 and 255 as "no data"
MAX_VOLUME = 200.0      # per lane and vehicle type; 255 appears as "no data" here too
DEFAULT_SPEED_KMH = 40.0

# Romanised names of the roads used by the shipped mapping (the Kit UI font has no CJK glyphs).
ROAD_EN = {"復興路": "Fuxing Rd", "中山東路": "Zhongshan E Rd", "中山路": "Zhongshan Rd", "三民路": "Sanmin Rd",
           "大興西路": "Daxing W Rd", "國際路": "Guoji Rd", "永安路": "Yong'an Rd", "中正路": "Zhongzheng Rd",
           "經國路": "Jingguo Rd", "春日路": "Chunri Rd"}

# reading = [vehicles/min, pcu/min, speed km/h or None, occupancy % or None, ok]
VEH, PCU_MIN, SPEED, OCC, OK = range(5)


# ---------------------------------------------------------------- fetch and parse
def fetch(url, timeout=30.0):
    req = urllib.request.Request(url, headers={"User-Agent": "city-traffic-sdg demo", "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
        if r.headers.get("Content-Encoding") == "gzip":
            data = gzip.decompress(data)
    return data


def _root(xml_bytes):
    head = xml_bytes[:4096]
    if b"<!DOCTYPE" in head or b"<!ENTITY" in head:
        raise ValueError("unexpected DTD in VD feed")  # the feed has none; refuse entity tricks
    return ET.fromstring(xml_bytes)


def _num(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def parse_vd_live(xml_bytes):
    """Raw live XML -> (collect_time, {"VDID|LinkID": reading}).

    Cleaning rules: rows with Status != 0 or a Volume outside [0, 200] are dropped; lane speeds outside
    (0, 150] km/h and occupancies outside [0, 100] % are treated as missing. A reading is ok
    when at least one valid row remains. Speed is the volume-weighted mean over lanes (plain
    mean when no vehicle passed).
    """
    lanes = {}   # key -> lane id -> [veh, pcu, speed, occ]
    seen = set()
    when = None
    for row in _root(xml_bytes):
        d = {c.tag: c.text for c in row}
        key = f"{d.get('VDID')}|{d.get('LinkID')}"
        seen.add(key)
        when = d.get("DataCollectTime") or when
        vol = _num(d.get("Volume"))
        if d.get("Status") != "0" or vol is None or vol < 0 or vol > MAX_VOLUME:
            continue
        lane = lanes.setdefault(key, {}).setdefault(d.get("LaneID"), [0.0, 0.0, None, None])
        lane[0] += vol
        lane[1] += vol * PCU.get(d.get("VehicleType"), 1.0)
        spd, occ = _num(d.get("LaneSpeed")), _num(d.get("Occupancy"))
        if spd is not None and 0.0 < spd <= MAX_SPEED_KMH:
            lane[2] = spd
        if occ is not None and 0.0 <= occ <= 100.0:
            lane[3] = occ
    out = {}
    for key in seen:
        ls = list(lanes.get(key, {}).values())
        if not ls:
            out[key] = [0.0, 0.0, None, None, False]
            continue
        veh = sum(l[0] for l in ls)
        pcu = sum(l[1] for l in ls)
        with_speed = [l for l in ls if l[2] is not None]
        moving = [l for l in with_speed if l[0] > 0]
        if moving:
            speed = sum(l[2] * l[0] for l in moving) / sum(l[0] for l in moving)
        elif with_speed:
            speed = sum(l[2] for l in with_speed) / len(with_speed)
        else:
            speed = None
        occs = [l[3] for l in ls if l[3] is not None]
        occ = sum(occs) / len(occs) if occs else None
        out[key] = [round(veh, 1), round(pcu, 1), None if speed is None else round(speed, 1),
                    None if occ is None else round(occ, 1), True]
    return when, out


def parse_vd_static(xml_bytes):
    """Raw static XML -> {VDID: {"lon", "lat", "road", "road_id", "bidirectional"}}."""
    out = {}
    for vd in _root(xml_bytes):
        d = {c.tag: c.text for c in vd}
        lon, lat = _num(d.get("PositionLon")), _num(d.get("PositionLat"))
        if d.get("VDID") and lon is not None and lat is not None:
            out[d["VDID"]] = {"lon": lon, "lat": lat, "road": d.get("RoadName") or "",
                              "road_id": d.get("RoadID") or "", "bidirectional": d.get("BiDirectional") == "1"}
    return out


# ---------------------------------------------------------------- geometry helpers
def local_xy(lon, lat, lon0, lat0):
    """WGS84 -> metres east/north of (lon0, lat0). Equirectangular; error is centimetres over a few km."""
    return ((lon - lon0) * 111320.0 * math.cos(math.radians(lat0)), (lat - lat0) * 110540.0)


def link_bearing(link_id):
    """Compass bearing (degrees clockwise from north) of a link's direction of travel, or None.

    Inferred from the feed, not from a published spec: characters 7-8 of the 14-character
    LinkID take the values 00..07, and the two links of a bidirectional detector differ by 4
    (121 of 136 such detectors in the 2026-12-12 sample), which fits an 8-point compass
    code (0 N, 1 NE, 2 E, ... 7 NW).
    """
    try:
        code = int(link_id[6:8])
    except (TypeError, ValueError):
        return None
    return code * 45.0 if 0 <= code <= 7 and len(link_id) == 14 else None


def base_road(name):
    """'三民路三段' -> '三民路': sections of one road belong to one corridor."""
    return re.sub(r"[一二三四五六七八九十]+段$", "", name or "")


def _axis_angle(points):
    """Principal axis of a point set, degrees counter-clockwise from east, in (-90, 90]."""
    n = len(points)
    mx, my = sum(p[0] for p in points) / n, sum(p[1] for p in points) / n
    sxx = sum((p[0] - mx) ** 2 for p in points)
    syy = sum((p[1] - my) ** 2 for p in points)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in points)
    a = 0.5 * math.degrees(math.atan2(2 * sxy, sxx - syy))
    return a if a > -90 else a + 180


def _wrap90(a):
    """Fold an axis angle into (-90, 90]."""
    a = (a + 90.0) % 180.0 - 90.0
    return 90.0 if a == -90.0 else a


def prim_name(key):
    """USD prim name for a detector link key ('VDID|LinkID') or a segment key ('i,j>k,l')."""
    if ">" in key:
        return "e_" + key.replace(">", "_").replace(",", "_")
    return "vd_" + re.sub(r"[^A-Za-z0-9]", "_", key)


def edge_key(a, b):
    return f"{a[0]},{a[1]}>{b[0]},{b[1]}"


def parse_edge(key):
    a, b = key.split(">")
    return tuple(int(v) for v in a.split(",")), tuple(int(v) for v in b.split(","))


# ---------------------------------------------------------------- mapping detectors -> grid
def build_mapping(static, live_keys, grid=5, radius_m=2500.0, centre=None):
    """Map real detectors onto the directed street segments of a grid x grid street network.

    The simulated city is a schematic of the real area (like a metro map), not a survey of it:
      1. take the detectors within radius_m of the densest spot of the network
      2. group them by road name; the principal axis of each road's detectors gives its bearing
      3. the dominant street-grid angle splits the roads into two families; the `grid` roads
         with the most detector links in each family become the rows and the columns, kept in
         their real geographic order
      4. along each road, detectors are placed on the grid-1 segments by their position
      5. each detector link is assigned a travel direction from its LinkID bearing
    Returns a JSON-serialisable dict; see edge_readings() for how it is used.
    """
    pts = {k: v for k, v in static.items()}
    if centre is None:  # densest spot: the detector with the most neighbours inside the radius
        best = None
        for k, v in pts.items():
            n = sum(1 for w in pts.values() if math.hypot(*local_xy(w["lon"], w["lat"], v["lon"], v["lat"])) < radius_m)
            if best is None or n > best[0] or (n == best[0] and k < best[1]):
                best = (n, k)
        centre = best[1]
    lon0, lat0 = pts[centre]["lon"], pts[centre]["lat"]
    links = {}
    for key in sorted(live_keys):
        vdid, link = key.split("|")
        links.setdefault(vdid, []).append(link)
    sel = {}
    for k, v in pts.items():
        x, y = local_xy(v["lon"], v["lat"], lon0, lat0)
        if math.hypot(x, y) < radius_m and k in links:
            sel[k] = (x, y)

    roads = {}
    for k, p in sel.items():
        roads.setdefault(base_road(pts[k]["road"]), []).append(k)
    roads = {name: ks for name, ks in roads.items() if name and len(ks) >= 2}
    axis = {name: _axis_angle([sel[k] for k in ks]) for name, ks in roads.items()}
    # dominant grid angle: circular mean with 4-fold symmetry (a street grid repeats every 90 degrees)
    sx = sum(len(ks) * math.sin(math.radians(4 * axis[n])) for n, ks in roads.items())
    cx = sum(len(ks) * math.cos(math.radians(4 * axis[n])) for n, ks in roads.items())
    theta = math.degrees(math.atan2(sx, cx)) / 4.0
    ct, st = math.cos(math.radians(theta)), math.sin(math.radians(theta))
    uv = {k: (ct * x + st * y, -st * x + ct * y) for k, (x, y) in sel.items()}  # rotated frame

    fam = {"x": [], "y": []}
    for name in roads:
        fam["x" if abs(_wrap90(axis[name] - theta)) <= 45.0 else "y"].append(name)
    nlinks = lambda name: sum(len(links[k]) for k in roads[name])
    corridors, stations, segments = [], {}, {}
    mismatch = 0
    for f in ("x", "y"):
        chosen = sorted(fam[f], key=lambda n: (-nlinks(n), -len(roads[n]), n))[:grid]
        across = 1 if f == "x" else 0   # rows ordered south -> north, columns west -> east
        along = 0 if f == "x" else 1
        chosen.sort(key=lambda n: sum(uv[k][across] for k in roads[n]) / len(roads[n]))
        for idx, name in enumerate(chosen):
            ks = sorted(roads[name], key=lambda k: uv[k][along])
            lo, hi = uv[ks[0]][along], uv[ks[-1]][along]
            corridors.append({"axis": f, "index": idx, "road": name, "road_en": ROAD_EN.get(name, ""),
                              "detectors": len(ks), "links": nlinks(name),
                              "bearing_deg": round(axis[name], 1), "length_m": round(hi - lo)})
            for k in ks:
                t = (uv[k][along] - lo) / (hi - lo) if hi > lo else 0.5
                seg = min(grid - 2, int(t * (grid - 1)))
                frac = min(0.9, max(0.1, t * (grid - 1) - seg))   # position within the segment, + direction
                for link in links[k]:
                    bearing = link_bearing(link)
                    signs = (1, -1)
                    if bearing is not None:
                        e, n = math.sin(math.radians(bearing)), math.cos(math.radians(bearing))
                        dot = (e * ct + n * st) if f == "x" else (-e * st + n * ct)
                        signs = (1,) if dot >= 0 else (-1,)
                        mismatch += abs(dot) < 0.38   # bearing more than ~68 degrees off the corridor
                    key = f"{k}|{link}"
                    edges = []
                    for sgn in signs:
                        a = (seg, idx) if f == "x" else (idx, seg)
                        b = (seg + 1, idx) if f == "x" else (idx, seg + 1)
                        ek = edge_key(a, b) if sgn > 0 else edge_key(b, a)
                        edges.append(ek)
                        s = segments.setdefault(ek, {"road": name, "direct": []})
                        s["direct"].append(key)
                    stations[key] = {"vdid": k, "link": link, "road": pts[k]["road"], "road_en": ROAD_EN.get(name, ""),
                                     "lon": pts[k]["lon"],
                                     "lat": pts[k]["lat"], "x": round(sel[k][0], 1), "y": round(sel[k][1], 1),
                                     "bearing": bearing, "edges": edges, "frac": round(frac, 2)}
    # fallback lists for every directed segment of the grid
    road_of = {(c["axis"], c["index"]): c["road"] for c in corridors}
    for f in ("x", "y"):
        for idx in range(grid):
            for sgn in (1, -1):
                keys = []
                for seg in range(grid - 1):
                    a = (seg, idx) if f == "x" else (idx, seg)
                    b = (seg + 1, idx) if f == "x" else (idx, seg + 1)
                    keys.append(edge_key(a, b) if sgn > 0 else edge_key(b, a))
                same = sorted({k for ek in keys for k in segments.get(ek, {}).get("direct", [])})
                for ek in keys:
                    s = segments.setdefault(ek, {"road": road_of.get((f, idx), ""), "direct": []})
                    s["corridor"] = same
        for idx in range(grid):   # the opposite direction of the same road
            for seg in range(grid - 1):
                a = (seg, idx) if f == "x" else (idx, seg)
                b = (seg + 1, idx) if f == "x" else (idx, seg + 1)
                fw, bw = segments[edge_key(a, b)], segments[edge_key(b, a)]
                fw["opposite"], bw["opposite"] = bw["corridor"], fw["corridor"]
    return {
        "format": "vd-mapping-1",
        "source": {"live": LIVE_URL, "static": STATIC_URL, "license": "Open Government Data License, version 1.0",
                   "provider": "Taoyuan City Government, Department of Transportation"},
        "grid": grid, "radius_m": radius_m, "grid_angle_deg": round(theta, 1),
        "centre": {"detector": centre, "lon": lon0, "lat": lat0, "road": pts[centre]["road"]},
        "detectors_in_radius": len(sel), "bearing_mismatches": int(mismatch),
        "corridors": corridors, "stations": stations, "segments": segments,
    }


def edge_readings(frame, mapping, default_speed=DEFAULT_SPEED_KMH):
    """One frame of readings -> {edge key: {"pcu", "speed", "q"}} for every directed segment.

    q is the data quality of the segment in this frame:
      0 measured by a working detector on this segment
      1 mean of the working detectors on the same road, same direction
      2 mean of the working detectors on the same road, opposite direction
      3 network median (no working detector on the road)
    Flow and speed fall back independently; q reports the worse of the two.
    """
    def pick(keys, col):
        vals = [frame[k][col] for k in keys if k in frame and frame[k][OK] and frame[k][col] is not None]
        return sum(vals) / len(vals) if vals else None

    ok = [r for k, r in frame.items() if r[OK] and k in mapping["stations"]]
    flows = sorted(r[PCU_MIN] for r in ok)
    speeds = sorted(r[SPEED] for r in ok if r[SPEED] is not None)
    net = {PCU_MIN: flows[len(flows) // 2] if flows else 0.0, SPEED: speeds[len(speeds) // 2] if speeds else default_speed}
    out = {}
    for ek, seg in mapping["segments"].items():
        vals, q = {}, 0
        for col in (PCU_MIN, SPEED):
            for level, keys in enumerate((seg["direct"], seg.get("corridor", []), seg.get("opposite", []))):
                v = pick(keys, col)
                if v is not None:
                    break
            else:
                v, level = net[col], 3
            vals[col] = v
            q = max(q, level)
        out[ek] = {"pcu": round(vals[PCU_MIN], 2), "speed": round(vals[SPEED], 1), "q": q}
    return out


# ---------------------------------------------------------------- frame sources
def load_replay(path):
    """JSON-lines replay file -> (header, [(time string, readings)])."""
    header, frames = {}, []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            if "r" in d:
                frames.append((d["t"], d["r"]))
            else:
                header = d
    return header, frames


class ReplaySource:
    """Recorded frames, indexed by simulation time, so a run is reproducible.

    frame_seconds: how long one recorded minute is shown (60 = real time).
    """

    def __init__(self, path, frame_seconds=60.0, loop=True):
        self.path = path
        self.header, self.frames = load_replay(path)
        if not self.frames:
            raise ValueError(f"no frames in {path}")
        self.frame_seconds, self.loop, self.name = float(frame_seconds), loop, "replay"

    def frame_at(self, sim_t):
        i = int(sim_t // self.frame_seconds)
        i = i % len(self.frames) if self.loop else min(i, len(self.frames) - 1)
        return i, self.frames[i][0], self.frames[i][1]

    def start(self):
        pass

    def stop(self):
        pass


class LiveSource:
    """Polls the live feed in a background thread; frame_at() returns the newest frame."""

    def __init__(self, url=LIVE_URL, period=60.0, timeout=20.0):
        self.url, self.period, self.timeout, self.name = url, period, timeout, "live"
        self._lock = threading.Lock()
        self._latest = None    # (sequence number, time string, readings)
        self._stop = threading.Event()
        self._thread = None
        self.errors, self.last_error = 0, None

    def _run(self):
        seq = 0
        while not self._stop.is_set():
            try:
                when, readings = parse_vd_live(fetch(self.url, self.timeout))
                with self._lock:
                    if self._latest is None or self._latest[1] != when:
                        seq += 1
                        self._latest = (seq, when, readings)
            except Exception as e:   # keep the last good frame; the caller sees errors/last_error
                self.errors, self.last_error = self.errors + 1, repr(e)
            self._stop.wait(self.period)

    def start(self):
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="vd-live", daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread = None

    def frame_at(self, sim_t):
        with self._lock:
            return self._latest   # None until the first fetch succeeds
