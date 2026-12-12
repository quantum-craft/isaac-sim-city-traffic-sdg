"""Unit tests for traffic_data.py (standard library only):  python -m unittest city/test_traffic_data.py"""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import traffic_data as td  # noqa: E402


def row(vd, link, lane, typ, vol, speed, occ=10, status=0):
    return (f"<VDLive><VDID>{vd}</VDID><LinkID>{link}</LinkID><LaneID>{lane}</LaneID><LaneType>1</LaneType>"
            f"<LaneSpeed>{speed}</LaneSpeed><Occupancy>{occ}</Occupancy><VehicleType>{typ}</VehicleType>"
            f"<Volume>{vol}</Volume><VehicleSpeed>{speed}</VehicleSpeed><Status>{status}</Status>"
            f"<DataCollectTime>2026-12-12T15:00:00.000+08:00</DataCollectTime></VDLive>")


def live(*rows):
    return ("<VDLiveList>" + "".join(rows) + "</VDLiveList>").encode()


class ParseLive(unittest.TestCase):
    def test_sums_lanes_and_weights_vehicle_types(self):
        when, r = td.parse_vd_live(live(
            row("A", "L1", 0, "S", 4, 40), row("A", "L1", 0, "M", 10, 40), row("A", "L1", 0, "L", 1, 40),
            row("A", "L1", 1, "S", 6, 60)))
        self.assertEqual(when, "2026-12-12T15:00:00.000+08:00")
        veh, pcu, speed, occ, ok = r["A|L1"]
        self.assertEqual(veh, 21.0)                      # 4 + 10 + 1 + 6
        self.assertEqual(pcu, 15.0)                      # 4 + 10*0.3 + 1*2 + 6
        self.assertAlmostEqual(speed, (40 * 15 + 60 * 6) / 21, places=1)   # volume-weighted over lanes
        self.assertTrue(ok)

    def test_sentinels_and_bad_status_are_not_data(self):
        _, r = td.parse_vd_live(live(
            row("A", "L1", 0, "S", -99, -99), row("A", "L1", 1, "S", 255, 255),
            row("B", "L2", 0, "S", 5, 30, status=1),
            row("C", "L3", 0, "S", 5, 255), row("C", "L3", 1, "S", 0, 50)))
        self.assertFalse(r["A|L1"][td.OK])               # -99 and 255 volumes are dropped
        self.assertFalse(r["B|L2"][td.OK])               # Status 1: detector reports a fault
        self.assertTrue(r["C|L3"][td.OK])
        self.assertEqual(r["C|L3"][td.VEH], 5.0)
        self.assertEqual(r["C|L3"][td.SPEED], 50.0)      # the 255 km/h lane has no valid speed

    def test_refuses_a_dtd(self):
        with self.assertRaises(ValueError):
            td.parse_vd_live(b'<!DOCTYPE x [<!ENTITY a "b">]><VDLiveList/>')


class Geometry(unittest.TestCase):
    def test_link_bearing(self):
        self.assertEqual(td.link_bearing("3000100000176F"), 0.0)
        self.assertEqual(td.link_bearing("3000100400176F"), 180.0)
        self.assertIsNone(td.link_bearing("3000101100176F"))   # code 11 is not a compass point
        self.assertIsNone(td.link_bearing("short"))

    def test_base_road(self):
        self.assertEqual(td.base_road("三民路三段"), "三民路")
        self.assertEqual(td.base_road("中正路"), "中正路")

    def test_edge_key_round_trip(self):
        self.assertEqual(td.parse_edge(td.edge_key((0, 4), (1, 4))), ((0, 4), (1, 4)))


class Mapping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(HERE, "data", "mapping_taoyuan.json"), encoding="utf-8") as fh:
            cls.m = json.load(fh)

    def test_every_directed_segment_exists(self):
        g = self.m["grid"]
        self.assertEqual(len(self.m["segments"]), 2 * 2 * g * (g - 1))   # 80 for a 5 x 5 grid
        self.assertEqual(len(self.m["corridors"]), 2 * g)

    def test_station_edges_follow_the_link_bearing(self):
        # a link heading roughly east must sit on a segment whose i index increases, and so on
        import math
        th = math.radians(self.m["grid_angle_deg"])
        for st in self.m["stations"].values():
            if st["bearing"] is None:
                continue
            e, n = math.sin(math.radians(st["bearing"])), math.cos(math.radians(st["bearing"]))
            u, v = e * math.cos(th) + n * math.sin(th), -e * math.sin(th) + n * math.cos(th)
            (a, b), = [td.parse_edge(k) for k in st["edges"]]
            d = (b[0] - a[0], b[1] - a[1])
            self.assertGreaterEqual(d[0] * u + d[1] * v, 0.0)

    def test_fallback_chain(self):
        m = self.m
        ek, seg = next((k, s) for k, s in m["segments"].items() if s["direct"])
        key = seg["direct"][0]
        frame = {k: [0.0, 0.0, None, None, False] for k in m["stations"]}
        frame[key] = [10.0, 8.0, 33.0, 5.0, True]
        e = td.edge_readings(frame, m)
        self.assertEqual((e[ek]["pcu"], e[ek]["speed"], e[ek]["q"]), (8.0, 33.0, 0))
        other = next(k for k, s in m["segments"].items() if key in s.get("corridor", []) and key not in s["direct"])
        self.assertEqual((e[other]["pcu"], e[other]["q"]), (8.0, 1))       # same road, same direction
        nowhere = next(k for k, s in m["segments"].items()
                       if key not in s["direct"] + s.get("corridor", []) + s.get("opposite", []))
        self.assertEqual(e[nowhere]["q"], 3)                               # network median


class Replay(unittest.TestCase):
    def test_frames_follow_simulation_time_and_loop(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.jsonl")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"format": "vd-replay-1"}) + "\n")
                for i in range(3):
                    fh.write(json.dumps({"t": f"t{i}", "r": {"A|L": [i, i, 30, 1, True]}}) + "\n")
            src = td.ReplaySource(path, frame_seconds=20.0)
            self.assertEqual(src.frame_at(0.0)[:2], (0, "t0"))
            self.assertEqual(src.frame_at(39.9)[:2], (1, "t1"))
            self.assertEqual(src.frame_at(60.0)[:2], (0, "t0"))            # loops
            self.assertEqual(td.ReplaySource(path, 20.0, loop=False).frame_at(999.0)[:2], (2, "t2"))


if __name__ == "__main__":
    unittest.main()
