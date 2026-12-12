"""Record the live VD feed: every new frame, cleaned, is appended to a JSON-lines file.

    python city/tools/record_vd.py --hours 2

Any Python 3 works (standard library only). Output: <repo>/output/vd_record/vd_<start>.jsonl
plus the detector positions (vd_static.xml). Use make_replay.py to cut replay files from it.
"""
import argparse
import json
import os
import sys
import time

CITY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CITY)
import traffic_data as td  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--poll", type=float, default=60.0, help="seconds between polls (a new frame appears every two minutes)")
    args = ap.parse_args()
    out_dir = os.path.join(os.path.dirname(CITY), "output", "vd_record")
    os.makedirs(out_dir, exist_ok=True)
    try:
        with open(os.path.join(out_dir, "vd_static.xml"), "wb") as fh:
            fh.write(td.fetch(td.STATIC_URL))
    except Exception as e:
        print("static feed failed:", repr(e))
    path = os.path.join(out_dir, time.strftime("vd_%Y%m%d_%H%M.jsonl"))
    end = time.time() + args.hours * 3600
    last, n, errors = None, 0, 0
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"format": "vd-replay-1", "source": td.LIVE_URL, "pcu": td.PCU,
                             "reading": ["veh_per_min", "pcu_per_min", "speed_kmh", "occupancy_pct", "ok"]}) + "\n")
        while time.time() < end:
            try:
                when, readings = td.parse_vd_live(td.fetch(td.LIVE_URL))
                if when != last:
                    last, n = when, n + 1
                    fh.write(json.dumps({"t": when, "r": readings}, separators=(",", ":")) + "\n")
                    fh.flush()
                    ok = sum(1 for r in readings.values() if r[td.OK])
                    print(f"{time.strftime('%H:%M:%S')} frame {n}: {when}  {ok}/{len(readings)} links ok", flush=True)
            except Exception as e:
                errors += 1
                print(f"{time.strftime('%H:%M:%S')} fetch failed ({errors}): {e!r}", flush=True)
            time.sleep(args.poll)
    print(f"done: {n} frames, {errors} errors -> {path}")


if __name__ == "__main__":
    main()
