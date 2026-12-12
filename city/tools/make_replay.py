"""Cut a replay file for the simulation out of a recording made by record_vd.py.

    python city/tools/make_replay.py <recording.jsonl> <out.jsonl> [--start HH:MM] [--minutes N]

Keeps only the detector links that the mapping uses, so 30 minutes are about 100 kB.
Prints the total measured flow and mean speed per frame, to pick a busy or a quiet window.
"""
import argparse
import json
import os
import sys

CITY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CITY)
import traffic_data as td  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording")
    ap.add_argument("out")
    ap.add_argument("--mapping", default=os.path.join(CITY, "data", "mapping_taoyuan.json"))
    ap.add_argument("--start", help="first frame at or after this local time, HH:MM")
    ap.add_argument("--minutes", type=int, default=30)
    args = ap.parse_args()
    with open(args.mapping, encoding="utf-8") as fh:
        mapping = json.load(fh)
    keep = set(mapping["stations"])
    header, frames = td.load_replay(args.recording)
    if args.start:
        frames = [f for f in frames if f[0][11:16] >= args.start]
    frames = frames[:args.minutes]
    if not frames:
        sys.exit("no frames in that window")
    header = dict(header, links="only the detector links used by " + os.path.basename(args.mapping),
                  license=mapping["source"]["license"], provider=mapping["source"]["provider"])
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(header, ensure_ascii=False) + "\n")
        for when, readings in frames:
            sel = {k: v for k, v in readings.items() if k in keep}
            fh.write(json.dumps({"t": when, "r": sel}, separators=(",", ":")) + "\n")
            e = td.edge_readings(sel, mapping)
            ok = sum(1 for v in sel.values() if v[td.OK])
            print(f"{when[11:16]}  links ok {ok}/{len(sel)}  total {sum(v['pcu'] for v in e.values()):6.0f} pcu/min  "
                  f"mean speed {sum(v['speed'] for v in e.values()) / len(e):4.1f} km/h")
    print(f"{len(frames)} frames, {frames[0][0]} .. {frames[-1][0]} -> {args.out} ({os.path.getsize(args.out)} bytes)")


if __name__ == "__main__":
    main()
