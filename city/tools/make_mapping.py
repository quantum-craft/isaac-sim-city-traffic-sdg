"""Build city/data/mapping_taoyuan.json: which real detector feeds which street segment.

    python city/tools/make_mapping.py <vd_static.xml> <one live sample: .xml or a recorder .jsonl>
"""
import json
import os
import sys

CITY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CITY)
import traffic_data as td  # noqa: E402


def main():
    static = td.parse_vd_static(open(sys.argv[1], "rb").read())
    if sys.argv[2].endswith(".jsonl"):
        keys = set()
        for _, r in td.load_replay(sys.argv[2])[1]:
            keys |= set(r)
    else:
        keys = set(td.parse_vd_live(open(sys.argv[2], "rb").read())[1])
    m = td.build_mapping(static, keys)
    out = os.path.join(CITY, "data", "mapping_taoyuan.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(m, fh, ensure_ascii=False, indent=1)
    print("centre:", m["centre"], "grid angle:", m["grid_angle_deg"], "detectors in radius:", m["detectors_in_radius"])
    for c in m["corridors"]:
        print(f"  {c['axis']}{c['index']}  {c['road']}  detectors={c['detectors']} links={c['links']} bearing={c['bearing_deg']} length={c['length_m']} m")
    direct = sum(1 for s in m["segments"].values() if s["direct"])
    print(f"directed segments: {len(m['segments'])}, with their own detector: {direct}, links used: {len(m['stations'])}, "
          f"bearing mismatches: {m['bearing_mismatches']}")
    print("->", out)


if __name__ == "__main__":
    main()
