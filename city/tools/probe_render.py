"""Dump the RTX render settings relevant to temporal ghosting (AA mode, DLSS, denoisers) to JSON."""
import json

import carb
import carb.settings
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(globals().get("__file__", "")))))
if not os.path.exists(os.path.join(REPO, "city", "traffic_behavior.py")):
    raise RuntimeError("Run with: import runpy; runpy.run_path(r'<repo>\\city\\tools\\<this file>')")
OUT = os.path.join(REPO, "output", "probe_render.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

s = carb.settings.get_settings()


def walk(path, d, out):
    if isinstance(d, dict):
        for k, v in d.items():
            walk(f"{path}/{k}", v, out)
    else:
        out[path] = d


flat = {}
for root in ("/rtx", "/rtx-transient", "/app/useFabricSceneDelegate", "/physics/updateToUsd"):
    v = s.get_settings_dictionary(root) if root in ("/rtx", "/rtx-transient") else s.get(root)
    if hasattr(v, "get_dict"):
        walk(root, v.get_dict(), flat)
    else:
        flat[root] = v
keys = ("aa", "dlss", "motion", "denois", "taa", "accum", "rendermode", "reconstruction", "fabric", "updateToUsd", "nrd", "history")
picked = {k: v for k, v in flat.items() if any(w in k.lower() for w in keys) and not isinstance(v, (list, tuple)) or k.endswith("rendermode")}
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump({"n_total": len(flat), "picked": picked}, fh, indent=1, default=str)
print("probe written", len(flat), len(picked))

