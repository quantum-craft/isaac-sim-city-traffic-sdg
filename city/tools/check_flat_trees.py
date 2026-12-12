"""Offline check of the flat tree instancers (plant_trees / _plant in build_city.py).

Three small fake library trees are written to a temporary folder: one with a PointInstancer and a trunk
that has its own transform, Z up; the same Y up; and one that is plain meshes only. They are planted
with _plant(), and every vertex the flat instancers draw is compared with the same trees placed the
plain way (tree transform x branch transform x mesh).

    pip install usd-core numpy
    python city/tools/check_flat_trees.py

_plant() is cut out of build_city.py as text, because that file imports Kit modules when it is loaded.
Expected: a difference of a few millimetres at most (instance orientations are half-precision
quaternions, in the library files and in the result).
"""
import math
import os
import random
import sys
import tempfile

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = open(os.path.join(os.path.dirname(HERE), "build_city.py"), encoding="utf-8").read()
START = SOURCE.index("def _plant(")
NAMES = ["/tree_z.usda", "/tree_y.usda", "/tree_plain.usda"]
SCOPE = {"Usd": Usd, "UsdGeom": UsdGeom, "UsdShade": UsdShade, "Sdf": Sdf, "Gf": Gf, "Vt": Vt, "math": math, "os": os,
         "TREES": NAMES, "set_label": lambda prim, label: None}
exec(SOURCE[START:SOURCE.index("\ndef ", START + 10)], SCOPE)


def make_tree(path, rng, y_up, instancer):
    st = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageMetersPerUnit(st, 0.01)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y if y_up else UsdGeom.Tokens.z)
    top = UsdGeom.Xform.Define(st, "/Root")
    st.SetDefaultPrim(top.GetPrim())
    bark = UsdShade.Material.Define(st, "/Root/Looks/bark")
    trunk = UsdGeom.Mesh.Define(st, "/Root/trunk")
    pts = [(-10, -10, 0), (10, -10, 0), (10, 10, 0), (-10, 10, 0), (0, 0, 600)]
    trunk.CreatePointsAttr([(x, z, -y) for x, y, z in pts] if y_up else pts)
    trunk.CreateFaceVertexCountsAttr([3, 3])
    trunk.CreateFaceVertexIndicesAttr([0, 1, 4, 2, 3, 4])
    trunk.CreateNormalsAttr([(0, 0, 1)] * 5)
    trunk.AddTransformOp().Set(Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0.3, 0.5, 0.8).GetNormalized(), 37.0))
                               * Gf.Matrix4d().SetTranslate(Gf.Vec3d(3, -2, 7)))
    UsdShade.MaterialBindingAPI.Apply(trunk.GetPrim()).Bind(bark)
    if not instancer:
        crown = UsdGeom.Mesh.Define(st, "/Root/crown")
        crown.CreatePointsAttr([(-150, 0, 300), (150, 0, 300), (0, 150, 550), (0, -150, 550)])
        crown.CreateFaceVertexCountsAttr([3, 3])
        crown.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 1, 3])
    else:
        pi = UsdGeom.PointInstancer.Define(st, "/Root/branches")
        leaf = UsdGeom.Mesh.Define(st, "/Root/branches/leaf")
        leaf.CreatePointsAttr([(0, 0, 0), (50, 0, 0), (0, 30, 80)])
        leaf.CreateFaceVertexCountsAttr([3])
        leaf.CreateFaceVertexIndicesAttr([0, 1, 2])
        n = 7
        pi.CreatePrototypesRel().SetTargets([leaf.GetPath()])
        pi.CreateProtoIndicesAttr([0] * n)
        pi.CreatePositionsAttr([Gf.Vec3f(rng.uniform(-200, 200), rng.uniform(-200, 200), rng.uniform(100, 600)) for _ in range(n)])
        turns = []
        for _ in range(n):
            q = Gf.Rotation(Gf.Vec3d(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)).GetNormalized(), rng.uniform(0, 360)).GetQuat()
            turns.append(Gf.Quath(q.GetReal(), *q.GetImaginary()))
        pi.CreateOrientationsAttr(turns)
        pi.CreateScalesAttr([Gf.Vec3f(*[rng.uniform(0.5, 1.5)] * 3) for _ in range(n)])
        pi.CreateExtentAttr([(-300, -300, 0), (300, 300, 700)])
        pi.CreateIdsAttr(list(range(n)))
    st.GetRootLayer().Save()


def drawn_points(stage):
    """World-space points of everything the instancers of a stage draw."""
    out = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.PointInstancer):
            pi = UsdGeom.PointInstancer(prim)
            targets = pi.GetPrototypesRel().GetTargets()
            xforms = pi.ComputeInstanceTransformsAtTime(Usd.TimeCode.Default(), Usd.TimeCode.Default())
            for m, k in zip(xforms, pi.GetProtoIndicesAttr().Get()):
                pts = np.array(UsdGeom.Mesh(stage.GetPrimAtPath(targets[k])).GetPointsAttr().Get(), dtype=float)
                m = np.array(m)
                out.append(pts @ m[:3, :3] + m[3, :3])
    return np.concatenate(out)


def main():
    rng = random.Random(3)
    root = tempfile.mkdtemp(prefix="flat_trees_")
    make_tree(root + NAMES[0], rng, y_up=False, instancer=True)
    make_tree(root + NAMES[1], rng, y_up=True, instancer=True)
    make_tree(root + NAMES[2], rng, y_up=False, instancer=False)
    spots = [(rng.uniform(-100, 100), rng.uniform(-100, 100)) for _ in range(12)]

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    layer = Sdf.Layer.CreateAnonymous(".usdc")
    stage.GetRootLayer().subLayerPaths.append(layer.identifier)
    with Usd.EditContext(stage, layer):
        n_instances = SCOPE["_plant"](stage, layer, root, spots, random.Random(11))
    flat = drawn_points(stage)

    # the same random draws, each tree placed by one transform over the whole file
    heights, y_ups = [], []
    for rel in NAMES:
        st = Usd.Stage.Open(root + rel)
        y_ups.append(UsdGeom.GetStageUpAxis(st) == UsdGeom.Tokens.y)
        box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(st.GetDefaultPrim()).ComputeAlignedRange()
        heights.append((box.GetMax()[1 if y_ups[-1] else 2] - box.GetMin()[1 if y_ups[-1] else 2]) * 0.01)
    plain, draws = [], random.Random(11)
    for x, y in spots:
        k = draws.randrange(len(NAMES))
        want = draws.uniform(5.5, 8.0)
        yaw = draws.uniform(0, 2 * math.pi)
        tree = Gf.Matrix4d().SetScale(0.01)
        if y_ups[k]:
            tree = tree * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 90.0))
        tree = np.array(tree * Gf.Matrix4d().SetScale(want / max(heights[k], 0.1))
                        * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(yaw)))
                        * Gf.Matrix4d().SetTranslate(Gf.Vec3d(x, y, 0.08)))
        st = Usd.Stage.Open(root + NAMES[k])
        for prim in st.Traverse():
            if prim.IsA(UsdGeom.PointInstancer):
                pi = UsdGeom.PointInstancer(prim)
                pts = np.array(UsdGeom.Mesh(st.GetPrimAtPath(pi.GetPrototypesRel().GetTargets()[0])).GetPointsAttr().Get(), dtype=float)
                for m in pi.ComputeInstanceTransformsAtTime(Usd.TimeCode.Default(), Usd.TimeCode.Default()):
                    m = np.array(m) @ tree
                    plain.append(pts @ m[:3, :3] + m[3, :3])
            elif prim.IsA(UsdGeom.Mesh) and not prim.GetParent().IsA(UsdGeom.PointInstancer):
                m = np.array(UsdGeom.Xformable(prim).GetLocalTransformation()) @ tree
                plain.append(np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float) @ m[:3, :3] + m[3, :3])
    plain = np.concatenate(plain)

    def ordered(a):
        a = np.round(a, 6)
        return a[np.lexsort((a[:, 2], a[:, 1], a[:, 0]))]

    worst = float(np.abs(ordered(flat) - ordered(plain)).max())
    nested = [str(p.GetPath()) for p in stage.Traverse()
              if p.IsA(UsdGeom.PointInstancer) and any(q.IsA(UsdGeom.PointInstancer) for q in Usd.PrimRange(p) if q != p)]
    unbound = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh) and p.GetName() == "trunk"
               and not UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]]
    print(f"{len(spots)} trees, {n_instances} instances, {len(flat)} points compared")
    print(f"largest difference between flat and plain placement: {worst * 1000:.2f} mm")
    print(f"instancers inside instancers: {len(nested)}, trunk copies without a material: {len(unbound)}")
    ok = len(flat) == len(plain) and worst < 0.005 and not nested and not unbound
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
