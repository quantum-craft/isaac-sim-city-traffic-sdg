"""Convert a vehicle model from the Webots simulator's PROTO / OBJ files into a USD asset.

    python assets/tools/import_vehicle.py sedan --webots <path to a webots checkout> [--out assets/vehicles]

Runs outside Isaac Sim: needs `usd-core`, `numpy`, `opencv-python`, `pyfqmr`, `scipy` (pip). What it writes:

    <out>/<name>/<name>.usda            interface layer: variant sets `LOD` and `paint`, extentsHint, licence
    <out>/<name>/payload/lod0.usdc      geometry of each level of detail (binary crate), loaded as a payload
    <out>/<name>/payload/lod1.usdc
    <out>/<name>/payload/lod2.usdc
    <out>/<name>/payload/mtl.usda       UsdPreviewSurface materials, referenced by every LOD
    <out>/<name>/textures/*.jpg         textures, resized

The asset's frame is the one the city uses: metres, Z up, +X forward, origin on the ground under the
centre of the footprint.
"""
import argparse
import math
import os
import re

import cv2
import numpy as np
from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdShade, Vt

TEX_SIZE = 1024
LODS = [("high", 1.0, True), ("mid", 0.35, True), ("low", 0.0, False)]   # name, fraction of triangles kept, textured
# "low" is not decimated: it is rebuilt from the side outline and cylinders, with untextured materials
PAINTS = {  # multiplies the body's base-colour texture
    "white": (0.90, 0.90, 0.88), "black": (0.03, 0.03, 0.035), "silver": (0.55, 0.57, 0.60),
    "grey": (0.22, 0.23, 0.25), "red": (0.55, 0.03, 0.03), "blue": (0.04, 0.12, 0.40),
    "yellow": (0.90, 0.62, 0.02),
}


# ------------------------------------------------------------------ reading
def _array(text, key, cols, dtype=float):
    m = re.search(key + r"\s*\[(.*?)\]", text, re.S)
    if m is None:
        return None
    v = np.array([t for t in re.split(r"[\s,]+", m.group(1).strip()) if t], dtype=dtype)
    return v.reshape(-1, cols) if cols else v


def read_proto_shape(path):
    """The single IndexedFaceSet of a Webots PROTO file -> (points, faces, uvs, uv_faces)."""
    text = open(path, encoding="utf-8").read()
    text = text[text.index("IndexedFaceSet"):]
    pts = _array(text, r"coord Coordinate \{\s*point", 3)
    uvs = _array(text, r"texCoord TextureCoordinate \{\s*point", 2)
    ci = _array(text, r"coordIndex", 0, int)
    ti = _array(text, r"texCoordIndex", 0, int)
    faces, uv_faces = _fan(ci), _fan(ti)
    assert len(faces) == len(uv_faces)
    return pts, faces, uvs, uv_faces


def _fan(idx):
    """-1 terminated polygon list -> triangles (fan)."""
    out, cur = [], []
    for i in idx:
        if i == -1:
            for k in range(1, len(cur) - 1):
                out.append((cur[0], cur[k], cur[k + 1]))
            cur = []
        else:
            cur.append(int(i))
    return np.array(out, dtype=np.int64)


def read_obj(path):
    """Wavefront OBJ -> (points, faces, uvs, uv_faces); polygons are fanned, normals are recomputed later."""
    pts, uvs, faces, uv_faces = [], [], [], []
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("v "):
            pts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("vt "):
            uvs.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("f "):
            vs, ts = [], []
            for tok in line.split()[1:]:
                a = tok.split("/")
                vs.append(int(a[0]))
                ts.append(int(a[1]) if len(a) > 1 and a[1] else 0)
            vs = [v - 1 if v > 0 else len(pts) + v for v in vs]
            ts = [t - 1 if t > 0 else (len(uvs) + t if t < 0 else -1) for t in ts]
            for k in range(1, len(vs) - 1):
                faces.append((vs[0], vs[k], vs[k + 1]))
                uv_faces.append((ts[0], ts[k], ts[k + 1]))
    pts, faces = np.array(pts, dtype=float), np.array(faces, dtype=np.int64)
    uv_faces = np.array(uv_faces, dtype=np.int64)
    if not uvs or (uv_faces < 0).any():
        uvs, uv_faces = np.zeros((1, 2)), np.zeros_like(faces)
    return pts, faces, np.array(uvs, dtype=float), uv_faces


# ------------------------------------------------------------------ mesh operations
def merged(meshes):
    """Several (points, faces, uvs, uv_faces) as one mesh."""
    pts, faces, uvs, uv_faces, n, m = [], [], [], [], 0, 0
    for p, f, t, tf in meshes:
        pts.append(p)
        faces.append(f + n)
        uvs.append(t)
        uv_faces.append(tf + m)
        n, m = n + len(p), m + len(t)
    return np.concatenate(pts), np.concatenate(faces), np.concatenate(uvs), np.concatenate(uv_faces)


def axis_angle(axis, angle):
    a = np.array(axis, dtype=float)
    a /= np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def placed(pts, rotation=None, translation=(0, 0, 0)):
    r = axis_angle(rotation[:3], rotation[3]) if rotation is not None else np.eye(3)
    return pts @ r.T + np.array(translation, dtype=float)


def _simplify(pts, faces, target, border):
    import pyfqmr

    if len(faces) <= max(target, 4):
        return pts, faces
    q = pyfqmr.Simplify()
    q.setMesh(np.ascontiguousarray(pts, dtype=np.float64), np.ascontiguousarray(faces, dtype=np.int32))
    q.simplify_mesh(target_count=int(target), aggressiveness=5, preserve_border=border, verbose=False)
    v, f, _ = q.getMesh()
    return np.asarray(v, dtype=float), np.asarray(f, dtype=np.int64)


def _cluster(pts, faces, cell):
    """Vertex clustering: every vertex moves to the mean of its grid cell; collapsed triangles go."""
    key = np.floor(pts / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    count = np.bincount(inv)
    v = np.stack([np.bincount(inv, weights=pts[:, k]) / count for k in range(3)], 1)
    f = inv[faces]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    # the same triangle more than once (in any rotation): keep one
    r = np.argmin(f, axis=1)
    f = np.stack([f[np.arange(len(f)), r], f[np.arange(len(f)), (r + 1) % 3], f[np.arange(len(f)), (r + 2) % 3]], 1)
    f = np.unique(f, axis=0)
    used, back = np.unique(f, return_inverse=True)
    return v[used], back.reshape(-1, 3)


def cluster_to(pts, faces, target):
    """Vertex clustering with the grid size that brings the mesh closest to `target` triangles from below."""
    lo, hi = 0.002, 0.6
    best = _cluster(pts, faces, hi)
    for _ in range(14):
        mid = (lo * hi) ** 0.5
        v, f = _cluster(pts, faces, mid)
        if len(f) > target:
            lo = mid
        else:
            hi, best = mid, (v, f)
    return best


def _closest_uv(q, tri_p, tri_uv, tree, k=8):
    """Texture coordinate at the point of the source surface closest to each query point."""
    out = np.zeros((len(q), 2))
    _, near = tree.query(q, k=min(k, len(tri_p)))
    near = near.reshape(len(q), -1)
    for i, (x, cand) in enumerate(zip(q, near)):
        a, b, c = tri_p[cand, 0], tri_p[cand, 1], tri_p[cand, 2]
        ab, ac, ax = b - a, c - a, x - a
        d00, d01, d11 = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1)
        d20, d21 = (ax * ab).sum(1), (ax * ac).sum(1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-20)
        v = np.clip((d11 * d20 - d01 * d21) / den, 0, 1)
        w = np.clip((d00 * d21 - d01 * d20) / den, 0, 1)
        over = np.maximum(v + w, 1.0)
        v, w = v / over, w / over
        u = 1.0 - v - w
        pt = u[:, None] * a + v[:, None] * b + w[:, None] * c
        j = int(np.argmin(((pt - x) ** 2).sum(1)))
        t = tri_uv[cand[j]]
        out[i] = u[j] * t[0] + v[j] * t[1] + w[j] * t[2]
    return out


def decimate(pts, faces, uvs, uv_faces, fraction, textured=True):
    """Quadric edge collapse (pyfqmr).

    textured: every UV island is simplified on its own with its border kept, so seams stay closed and the
    texture still fits; the new vertices get their texture coordinate from the closest point of the source.
    not textured: the whole surface is simplified freely and gets no texture coordinates (flat materials).
    """
    if fraction >= 0.999 or (len(uvs) <= 1 and len(faces) < 1500):   # small plain parts (wheels, lamps) stay
        return pts, faces, uvs, uv_faces
    if not textured or len(uvs) <= 1:
        # dense untextured parts. Edge collapse stalls on these meshes (double-walled panels, many small
        # shells), so whatever it leaves above the target is finished by vertex clustering.
        target = max(12, len(faces) * fraction)
        v, f = _simplify(pts, faces, target, border=False)
        if len(f) > 1.3 * target:
            v, f = cluster_to(pts, faces, target)
        return v, f, np.zeros((1, 2)), np.zeros_like(f)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    # split vertices where the texture coordinate differs: islands become separate components
    uvs, uv_weld = np.unique(np.round(uvs, 5), axis=0, return_inverse=True)   # equal values share an index
    uv_faces = uv_weld.reshape(-1)[uv_faces]
    key = faces.reshape(-1) * (len(uvs) + 1) + uv_faces.reshape(-1)
    uniq, inv = np.unique(key, return_inverse=True)
    sp = pts[uniq // (len(uvs) + 1)]
    st = uvs[uniq % (len(uvs) + 1)]
    sf = inv.reshape(-1, 3)
    n = len(uniq)
    g = coo_matrix((np.ones(len(sf) * 2), (np.r_[sf[:, 0], sf[:, 1]], np.r_[sf[:, 1], sf[:, 2]])), shape=(n, n))
    _, label = connected_components(g, directed=False)
    face_label = label[sf[:, 0]]
    out_p, out_f, out_t, base = [], [], [], 0
    for lab in np.unique(face_label):
        fi = sf[face_label == lab]
        used, local = np.unique(fi, return_inverse=True)
        ip, it, lf = sp[used], st[used], local.reshape(-1, 3)
        v, f = _simplify(ip, lf, max(2, round(len(lf) * fraction)), border=True) if len(lf) >= 8 else (ip, lf)
        tri_p, tri_uv = ip[lf], it[lf]
        t = _closest_uv(v, tri_p, tri_uv, cKDTree(tri_p.mean(1)))
        out_p.append(v)
        out_t.append(t)
        out_f.append(f + base)
        base += len(v)
    v, t, f = np.concatenate(out_p), np.concatenate(out_t), np.concatenate(out_f)
    return v, f, t, f.copy()


def profile(points, max_vertices):
    """Convex side outline (x, z) of a point set, reduced to at most `max_vertices` corners."""
    from scipy.spatial import ConvexHull

    xz = points[:, [0, 2]]
    poly = xz[ConvexHull(xz).vertices]                      # counter-clockwise
    while len(poly) > max_vertices:                         # drop the corner that changes the area least
        a, b, c = np.roll(poly, 1, 0), poly, np.roll(poly, -1, 0)
        area = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
        poly = np.delete(poly, int(np.argmin(area)), 0)
    return poly


def prism(poly, half_width):
    """Extrude an (x, z) outline across the vehicle (along Y), closed at both sides, facing outward."""
    n = len(poly)
    pts = np.concatenate([np.c_[poly[:, 0], np.full(n, -half_width), poly[:, 1]],
                          np.c_[poly[:, 0], np.full(n, half_width), poly[:, 1]]])
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces += [(i, j, n + j), (i, n + j, n + i)]
    for i in range(1, n - 1):
        faces += [(0, i, i + 1), (n, n + i + 1, n + i)]
    faces = np.array(faces, dtype=np.int64)
    tri = pts[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = (normal * (tri.mean(1) - pts.mean(0))).sum(1) < 0
    faces[flip] = faces[flip][:, ::-1]
    return pts, faces


def cylinder(centre, radius, half_width, sides=12):
    """Closed cylinder along Y (a wheel seen from far away)."""
    a = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    ring = np.stack([radius * np.cos(a), np.zeros(sides), radius * np.sin(a)], 1)
    pts = np.concatenate([ring + [0, -half_width, 0], ring + [0, half_width, 0], [[0, -half_width, 0], [0, half_width, 0]]])
    faces = []
    for i in range(sides):
        j = (i + 1) % sides
        faces += [(i, j, sides + j), (i, sides + j, sides + i), (2 * sides, j, i), (2 * sides + 1, sides + i, sides + j)]
    faces = np.array(faces, dtype=np.int64)
    tri = pts[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = (normal * (tri.mean(1) - pts.mean(0))).sum(1) < 0
    faces[flip] = faces[flip][:, ::-1]
    return pts + np.array(centre), faces


def proxy_parts(parts, proxy):
    """The far level of detail, rebuilt instead of decimated: the side outline of the body below the belt
    line extruded to the body width (painted), the outline above it extruded a little narrower (glass),
    and a cylinder per wheel. A few hundred triangles, no textures."""
    none_uv = np.zeros((1, 2))
    solid = np.concatenate([parts[s][0] for s in proxy["body"]])
    belt, half = proxy["belt_height"], proxy["half_width"]
    solid = solid[np.abs(solid[:, 1]) <= half + 0.02]                      # without the mirrors
    low = solid[solid[:, 2] <= belt + 0.02]
    high = np.concatenate([solid[solid[:, 2] >= belt]] + [parts[s][0][parts[s][0][:, 2] >= belt] for s in proxy["glass"]])
    out = {}
    shapes = [("body", low, half, 14, proxy["body_material"]),
              ("cabin", high, half * proxy["cabin_width"], 8, proxy["glass_material"])]
    if proxy.get("roof_height"):                                           # a painted roof above the glass band
        top = solid[solid[:, 2] >= proxy["roof_height"]]
        shapes.append(("roof", top + [0, 0, 0.02], half * proxy["cabin_width"] + 0.02, 8, proxy["body_material"]))
    for pname, pts, width, corners, mname in shapes:
        v, f = prism(profile(pts, corners), width)
        out[pname] = [v, f, none_uv, np.zeros_like(f), 0.4, mname]
    for wname in proxy["wheels"]:
        w = parts[wname][0]
        lo, hi = w.min(0), w.max(0)
        v, f = cylinder((lo + hi) / 2, (hi[2] - lo[2]) / 2, (hi[1] - lo[1]) / 2)
        out[wname] = [v, f, none_uv, np.zeros_like(f), 0.6, proxy["wheel_material"]]
    return out


def wheel(centre, radius, half_width, sides=28):
    """A plain wheel for models that come without one: tyre and a slightly proud rim (two meshes)."""
    tyre = cylinder(centre, radius, half_width, sides)
    rim = cylinder(centre, radius * 0.7, half_width + 0.004, sides)
    return tyre, rim


def corner_normals(pts, faces, crease):
    """Per-face-corner normals: faces around a vertex are averaged when they meet at less than `crease` rad.
    Vertices at the same position count as one, so a texture seam does not break the shading."""
    tri = pts[faces]
    _, weld = np.unique(np.round(pts, 5), axis=0, return_inverse=True)
    faces = weld.reshape(-1)[faces]                         # only used to find the faces around a vertex
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(fn, axis=1)
    unit = fn / np.maximum(area, 1e-20)[:, None]
    order = np.argsort(faces.reshape(-1), kind="stable")   # corners grouped by vertex
    vert = faces.reshape(-1)[order]
    face_of = order // 3
    starts = np.flatnonzero(np.r_[True, vert[1:] != vert[:-1]])
    ends = np.r_[starts[1:], len(vert)]
    out = np.zeros((len(faces) * 3, 3))
    cos_c = math.cos(crease)
    for s, e in zip(starts, ends):
        fs = face_of[s:e]
        u = unit[fs]
        keep = (u @ u.T) >= cos_c                           # which neighbours each face blends with
        n = keep.astype(float) @ fn[fs]                     # area weighted
        out[order[s:e]] = n
    ln = np.linalg.norm(out, axis=1)
    bad = ln < 1e-12
    out[bad] = np.repeat(unit, 3, axis=0)[bad]
    ln[bad] = 1.0
    return out / ln[:, None]


# ------------------------------------------------------------------ textures and materials
def texture(src, dst, size=TEX_SIZE):
    im = cv2.imread(src, cv2.IMREAD_COLOR)
    if im.shape[0] > size:
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    cv2.imwrite(dst, im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return os.path.getsize(dst)


def preview_material(stage, path, tex=None, **const):
    """UsdPreviewSurface; `tex` maps input name -> texture file (relative to the material layer)."""
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    for k, v in const.items():
        typ = Sdf.ValueTypeNames.Color3f if isinstance(v, tuple) else Sdf.ValueTypeNames.Float
        sh.CreateInput(k, typ).Set(Gf.Vec3f(*v) if isinstance(v, tuple) else float(v))
    if tex:
        st = UsdShade.Shader.Define(stage, path + "/st")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        st_out = st.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        for k, f in tex.items():
            t = UsdShade.Shader.Define(stage, f"{path}/{k}_tex")
            t.CreateIdAttr("UsdUVTexture")
            t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f))
            t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
            t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            if k == "diffuseColor":
                t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
                t.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(1, 1, 1, 1))
                sh.CreateInput(k, Sdf.ValueTypeNames.Color3f).ConnectToSource(
                    t.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
            elif k == "normal":
                t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
                t.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
                t.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
                sh.CreateInput(k, Sdf.ValueTypeNames.Normal3f).ConnectToSource(
                    t.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
            else:
                t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
                sh.CreateInput(k, Sdf.ValueTypeNames.Float).ConnectToSource(
                    t.CreateOutput("r", Sdf.ValueTypeNames.Float))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


# ------------------------------------------------------------------ writing
def write_mesh(stage, path, part, material_path):
    pts, faces, uvs, uv_faces, crease = part
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(corner_normals(pts, faces, crease).astype(np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    if len(uvs) > 1:
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        st.Set(Vt.Vec2fArray.FromNumpy(uvs.astype(np.float32)))
        st.SetIndices(Vt.IntArray.FromNumpy(uv_faces.reshape(-1).astype(np.int32)))
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*pts.min(0).tolist()), Gf.Vec3f(*pts.max(0).tolist())]))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(UsdShade.Material(stage.GetPrimAtPath(material_path)))
    return mesh


def new_layer_stage(path):
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    return stage


def write_asset(name, out_dir, parts, materials, info, proxy):
    """parts: {part name: (pts, faces, uvs, uv_faces, crease, material name)} already in the asset frame."""
    root_dir = os.path.join(out_dir, name)
    os.makedirs(os.path.join(root_dir, "payload"), exist_ok=True)
    root = f"/{name}"

    # materials: one layer, referenced by every LOD layer
    mtl_path = os.path.join(root_dir, "payload", "mtl.usda")
    stage = new_layer_stage(mtl_path)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, root).GetPrim())
    UsdGeom.Scope.Define(stage, f"{root}/Looks")
    for mname, (tex, const, flat) in materials.items():
        preview_material(stage, f"{root}/Looks/{mname}", tex, **const)
        if tex:  # the far level of detail has no textures: one colour per material
            preview_material(stage, f"{root}/Looks/{mname}Flat", None, **flat)
    textured_materials = {m for m, (tex, _, _) in materials.items() if tex}
    stage.GetRootLayer().Save()

    # geometry: one layer per level of detail
    report, lo, hi = [], None, None
    for k, (lod, fraction, textured) in enumerate(LODS):
        stage = new_layer_stage(os.path.join(root_dir, "payload", f"lod{k}.usdc"))
        prim = UsdGeom.Xform.Define(stage, root).GetPrim()
        stage.SetDefaultPrim(prim)
        prim.GetReferences().AddReference("./mtl.usda")
        UsdGeom.Scope.Define(stage, f"{root}/Geo")
        tris = 0
        for pname, (pts, faces, uvs, uv_faces, crease, mname) in (parts if textured else proxy_parts(parts, proxy)).items():
            keep = LOD_FRACTION.get(name, fraction) if 0 < fraction < 1 else fraction
            d = decimate(pts, faces, uvs, uv_faces, keep, True) if textured else (pts, faces, uvs, uv_faces)
            if not textured and mname in textured_materials:
                mname += "Flat"
            write_mesh(stage, f"{root}/Geo/{pname}", (*d, crease), f"{root}/Looks/{mname}")
            tris += len(d[1])
            if k == 0:
                lo = d[0].min(0) if lo is None else np.minimum(lo, d[0].min(0))
                hi = d[0].max(0) if hi is None else np.maximum(hi, d[0].max(0))
        stage.GetRootLayer().Save()
        report.append((lod, tris, os.path.getsize(stage.GetRootLayer().realPath)))

    # interface: what a scene references. Variants choose the payload (LOD) and tint the paint.
    stage = new_layer_stage(os.path.join(root_dir, f"{name}.usda"))
    layer = stage.GetRootLayer()
    layer.documentation = info["doc"]
    prim = UsdGeom.Xform.Define(stage, root).GetPrim()
    stage.SetDefaultPrim(prim)
    Usd.ModelAPI(prim).SetKind(Kind.Tokens.component)
    Usd.ModelAPI(prim).SetAssetName(name)
    prim.SetAssetInfoByKey("source", info["source"])
    prim.SetAssetInfoByKey("license", info["license"])
    UsdGeom.ModelAPI.Apply(prim).SetExtentsHint(
        Vt.Vec3fArray([Gf.Vec3f(*lo.tolist()), Gf.Vec3f(*hi.tolist())]))
    # Order matters: variant sets are listed strongest first. The materials arrive through the payload
    # inside the LOD variant, so `paint` has to come before `LOD` or its overrides would lose.
    paint_set = prim.GetVariantSets().AddVariantSet("paint")
    for pname, rgb in PAINTS.items():
        paint_set.AddVariant(pname)
        paint_set.SetVariantSelection(pname)
        with paint_set.GetVariantEditContext():
            for rel, attr in info["paint"]:      # the shader inputs that carry the body colour
                over = stage.OverridePrim(f"{root}/Looks/{rel}")
                if attr == "inputs:scale":
                    over.CreateAttribute(attr, Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*rgb, 1.0))
                else:
                    over.CreateAttribute(attr, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    paint_set.SetVariantSelection("white")
    lod_set = prim.GetVariantSets().AddVariantSet("LOD")
    for k, (lod, _, _) in enumerate(LODS):
        lod_set.AddVariant(lod)
        lod_set.SetVariantSelection(lod)
        with lod_set.GetVariantEditContext():
            prim.GetPayloads().AddPayload(f"./payload/lod{k}.usdc")
    lod_set.SetVariantSelection(LODS[0][0])
    layer.Save()
    return report, lo, hi


# ------------------------------------------------------------------ the models
def sedan(webots):
    """Tesla Model 3 from Webots (CC BY 4.0). Body + details + windows + lights + four wheels."""
    d = os.path.join(webots, "projects", "vehicles", "protos", "tesla")
    body_pose = dict(rotation=(0, -0.707107, -0.707107, -3.141588), translation=(1.39, 0, -0.36))
    wheels = {  # from TeslaModel3Simple.proto
        "wheel_fr": dict(translation=(2.94, -0.86, 0.03), rotation=(1, 0, 0, 1.570796)),
        "wheel_fl": dict(translation=(2.94, 0.86, 0.03), rotation=(0, -0.707107, -0.707107, -3.141593)),
        "wheel_rr": dict(translation=(0, -0.86, 0.02), rotation=(1, 0, 0, 1.570796)),
        "wheel_rl": dict(translation=(0, 0.86, 0.02), rotation=(0, 0.707107, 0.707107, 3.141593)),
    }
    parts = {}
    for pname, fname, crease, mname in [("body", "Coachwork", 0.8, "Body"), ("details", "Details", 0.8, "Details"),
                                        ("windows", "Windows", 1.0, "Glass"), ("lights", "FrontLights", 1.0, "Lamp")]:
        p, f, t, tf = read_proto_shape(os.path.join(d, f"TeslaModel3{fname}.proto"))
        parts[pname] = [placed(p, **body_pose), f, t, tf, crease, mname]
    p, f, t, tf = read_proto_shape(os.path.join(d, "TeslaModel3Wheel.proto"))
    for pname, pose in wheels.items():
        parts[pname] = [placed(p, **pose), f, t, tf, 1.8, "Wheel"]
    tex = lambda part: {k: f"../textures/{part}_{s}.jpg" for k, s in  # noqa: E731
                        [("diffuseColor", "base_color"), ("metallic", "metallic"), ("roughness", "roughness"),
                         ("normal", "normal"), ("occlusion", "occlusion")]}
    materials = {  # name: (textures, constants, constants of the untextured far version)
        "Body": (tex("bodywork"), {}, dict(diffuseColor=(0.9, 0.9, 0.88), roughness=0.25, metallic=0.7)),
        "Details": (tex("details"), {}, dict(diffuseColor=(0.06, 0.06, 0.065), roughness=0.6, metallic=0.1)),
        "Wheel": (tex("wheels"), {}, dict(diffuseColor=(0.04, 0.04, 0.045), roughness=0.6, metallic=0.2)),
        # tinted glass, opaque: there is no interior to see
        "Glass": (None, dict(diffuseColor=(0.01, 0.012, 0.015), roughness=0.05, metallic=0.0), None),
        "Lamp": (None, dict(diffuseColor=(0.55, 0.55, 0.55), roughness=0.08, metallic=0.6), None),
    }
    textures = [(os.path.join(d, "textures", f"tesla_model3_{part}_{s}.{ext}"), f"{part}_{s}.jpg")
                for part, exts in [("bodywork", "png jpg jpg jpg jpg"), ("details", "jpg jpg jpg jpg png"),
                                   ("wheels", "png png jpg jpg jpg")]
                for s, ext in zip(["base_color", "metallic", "normal", "occlusion", "roughness"], exts.split())]
    info = dict(
        doc="Sedan. Geometry and textures: Tesla Model 3 model from the Webots simulator (Cyberbotics Ltd.), "
            "CC BY 4.0, converted to USD with assets/tools/import_vehicle.py (levels of detail added, textures resized).",
        source="https://github.com/cyberbotics/webots/tree/master/projects/vehicles/protos/tesla",
        license="CC-BY-4.0",
        paint=[("Body/diffuseColor_tex", "inputs:scale"), ("BodyFlat/surface", "inputs:diffuseColor")])
    proxy = dict(body=["body", "details"], glass=["windows"], wheels=list(wheels),
                 belt_height=0.86, half_width=0.925, cabin_width=0.84,   # metres, asset frame (ground at z = 0)
                 body_material="Body", glass_material="Glass", wheel_material="Wheel")
    return parts, materials, textures, info, proxy


def van(webots):
    """Mercedes-Benz Sprinter from Webots (Apache 2.0): a long passenger van, about 140 000 triangles.
    Untextured: every part has one colour. Logos and the interior are left out; the wheels are plain."""
    d = os.path.join(webots, "projects", "vehicles", "protos", "mercedes_benz", "meshes")
    pose = dict(rotation=(0.57735, 0.57735, 0.57735, 2.094395))          # the meshes are Y up, Z forward

    def load(*names):
        return merged([read_obj(os.path.join(d, n + ".obj")) for n in names])

    groups = [  # part, obj files, crease, material
        ("body", ["coachwork", "coachwork_front", "roof_and_rear"], 0.6, "Body"),
        ("trim", ["plastic", "bumper"], 0.6, "Trim"),
        ("windows", ["windows"], 0.6, "Glass"),
        ("mirrors", ["mirrors"], 0.6, "Mirror"),
        ("fittings", ["rear_door_joints", "handles"], 0.6, "Fitting"),
        ("lamps_white", ["front_light", "backwards_white_lights"], 0.6, "LampWhite"),
        ("lamps_orange", ["left_indicator", "right_indicator"], 0.6, "LampOrange"),
        ("lamps_red", ["braking_side_lights", "braking_top_light", "tail_lights", "rear_fog_lights"], 0.6, "LampRed"),
    ]
    parts = {}
    for pname, files, crease, mname in groups:
        p, f, t, tf = load(*files)
        parts[pname] = [placed(p, **pose), f, np.zeros((1, 2)), np.zeros_like(f), crease, mname]
    p, f, t, tf = load("front_radiator")
    parts["radiator"] = [placed((p + [0, -0.136, 0]) * [1, 1.2, 1], **pose), f, np.zeros((1, 2)), np.zeros_like(f), 0.6, "Trim"]
    wheels = {"wheel_fr": (4.325, -0.85), "wheel_fl": (4.325, 0.85), "wheel_rr": (0.0, -0.85), "wheel_rl": (0.0, 0.85)}
    for wname, (x, y) in wheels.items():
        (tv, tf_), (rv, rf) = wheel((x, y, 0.0), 0.40, 0.15)   # VehicleWheel defaults: tyre radius 0.4, 0.3 wide
        parts[wname] = [tv, tf_, np.zeros((1, 2)), np.zeros_like(tf_), 0.7, "Wheel"]
        parts[wname + "_rim"] = [rv, rf, np.zeros((1, 2)), np.zeros_like(rf), 0.7, "Rim"]
    c = lambda rgb, rough, metal=0.0: (None, dict(diffuseColor=rgb, roughness=rough, metallic=metal), None)  # noqa: E731
    materials = {
        "Body": c((0.9, 0.9, 0.88), 0.3, 0.3), "Trim": c((0.02, 0.02, 0.022), 0.6), "Glass": c((0.02, 0.03, 0.04), 0.05),
        "Mirror": c((0.47, 0.53, 0.52), 0.3), "Fitting": c((0.2, 0.2, 0.2), 0.5, 0.5),
        "LampWhite": c((0.95, 0.95, 0.92), 0.2), "LampOrange": c((0.87, 0.41, 0.15), 0.3),
        "LampRed": c((0.43, 0.04, 0.04), 0.3), "Wheel": c((0.03, 0.03, 0.032), 0.8), "Rim": c((0.55, 0.56, 0.58), 0.35, 0.8),
    }
    info = dict(
        doc="Van. Geometry: Mercedes-Benz Sprinter model from the Webots simulator (Cyberbotics Ltd.), Apache 2.0, "
            "converted to USD with assets/tools/import_vehicle.py (logos and interior left out, plain wheels, "
            "levels of detail added).",
        source="https://github.com/cyberbotics/webots/tree/master/projects/vehicles/protos/mercedes_benz",
        license="Apache-2.0", paint=[("Body/surface", "inputs:diffuseColor")])
    proxy = dict(body=["body", "trim"], glass=["windows"], wheels=list(wheels),
                 belt_height=1.38, half_width=1.0, cabin_width=0.97, roof_height=2.2,
                 body_material="Body", glass_material="Glass", wheel_material="Wheel")
    return parts, materials, [], info, proxy


MODELS = {"sedan": ("sedan_model3", sedan), "van": ("van_sprinter", van)}
LOD_FRACTION = {"sedan_model3": 0.35, "van_sprinter": 0.12}   # triangles kept by the "mid" level


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(MODELS))
    ap.add_argument("--webots", required=True, help="path to a checkout of github.com/cyberbotics/webots")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vehicles"))
    args = ap.parse_args()
    name, fn = MODELS[args.model]
    parts, materials, textures, info, proxy = fn(args.webots)

    # move to the city's frame: footprint centre at the origin, wheels on the ground
    allp = np.concatenate([p[0] for p in parts.values()])
    lo, hi = allp.min(0), allp.max(0)
    shift = np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    for p in parts.values():
        p[0] = p[0] + shift

    os.makedirs(os.path.join(args.out, name, "textures"), exist_ok=True)
    tex_bytes = sum(texture(src, os.path.join(args.out, name, "textures", dst)) for src, dst in textures)
    report, lo, hi = write_asset(name, args.out, parts, materials, info, proxy)
    print(f"{name}: size {np.round(hi - lo, 3).tolist()} m, textures {tex_bytes / 1e6:.2f} MB")
    for lod, tris, size in report:
        print(f"  LOD {lod:5s} {tris:7d} triangles  {size / 1e3:8.1f} kB")


if __name__ == "__main__":
    main()
