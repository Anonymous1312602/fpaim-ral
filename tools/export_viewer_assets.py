#!/usr/bin/env python3
"""Export meshes and SDF volumes for the interactive explorer on the project page.

Each (scene, method) pair becomes two files under assets/viewer/<scene>/ :

    <method>.glb       triangle mesh (geometry only), world coordinates, Z up
    <method>_sdf.png   8-bit mosaic of the SDF volume (one tile per Z slice)

and one entry in assets/viewer/scenes.json, which the page reads at load time.

Inputs per method
-----------------
    mesh      any file trimesh can read (.ply, .obj, .glb ...), in WORLD coordinates,
              i.e. the same frame as the bounds below. Optional.
    sdf       .npy (or .npz with key "sdf") float array of shape (nx, ny, nz), metres,
              positive in free space, sampled on a regular axis-aligned grid.
              NaN / inf cells are treated as unknown.
    bounds    XMIN YMIN ZMIN XMAX YMAX ZMAX: world coordinates of the centres of the
              first and last voxel (for a torch.linspace / np.linspace grid these
              are simply the linspace end points).
    unknown   optional bool array of the same shape; True cells are drawn grey
              (e.g. unobserved nvblox cells).

Commands (run from the repository root)
---------------------------------------
Everything at once, from a config file. This REPLACES the whole manifest, so the
page shows exactly what the config lists and every placeholder disappears:

    cp tools/viewer_data.example.json tools/viewer_data.json   # then edit paths + bounds
    python tools/export_viewer_assets.py batch tools/viewer_data.json

One method at a time (adds to, or replaces within, the existing manifest):

    python tools/export_viewer_assets.py add \
        --scene Rs_int --method fpaim_m --label "FP-AIM_M" \
        --mesh /path/to/mesh.ply --sdf /path/to/sdf.npy \
        --bounds XMIN YMIN ZMIN XMAX YMAX ZMAX

Regenerate the synthetic placeholder scenes (not results from the paper):

    python tools/export_viewer_assets.py demo

Requirements: numpy, pillow, trimesh, scipy.  fast-simplification is needed only
when a mesh has more faces than max_faces.  scikit-image only for `demo`.

Anonymity: GLB files written here contain geometry only. The script strips every
other field, but check any mesh you export by other means for creator metadata.
"""
import argparse
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "assets" / "viewer"
DEFAULTS = {"order": "xyz", "negate": False, "max_dim": 256, "max_faces": 200_000}
PLACEHOLDER_DIR = "placeholder"


def warn(msg):
    print(f"  WARNING: {msg}", file=sys.stderr)


# --------------------------------------------------------------------------- #
# SDF volume -> PNG mosaic
# --------------------------------------------------------------------------- #
def load_array(path):
    arr = np.load(path)
    if isinstance(arr, np.lib.npyio.NpzFile):
        key = "sdf" if "sdf" in arr.files else arr.files[0]
        arr = arr[key]
    return arr


def prepare_volume(sdf, unknown, bounds, order="xyz", negate=False, max_dim=160):
    """Validate, fill unknown cells, and resample to roughly cubic voxels."""
    sdf = np.asarray(sdf, dtype=np.float32)
    if sdf.ndim != 3:
        sys.exit(f"SDF must be a 3-D array, got shape {sdf.shape}")
    if unknown is not None:
        unknown = np.asarray(unknown, dtype=bool)
        if unknown.shape != sdf.shape:
            sys.exit(f"unknown mask shape {unknown.shape} != SDF shape {sdf.shape}")
    if order == "zyx":
        sdf = sdf.transpose(2, 1, 0)
        unknown = unknown.transpose(2, 1, 0) if unknown is not None else None
    if negate:
        sdf = -sdf

    bad = ~np.isfinite(sdf)
    if bad.any():
        unknown = bad if unknown is None else (unknown | bad)
    known = sdf if unknown is None else sdf[~unknown]
    if known.size == 0:
        sys.exit("SDF has no known cells")
    if float(np.abs(known).max()) > 50:
        warn(f"|SDF| reaches {float(np.abs(known).max()):.1f}; values are expected in metres")
    if known.min() >= 0 or known.max() <= 0:
        warn("SDF never changes sign, so no surface will be drawn in the slices")
    if unknown is not None and unknown.any():
        # Give unknown cells the value of the nearest known one so that resampling
        # and in-browser interpolation do not invent surfaces at the boundary.
        from scipy.ndimage import distance_transform_edt

        idx = distance_transform_edt(unknown, return_distances=False, return_indices=True)
        sdf = sdf[tuple(idx)]
    else:
        unknown = None

    extent = np.abs(np.asarray(bounds[3:], dtype=float) - np.asarray(bounds[:3], dtype=float))
    if np.any(extent <= 0):
        sys.exit(f"bounds must satisfy min < max on every axis, got {list(bounds)}")
    voxel = extent.max() / (max_dim - 1)
    target = [min(n, max(2, int(round(e / voxel)) + 1)) for n, e in zip(sdf.shape, extent)]
    if target != list(sdf.shape):
        from scipy.ndimage import map_coordinates

        grids = np.meshgrid(
            *[np.linspace(0, n - 1, m) for n, m in zip(sdf.shape, target)], indexing="ij"
        )
        sdf = map_coordinates(sdf, grids, order=1, mode="nearest")
        if unknown is not None:
            unknown = map_coordinates(unknown.astype(np.float32), grids, order=0, mode="nearest") > 0.5
    return sdf, unknown


def write_mosaic(sdf, unknown, vmin, vmax, path):
    """Quantise to 1..255 (0 = unknown) and tile the Z slices into one image."""
    nx, ny, nz = sdf.shape
    q = np.clip((sdf - vmin) / (vmax - vmin), 0.0, 1.0)
    q = (1 + np.rint(q * 254)).astype(np.uint8)
    if unknown is not None:
        q[unknown] = 0
    cols = int(math.ceil(math.sqrt(nz * ny / nx)))  # roughly square mosaic
    cols = max(1, min(cols, nz))
    rows = int(math.ceil(nz / cols))
    mosaic = np.zeros((rows * ny, cols * nx), dtype=np.uint8)
    for k in range(nz):
        r, c = divmod(k, cols)
        # image row = y index, image column = x index
        mosaic[r * ny:(r + 1) * ny, c * nx:(c + 1) * nx] = q[:, :, k].T
    Image.fromarray(mosaic, mode="L").save(path, optimize=True)
    return cols


# --------------------------------------------------------------------------- #
# Mesh -> GLB
# --------------------------------------------------------------------------- #
def write_glb(mesh_path, out_path, max_faces, bounds):
    import trimesh

    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    if len(mesh.faces) == 0:
        sys.exit(f"{mesh_path}: no faces found (point cloud?)")
    n_in = len(mesh.faces)
    if max_faces and n_in > max_faces:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=max_faces)
        except Exception as exc:  # fast-simplification missing, or API mismatch
            sys.exit(
                f"Mesh has {n_in:,} faces (> max_faces {max_faces:,}) and could not be "
                f"simplified: {exc}\nInstall it with `pip install fast-simplification`, "
                f"or set max_faces to 0 to keep the full mesh."
            )
    vertices = np.asarray(mesh.vertices, dtype=np.float32)

    # The mesh and the SDF grid must share one frame, or the cutting plane will not line up.
    lo, hi = np.asarray(bounds[:3], dtype=float), np.asarray(bounds[3:], dtype=float)
    mlo, mhi = vertices.min(0), vertices.max(0)
    margin = 0.25 * (hi - lo)
    if np.any(mhi < lo) or np.any(mlo > hi):
        warn(f"mesh bounding box {mlo.round(2)}..{mhi.round(2)} does not overlap the SDF bounds "
             f"{lo.round(2)}..{hi.round(2)}. Is the mesh in voxel or local coordinates?")
    elif np.any(mlo < lo - margin) or np.any(mhi > hi + margin):
        warn(f"mesh bounding box {mlo.round(2)}..{mhi.round(2)} extends well beyond the SDF bounds "
             f"{lo.round(2)}..{hi.round(2)}; check that both use the same world frame")

    # Geometry only: drop colours, textures and any metadata carried by the source file.
    # Normals are recomputed in the browser, which halves the file size.
    clean = trimesh.Trimesh(vertices=vertices, faces=np.asarray(mesh.faces), process=False)
    clean.export(out_path, file_type="glb", include_normals=False)
    return n_in, len(clean.faces)


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #
def new_manifest():
    return {"up": "z", "colormap": {"min": -1.0, "max": 2.0}, "reference": None,
            "default": None, "scenes": []}


def load_manifest(out_dir):
    path = out_dir / "scenes.json"
    if path.exists():
        manifest = json.loads(path.read_text())
        manifest.pop("placeholder", None)   # now tracked per method
        return manifest
    return new_manifest()


def save_manifest(out_dir, manifest):
    (out_dir / "scenes.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # Placeholder files that no entry points to any more are removed.
    used = {m[k] if k == "mesh" else m[k]["src"]
            for s in manifest["scenes"] for m in s.get("methods", [])
            for k in ("mesh", "sdf") if m.get(k)}
    pdir = out_dir / PLACEHOLDER_DIR
    if pdir.is_dir():
        for f in sorted(pdir.iterdir()):
            if f"{PLACEHOLDER_DIR}/{f.name}" not in used:
                f.unlink()
                print(f"  removed unused placeholder {f.name}")
        if not any(pdir.iterdir()):
            pdir.rmdir()
    left = [f"{s['id']}/{m['id']}" for s in manifest["scenes"] for m in s.get("methods", [])
            if m.get("placeholder")]
    if left:
        print(f"Still synthetic placeholders ({len(left)}): {', '.join(left)}")


def upsert(items, key, entry):
    for i, item in enumerate(items):
        if item["id"] == key:
            items[i] = entry if "methods" not in item else {**item, **entry}
            return items[i]
    items.append(entry)
    return entry


def export_method(out_dir, scene, method, label, mesh_path, sdf, bounds, unknown=None,
                  vmin=-1.0, vmax=2.0, order="xyz", negate=False, max_dim=160,
                  max_faces=200_000):
    """Write the files of one method and return its manifest entry."""
    scene_dir = Path(out_dir) / scene
    scene_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{scene} / {method}]")

    sdf, unknown = prepare_volume(sdf, unknown, bounds, order, negate, max_dim)
    png = scene_dir / f"{method}_sdf.png"
    cols = write_mosaic(sdf, unknown, vmin, vmax, png)
    entry = {
        "id": method,
        "label": label or method,
        "sdf": {
            "src": f"{scene}/{png.name}",
            "dims": list(sdf.shape),
            "cols": cols,
            "min": [round(float(v), 4) for v in bounds[:3]],
            "max": [round(float(v), 4) for v in bounds[3:]],
            "vmin": vmin,
            "vmax": vmax,
        },
    }
    note = f", {int(unknown.sum()):,} unknown cells" if unknown is not None else ""
    print(f"  sdf  {png.name}  {sdf.shape}  {png.stat().st_size / 1e6:.2f} MB{note}")
    if mesh_path:
        glb = scene_dir / f"{method}.glb"
        n_in, n_out = write_glb(mesh_path, glb, max_faces, bounds)
        entry["mesh"] = f"{scene}/{glb.name}"
        print(f"  mesh {glb.name}  {n_in:,} -> {n_out:,} faces  {glb.stat().st_size / 1e6:.2f} MB")
    return entry


def put_entry(manifest, scene, scene_label, entry):
    scene_entry = upsert(manifest["scenes"], scene,
                         {"id": scene, **({"label": scene_label} if scene_label else {})})
    scene_entry.setdefault("label", scene)
    scene_entry.setdefault("methods", [])
    upsert(scene_entry["methods"], entry["id"], entry)


# --------------------------------------------------------------------------- #
# batch: rebuild everything from a config file
# --------------------------------------------------------------------------- #
def batch(config_path, out_dir, allow_missing):
    cfg = json.loads(Path(config_path).read_text())
    base = Path(config_path).resolve().parent
    if out_dir:
        out_dir = Path(out_dir)
    elif cfg.get("out"):
        out_dir = Path(cfg["out"]).expanduser()
        out_dir = out_dir if out_dir.is_absolute() else base / out_dir
    else:
        out_dir = DEFAULT_OUT
    templates = cfg.get("paths", {})
    top = {**DEFAULTS, **cfg.get("options", {})}
    cmap = {"min": -1.0, "max": 2.0, **cfg.get("colormap", {})}
    methods = [m if isinstance(m, dict) else {"id": m} for m in cfg["methods"]]

    def locate(kind, scene, method, override):
        if kind in override:
            raw = override[kind]
        elif kind in templates:
            raw = templates[kind].format(scene=scene, method=method)
        else:
            return None, False
        if raw is None:
            return None, False
        p = Path(raw).expanduser()
        return (p if p.is_absolute() else base / p), kind in override

    # Resolve every path first, so a typo is reported before anything is written.
    jobs, missing = [], []
    for sc in cfg["scenes"]:
        if len(sc.get("bounds", [])) != 6:
            sys.exit(f"scene {sc.get('id')}: \"bounds\" must be 6 numbers "
                     f"[xmin, ymin, zmin, xmax, ymax, zmax]")
        for m in methods:
            if m["id"] in sc.get("skip", []):
                continue
            ov = sc.get("overrides", {}).get(m["id"], {})
            opts = {**top, **sc.get("options", {}), **{k: ov[k] for k in DEFAULTS if k in ov}}
            sdf, _ = locate("sdf", sc["id"], m["id"], ov)
            mesh, _ = locate("mesh", sc["id"], m["id"], ov)
            unknown, explicit = locate("unknown", sc["id"], m["id"], ov)
            if sdf is None or not sdf.exists():
                missing.append(f"{sc['id']}/{m['id']}: sdf  {sdf}")
                continue
            if mesh is not None and not mesh.exists():
                missing.append(f"{sc['id']}/{m['id']}: mesh {mesh}")
                mesh = None
            if unknown is not None and not unknown.exists():
                if explicit:
                    missing.append(f"{sc['id']}/{m['id']}: unknown {unknown}")
                unknown = None   # the template is optional: most methods have no mask
            jobs.append((sc, m, sdf, mesh, unknown, opts))
    if missing and not allow_missing:
        sys.exit("Missing input files (nothing was written):\n  " + "\n  ".join(missing) +
                 "\nFix the paths, list methods to leave out under \"skip\", set \"mesh\": null "
                 "in an override for a method without a mesh, or pass --allow-missing.")
    for line in missing:
        warn(f"skipped, file not found: {line}")

    manifest = new_manifest()
    manifest["colormap"] = {k: cmap[k] for k in cmap}
    manifest["reference"] = cfg.get("reference")
    manifest["default"] = cfg.get("default")
    for sc, m, sdf, mesh, unknown, opts in jobs:
        entry = export_method(
            out_dir, sc["id"], m["id"], m.get("label"), mesh, load_array(sdf), sc["bounds"],
            load_array(unknown) if unknown else None, cmap["min"], cmap["max"], **opts)
        put_entry(manifest, sc["id"], sc.get("label"), entry)
    for key in ("reference", "default"):
        ids = {m["id"] for m in methods}
        if manifest[key] and manifest[key] not in ids:
            warn(f"\"{key}\": \"{manifest[key]}\" is not one of the method ids {sorted(ids)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_manifest(out_dir, manifest)
    n = sum(len(s["methods"]) for s in manifest["scenes"])
    print(f"Wrote {out_dir / 'scenes.json'}: {len(manifest['scenes'])} scenes, {n} methods")


# --------------------------------------------------------------------------- #
# Synthetic placeholder scenes (not results from the paper)
# --------------------------------------------------------------------------- #
PLACEHOLDER_METHODS = [("nvblox", "nvblox"), ("isdf", "iSDF"), ("lgsdf", "LGSDF"),
                       ("fpaim_m", "FP-AIM_M"), ("fpaim_f", "FP-AIM_F"), ("gt", "GT")]
PLACEHOLDER_SCENES = [
    # id, column splits, row splits, doors (col, row, side, position 0..1), objects per room, seed
    ("Rs_int", [0, 3.4, 6.8], [0, 3.0, 6.0],
     [(0, 0, "E", .3), (0, 0, "N", .6), (1, 0, "N", .4), (0, 1, "E", .7)], 4, 7),
    ("Merom_0_int", [0, 3.6, 6.6, 10.4], [0, 3.4, 5.0, 8.2],
     [(0, 0, "N", .5), (1, 0, "N", .5), (2, 0, "N", .4), (0, 1, "E", .5), (1, 1, "E", .5),
      (0, 2, "S", .3), (1, 2, "S", .6), (2, 2, "S", .5)], 2, 3),
    ("Ihlen_0_int", [0, 4.2, 8.0, 11.6, 15.0], [0, 4.0, 5.8, 10.0],
     [(0, 0, "N", .5), (1, 0, "N", .4), (2, 0, "N", .6), (3, 0, "N", .5), (0, 1, "E", .5),
      (1, 1, "E", .5), (2, 1, "E", .5), (0, 2, "S", .6), (1, 2, "S", .4), (2, 2, "S", .5),
      (3, 2, "S", .5)], 1, 11),
]


def synthetic_scene(xs, ys, doors, per_room, seed, dx=0.04, height=2.6, wall=0.16):
    """Free-space mask of a made-up floorplan with boxes in it. Returns (sdf, lo, dx)."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    lo = np.array([xs[0] - 0.4, ys[0] - 0.4, -0.3])
    hi = np.array([xs[-1] + 0.4, ys[-1] + 0.4, height + 0.3])
    n = np.rint((hi - lo) / dx).astype(int) + 1
    X, Y, Z = np.meshgrid(*[lo[i] + dx * np.arange(n[i]) for i in range(3)],
                          indexing="ij", sparse=True)

    def box(x0, x1, y0, y1, z0, z1):
        return (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1) & (Z >= z0) & (Z <= z1)

    h = wall / 2
    cell = lambda i, j: (xs[i] + h, xs[i + 1] - h, ys[j] + h, ys[j + 1] - h)
    free = np.zeros(tuple(n), dtype=bool)
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            free |= box(*cell(i, j), 0, height)
    for i, j, side, f in doors:
        x0, x1, y0, y1 = cell(i, j)
        if side == "E":
            c = y0 + 0.5 + f * (y1 - y0 - 1.0)
            free |= box(x1 - 0.05, x1 + wall + 0.05, c - 0.45, c + 0.45, 0, 2.05)
        else:
            c = x0 + 0.5 + f * (x1 - x0 - 1.0)
            ya = y1 if side == "N" else y0 - wall
            free |= box(c - 0.45, c + 0.45, ya - 0.05, ya + wall + 0.05, 0, 2.05)

    rng = np.random.default_rng(seed)
    objects = np.zeros_like(free)
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            x0, x1, y0, y1 = cell(i, j)
            for _ in range(per_room):
                w, d, t = rng.uniform(0.4, 1.4), rng.uniform(0.35, 0.8), rng.uniform(0.4, 1.7)
                if rng.random() < 0.5:
                    w, d = d, w
                against = rng.integers(4)          # push the box against one wall
                ox = x0 if against == 0 else x1 - w if against == 1 else rng.uniform(x0, x1 - w)
                oy = y0 if against == 2 else y1 - d if against == 3 else rng.uniform(y0, y1 - d)
                objects |= box(ox, ox + w, oy, oy + d, 0, t)
    free &= ~objects
    sdf = (distance_transform_edt(free) - distance_transform_edt(~free)) * dx
    return gaussian_filter(sdf, 0.8).astype(np.float32), lo, dx


def demo(out_dir):
    from skimage.measure import marching_cubes
    import trimesh

    out_dir = Path(out_dir)
    shutil.rmtree(out_dir / "demo_room", ignore_errors=True)   # older single-room placeholder
    manifest = load_manifest(out_dir)
    manifest["scenes"] = [s for s in manifest["scenes"] if s["id"] != "demo_room"]
    manifest["reference"], manifest["default"] = "gt", "fpaim_m"
    cmap = manifest["colormap"]
    with tempfile.TemporaryDirectory() as tmp:
        for scene, xs, ys, doors, per_room, seed in PLACEHOLDER_SCENES:
            sdf, lo, dx = synthetic_scene(xs, ys, doors, per_room, seed)
            bounds = [*lo, *(lo + dx * (np.array(sdf.shape) - 1))]
            v, f, _, _ = marching_cubes(sdf, level=0.0, spacing=(dx, dx, dx))
            ply = Path(tmp) / f"{scene}.ply"
            trimesh.Trimesh(v + lo, f[:, ::-1], process=False).export(ply)
            # One shared geometry per scene: every method shows the same synthetic room, so
            # nothing here can be mistaken for a comparison. A second volume with a block of
            # unknown cells exercises the grey "unknown" rendering used for nvblox.
            unknown = np.zeros(sdf.shape, dtype=bool)
            unknown[int(sdf.shape[0] * 0.72):, :, :] = True
            full = export_method(out_dir, PLACEHOLDER_DIR, scene, None, ply, sdf, bounds,
                                 None, cmap["min"], cmap["max"], max_faces=40_000)
            part = export_method(out_dir, PLACEHOLDER_DIR, f"{scene}_partial", None, None, sdf,
                                 bounds, unknown, cmap["min"], cmap["max"])
            for method, label in PLACEHOLDER_METHODS:
                src = part if method == "nvblox" else full
                put_entry(manifest, scene, None, {
                    "id": method, "label": label, "placeholder": True,
                    "sdf": src["sdf"], "mesh": full["mesh"]})
    save_manifest(out_dir, manifest)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("batch", help="rebuild all viewer data from a config file")
    b.add_argument("config", help="JSON config, see tools/viewer_data.example.json")
    b.add_argument("--out", help=f"output folder (default: {DEFAULT_OUT})")
    b.add_argument("--allow-missing", action="store_true",
                   help="skip methods whose files are missing instead of aborting")

    a = sub.add_parser("add", help="add or replace one method of one scene")
    a.add_argument("--scene", required=True, help="scene id, used as folder name")
    a.add_argument("--scene-label", help="scene name shown on the page (default: id)")
    a.add_argument("--method", required=True, help="method id, used as file name")
    a.add_argument("--label", help="method name shown on the page (default: id)")
    a.add_argument("--mesh", help="mesh file readable by trimesh (.ply, .obj, .glb ...)")
    a.add_argument("--sdf", required=True, help=".npy float array, metres")
    a.add_argument("--bounds", required=True, nargs=6, type=float,
                   metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"))
    a.add_argument("--order", choices=["xyz", "zyx"], default=DEFAULTS["order"],
                   help="index order of the --sdf array (default xyz)")
    a.add_argument("--negate", action="store_true",
                   help="flip the sign (use if your SDF is negative in free space)")
    a.add_argument("--unknown", help=".npy bool array, True = unknown cell")
    a.add_argument("--max-dim", type=int, default=DEFAULTS["max_dim"],
                   help="voxels along the longest side of the exported volume")
    a.add_argument("--max-faces", type=int, default=DEFAULTS["max_faces"],
                   help="simplify meshes above this face count (0 = never)")
    a.add_argument("--reference", action="store_true",
                   help="use this method for the right-hand slice panel")
    a.add_argument("--default", action="store_true",
                   help="show this method first when the page loads")
    a.add_argument("--out", default=str(DEFAULT_OUT))

    d = sub.add_parser("demo", help="write the synthetic placeholder scenes")
    d.add_argument("--out", default=str(DEFAULT_OUT))

    args = ap.parse_args()
    if args.cmd == "demo":
        demo(args.out)
    elif args.cmd == "batch":
        batch(args.config, args.out, args.allow_missing)
    else:
        out_dir = Path(args.out)
        manifest = load_manifest(out_dir)
        cmap = manifest["colormap"]
        entry = export_method(
            out_dir, args.scene, args.method, args.label, args.mesh, load_array(args.sdf),
            args.bounds, load_array(args.unknown) if args.unknown else None,
            cmap["min"], cmap["max"], args.order, args.negate, args.max_dim, args.max_faces)
        put_entry(manifest, args.scene, args.scene_label, entry)
        if args.reference:
            manifest["reference"] = args.method
        if args.default:
            manifest["default"] = args.method
        save_manifest(out_dir, manifest)


if __name__ == "__main__":
    main()
