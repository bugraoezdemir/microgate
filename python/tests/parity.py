"""microgate_rs against the Python readers it replaces (Workplan MG3): every image of
every path given, its model and its pixels.

- A file in one of the microscopes' own formats: against micro-reader's Python
  (``micro_reader.open``): the images' names, axes, shapes, element types, pixel sizes,
  positions and channel names, and the pixels of every level.
- An OME-Zarr store (folder): against ome-zarr-pyramid's Python (``Pyramid.from_zarr``):
  each image's axes, level paths and shapes, element type, scales and translations, units,
  omero channels, and the pixels of every level.

Pixels: a level whose bytes are at most --whole MB is compared whole; a larger one at
its first plane's corner and centre (512 x 512 each). With --images N, a path with more
than N images is compared at N of them, spread evenly from the first to the last.

    python tests/parity.py PATH ... [--list FILE] [--whole 64] [--images N]

Prints one line per image and a summary; exits 1 when anything differs.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

import microgate_rs as mg


def regions(shape, whole_bytes, itemsize):
    """The keys to compare a level of `shape` by."""
    if np.prod(shape, dtype=np.int64) * itemsize <= whole_bytes:
        return [tuple(slice(None) for _ in shape)]
    lead = (0,) * (len(shape) - 2)
    y, x = shape[-2:]
    keys = [lead + (slice(0, 512), slice(0, 512))]
    cy, cx = max(0, y // 2 - 256), max(0, x // 2 - 256)
    keys.append(lead + (slice(cy, cy + 512), slice(cx, cx + 512)))
    return keys


def same_pixels(ours, theirs, shape, itemsize, whole):
    """Each region of `ours` (a microgate level) against `theirs(key)`; the regions that
    differ. A region both refuse (a damaged file) is the same answer; one only one side
    refuses is a difference."""
    bad = []
    for key in regions(shape, whole, itemsize):
        try:
            a = ours[key]
        except Exception as e:
            try:
                theirs(key)
            except Exception:
                continue                           # both refuse
            bad.append(f"pixels {key}: refused ({type(e).__name__}: {e}), the other reads it")
            continue
        try:
            b = np.asarray(theirs(key))
        except Exception as e:
            bad.append(f"pixels {key}: read, the other refuses ({type(e).__name__}: {e})")
            continue
        if a.shape != b.shape or a.dtype != b.dtype or not np.array_equal(a, b, equal_nan=True):
            bad.append(f"pixels {key}: {a.shape} {a.dtype} vs {b.shape} {b.dtype}")
    return bad


def picked(n, most):
    """The indices of the images to compare: all `n`, or `most` of them spread evenly."""
    if not most or n <= most:
        return list(range(n))
    if most == 1:
        return [0]
    return sorted({round(i * (n - 1) / (most - 1)) for i in range(most)})


def close(a, b):
    return a is not None and b is not None and len(a) == len(b) and np.allclose(a, b, rtol=1e-9, atol=1e-12)


def check_file(path, whole, most=0):
    import micro_reader

    ds = mg.open(path)
    f = micro_reader.open(path)
    out = []
    if len(ds) != len(f.images):
        return [(path, "", [f"{len(ds)} images vs micro-reader's {len(f.images)}"])]
    for k in picked(len(f.images), most):
        theirs = f.images[k]
        bad = []
        if ds.names[k] != theirs.name:
            bad.append(f"name {ds.names[k]!r} vs {theirs.name!r}")
        try:
            ours = ds[k]
        except Exception as e:                     # an image micro-reader cannot read
            try:
                theirs[(0,) * theirs.ndim]
                bad.append(f"refused ({e}), micro-reader reads it")
            except Exception:
                pass
            out.append((path, theirs.name, bad))
            continue
        if "".join(ours.dims) != theirs.axes:
            bad.append(f"axes {ours.dims} vs {theirs.axes}")
        if ours.shape != tuple(theirs.shape) or ours.dtype != str(np.dtype(theirs.dtype)):
            bad.append(f"shape {ours.shape} {ours.dtype} vs {theirs.shape} {theirs.dtype}")
        md = theirs.metadata
        level0 = ours.levels[0]
        for a, axis in enumerate(ours.dims):
            q = md.pixel_sizes.get(axis)
            want = q.value if q is not None and q.value > 0 else 1.0
            if level0.scale is None or not np.isclose(level0.scale[a], want):
                bad.append(f"pixel size {axis}: {level0.scale and level0.scale[a]} vs {want}")
            p = md.position.get(axis) if md.position else None
            want = p.value if p is not None else 0.0
            if not np.isclose(level0.translation[a], want):
                bad.append(f"position {axis}: {level0.translation[a]} vs {want}")
            unit = ours.axes[a].unit
            if (q.unit if q is not None and q.value > 0 else None) != unit:
                bad.append(f"unit {axis}: {unit} vs {q and q.unit}")
        names = [c.label for c in ours.channels]
        if names != [c.name for c in md.channels]:
            bad.append(f"channels {names} vs {[c.name for c in md.channels]}")
        levels = theirs.resolutions
        if len(levels) != len(ours.levels):
            bad.append(f"{len(ours.levels)} levels vs {len(levels)}")
        for lv, tl in zip(ours.levels, levels):
            if lv.shape != tuple(tl.shape):
                bad.append(f"level {lv.path} shape {lv.shape} vs {tl.shape}")
                continue
            bad += same_pixels(lv, lambda key: tl[key], lv.shape,
                               np.dtype(lv.dtype).itemsize, whole)
        out.append((path, theirs.name, bad))
    return out


def check_store(path, whole, most=0):
    import ome_zarr_pyramid as ozp

    ds = mg.open(path)
    out = []
    for k in picked(len(ds), most):
        ours = ds[k]
        bad = []
        try:
            theirs = ozp.Pyramid.from_zarr(ours.location)
        except Exception as e:
            out.append((path, ours.name, [f"ozp's Python cannot read it: {type(e).__name__}: {e}"]))
            continue
        m = theirs.meta
        if "".join(ours.dims) != theirs.axes:
            bad.append(f"axes {ours.dims} vs {theirs.axes}")
        paths = [lv.path for lv in ours.levels]
        if paths != list(m.resolution_paths):
            bad.append(f"levels {paths} vs {m.resolution_paths}")
        if ours.dtype != str(np.dtype(theirs.dtype)):
            bad.append(f"dtype {ours.dtype} vs {theirs.dtype}")
        units = [a.unit for a in ours.axes]
        if units != list(m.unit_list):
            bad.append(f"units {units} vs {m.unit_list}")
        placed = ours.version == "0.6"         # 0.6 matrices carry the image's placement
        for lv in ours.levels:
            if lv.path not in theirs.levels:
                continue
            arr = theirs.levels[lv.path]
            if lv.shape != tuple(arr.shape):
                bad.append(f"level {lv.path} shape {lv.shape} vs {arr.shape}")
                continue
            if not placed:
                if not close(lv.scale, m.scales[lv.path]):
                    bad.append(f"level {lv.path} scale {lv.scale} vs {m.scales[lv.path]}")
                t = m.get_translation(lv.path) if hasattr(m, "get_translation") else None
                want = list(t) if t is not None else [0.0] * len(lv.translation)
                if not close(lv.translation, want):
                    bad.append(f"level {lv.path} translation {lv.translation} vs {want}")
            bad += same_pixels(lv, lambda key, a=arr: a[key], lv.shape,
                               np.dtype(lv.dtype).itemsize, whole)
        try:
            omero = m.omero                    # ozp's Python raises without an omero block
        except RuntimeError:
            omero = None
        chans = omero.get("channels", []) if isinstance(omero, dict) else []
        theirs_ch = [(c.get("label"), c.get("color")) for c in chans]
        ours_ch = [(c.label, c.color) for c in ours.channels]
        if theirs_ch and ours_ch != theirs_ch:
            bad.append(f"channels {ours_ch} vs {theirs_ch}")
        out.append((path, ours.name, bad))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--list", help="a file of paths, one per line")
    ap.add_argument("--whole", type=float, default=64, help="MB below which a level is compared whole")
    ap.add_argument("--images", type=int, default=0, help="compare at most this many images a path (0: all)")
    a = ap.parse_args()
    paths = list(a.paths)
    if a.list:
        paths += [l.strip() for l in Path(a.list).read_text().splitlines() if l.strip()]
    whole = int(a.whole * (1 << 20))
    total = differ = failed = 0
    for p in paths:
        t = time.perf_counter()
        try:
            ds = mg.open(p)
            check = check_file if ds.kind == "file" else check_store
            rows = check(p, whole, a.images)
        except Exception as e:
            failed += 1
            print(f"FAIL  {p}: {type(e).__name__}: {e}", flush=True)
            continue
        for path, name, bad in rows:
            total += 1
            differ += bool(bad)
            print(f"{'DIFF' if bad else 'same'}  {path} :: {name}" + "".join(f"\n      {b}" for b in bad),
                  flush=True)
        print(f"      ({time.perf_counter() - t:.1f} s)", flush=True)
    print(f"\n{total} images: {total - differ} same, {differ} differ; {failed} paths failed")
    sys.exit(1 if differ or failed else 0)


if __name__ == "__main__":
    main()
