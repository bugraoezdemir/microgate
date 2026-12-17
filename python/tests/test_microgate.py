"""microgate_rs on stores and files the tests write: OME-Zarr images (in folders and in
stored zips), a label image, an NGFF plate and its wells, a TIFF and an OME-TIFF plate.
Every value is checked against what was written."""

import json
import threading
import zipfile
from pathlib import Path

import numpy as np
import pytest

import microgate_rs as mg


# -- writers ---------------------------------------------------------------------------------


def group(path: Path, ome: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    doc = {"zarr_format": 3, "node_type": "group",
           "attributes": {"ome": {"version": "0.5", **ome}}}
    (path / "zarr.json").write_text(json.dumps(doc))


def array(path: Path, data: np.ndarray, chunks: tuple) -> None:
    """A Zarr v3 array of `data` (uint16), uncompressed, in chunks of `chunks`."""
    path.mkdir(parents=True, exist_ok=True)
    doc = {"zarr_format": 3, "node_type": "array", "shape": list(data.shape),
           "data_type": "uint16",
           "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(chunks)}},
           "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
           "fill_value": 0,
           "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]}
    (path / "zarr.json").write_text(json.dumps(doc))
    grid = [-(-n // c) for n, c in zip(data.shape, chunks)]
    for idx in np.ndindex(*grid):
        block = np.zeros(chunks, "<u2")
        sl = tuple(slice(i * c, min((i + 1) * c, n)) for i, c, n in zip(idx, chunks, data.shape))
        part = data[sl]
        block[tuple(slice(0, s) for s in part.shape)] = part
        key = path.joinpath("c", *map(str, idx))
        key.parent.mkdir(parents=True, exist_ok=True)
        key.write_bytes(block.tobytes())


AXES = [{"name": "c", "type": "channel"},
        {"name": "y", "type": "space", "unit": "micrometer"},
        {"name": "x", "type": "space", "unit": "micrometer"}]

#: level 0 of the image: 2 channels of 6 x 8, value 1000 c + 10 y + x
DATA = (1000 * np.arange(2)[:, None, None] + 10 * np.arange(6)[None, :, None]
        + np.arange(8)[None, None, :]).astype(np.uint16)


def image_store(path: Path) -> None:
    """A 0.5 image of two levels (the second every 2nd pixel, placed at the window
    centres), an omero block, and a label image under labels/cells."""
    group(path, {"multiscales": [{"axes": AXES, "datasets": [
        {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 0.5, 0.25]}]},
        {"path": "1", "coordinateTransformations": [
            {"type": "scale", "scale": [1, 1.0, 0.5]},
            {"type": "translation", "translation": [0, 0.25, 0.125]}]}]}],
        "omero": {"channels": [
            {"label": "DAPI", "color": "0000FF", "active": True,
             "window": {"start": 0, "end": 1500, "min": 0, "max": 65535}},
            {"label": "GFP", "color": "00FF00", "active": False}],
            "rdefs": {"model": "color", "defaultZ": 0}}})
    array(path / "0", DATA, (1, 4, 3))
    array(path / "1", DATA[:, ::2, ::2], (2, 3, 4))
    group(path / "labels", {"labels": ["cells"]})
    cells = path / "labels" / "cells"
    group(cells, {"image-label": {"colors": []}, "multiscales": [{"axes": AXES[1:], "datasets": [
        {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [0.5, 0.25]}]}]}]})
    array(cells / "0", (np.arange(48) % 3).reshape(6, 8).astype(np.uint16), (6, 8))


def plate_store(path: Path) -> None:
    """A 0.5 plate: wells A/1 (fields 0, 1) and A/2 (field 0); field k of well w is
    10 w + k everywhere (2 x 2)."""
    group(path, {"plate": {"name": "screen", "rows": [{"name": "A"}],
                           "columns": [{"name": "1"}, {"name": "2"}],
                           "wells": [{"path": "A/1", "rowIndex": 0, "columnIndex": 0},
                                     {"path": "A/2", "rowIndex": 0, "columnIndex": 1}]}})
    group(path / "A", {})
    for w, fields in ((1, 2), (2, 1)):
        well = path / "A" / str(w)
        group(well, {"well": {"images": [{"path": str(k)} for k in range(fields)]}})
        for k in range(fields):
            f = well / str(k)
            group(f, {"multiscales": [{"axes": AXES[1:], "datasets": [
                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1]}]}]}]})
            array(f / "0", np.full((2, 2), 10 * w + k, np.uint16), (2, 2))


def stored_zip(folder: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(folder).as_posix())


def plate_xml(wells: int, fields: int) -> str:
    """OME-XML for one row of `wells` wells, `fields` 4 x 4 fields each, in IFD order."""
    images, ws, k = [], [], 0
    for w in range(wells):
        samples = []
        for f in range(fields):
            samples.append(f'<WellSample ID="WellSample:{w}:{f}" Index="{k}">'
                           f'<ImageRef ID="Image:{k}"/></WellSample>')
            images.append(
                f'<Image ID="Image:{k}" Name="w{w}f{f}"><Pixels ID="Pixels:{k}" '
                f'DimensionOrder="XYZCT" Type="uint16" SizeX="4" SizeY="4" SizeZ="1" '
                f'SizeC="1" SizeT="1" BigEndian="false"><Channel ID="Channel:{k}:0" '
                f'SamplesPerPixel="1"/><TiffData IFD="{k}" PlaneCount="1"/></Pixels></Image>')
            k += 1
        ws.append(f'<Well ID="Well:{w}" Row="0" Column="{w}">{"".join(samples)}</Well>')
    return ('<?xml version="1.0" encoding="UTF-8"?>'
            '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">'
            f'<Plate ID="Plate:0" Name="P1" Rows="1" Columns="{wells}" '
            'RowNamingConvention="letter" ColumnNamingConvention="number">'
            f'{"".join(ws)}</Plate>{"".join(images)}</OME>')


# -- an image ----------------------------------------------------------------------------------


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "image.zarr"
    image_store(path)
    return path


def test_an_ome_zarr_image_and_its_model(store):
    ds = mg.open(store)
    assert (ds.kind, ds.format, len(ds), ds.names, ds.plates) == (
        "image", "ome-zarr", 1, ["image.zarr"], [])
    im = ds[0]
    assert (im.name, im.role, im.version, im.attachment) == ("image.zarr", "image", "0.5", False)
    assert im.dims == ["c", "y", "x"] and im.ndim == 3
    assert [(a.name, a.kind, a.unit) for a in im.axes] == [
        ("c", "channel", None), ("y", "space", "micrometer"), ("x", "space", "micrometer")]
    assert (im.shape, im.dtype, im.channel_axis) == ((2, 6, 8), "uint16", 0)
    l0, l1 = im.levels
    assert (l0.path, l0.shape, l0.unit) == ("0", (2, 6, 8), [1, 4, 3])
    assert (l1.path, l1.shape) == ("1", (2, 3, 4))
    assert l0.scale == [1, 0.5, 0.25] and l0.translation == [0, 0, 0]
    assert l1.scale == [1, 1.0, 0.5] and l1.translation == [0, 0.25, 0.125]
    assert l1.matrix == [[1, 0, 0, 0], [0, 1.0, 0, 0.25], [0, 0, 0.5, 0.125]]
    dapi, gfp = im.channels
    assert (dapi.label, dapi.color, dapi.active) == ("DAPI", "0000FF", True)
    assert dapi.window == {"start": 0, "end": 1500, "min": 0, "max": 65535}
    assert (gfp.label, gfp.window, gfp.active) == ("GFP", None, False)
    assert im.rendering == {"model": "color", "default_z": 0, "default_t": None}
    assert (im.system, im.edges, im.index) == (None, [], {})
    assert im.location.endswith("image.zarr")
    st = l1.storage
    assert (st["zarr_format"], st["chunks"], st["shards"]) == (3, (2, 3, 4), None)
    assert st["metadata"]["codecs"] == [{"name": "bytes", "configuration": {"endian": "little"}}]


def test_a_sharded_levels_storage(tmp_path):
    path = tmp_path / "sharded.zarr"
    group(path, {"multiscales": [{"axes": AXES[1:], "datasets": [
        {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1]}]}]}]})
    (path / "0").mkdir()
    (path / "0" / "zarr.json").write_text(json.dumps({
        "zarr_format": 3, "node_type": "array", "shape": [8, 8], "data_type": "uint16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [{"name": "sharding_indexed", "configuration": {
            "chunk_shape": [4, 4],
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}},
                       {"name": "zstd", "configuration": {"level": 5, "checksum": False}}],
            "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}},
                             {"name": "crc32c"}],
            "index_location": "end"}}]}))
    st = mg.open(path)[0].levels[0].storage
    assert (st["zarr_format"], st["chunks"], st["shards"]) == (3, (4, 4), (8, 8))
    inner = st["metadata"]["codecs"][0]["configuration"]["codecs"]
    assert inner[1] == {"name": "zstd", "configuration": {"level": 5, "checksum": False}}


def test_reads_index_like_numpy(store):
    im = mg.open(store)[0]
    np.testing.assert_array_equal(im[...], DATA)
    np.testing.assert_array_equal(np.asarray(im.levels[0]), DATA)
    np.testing.assert_array_equal(np.asarray(im.levels[1], dtype=float), DATA[:, ::2, ::2])
    for key in [(1,), (1, 2), (0, slice(1, 5), slice(2, 7)), (-1, -2, -3), (Ellipsis, 3),
                (slice(None), slice(1, None, 2), slice(None, None, 3)), (0, ..., slice(5, 1)),
                slice(0, 1)]:
        np.testing.assert_array_equal(im[key], DATA[key])
    np.testing.assert_array_equal(im.read(y=slice(2, 4), c=1), DATA[1, 2:4])
    np.testing.assert_array_equal(im.read(1, x=0), DATA[:, ::2, ::2][:, :, 0])
    got = im[0, 1:3, 2:5]
    assert got.flags.c_contiguous and got.dtype == np.uint16


def test_bad_keys_are_refused(store):
    im = mg.open(store)[0]
    with pytest.raises(IndexError):
        im[2]
    with pytest.raises(IndexError):
        im[0, 0, 0, 0]
    with pytest.raises(IndexError):
        im[..., 0, ...]
    with pytest.raises(ValueError, match="step"):
        im[:, ::-1]
    with pytest.raises(TypeError):
        im["a"]
    with pytest.raises(KeyError, match="no axis 'z'"):
        im.read(z=0)
    with pytest.raises(IndexError):
        im.read(3)
    with pytest.raises(IndexError):
        mg.open(store)[1]


def test_a_label_image_has_its_role(store):
    ds = mg.open(store / "labels" / "cells")
    im = ds[0]
    assert (ds.kind, im.role, im.dims, im.shape) == ("image", "label", ["y", "x"], (6, 8))
    np.testing.assert_array_equal(im[:], (np.arange(48) % 3).reshape(6, 8))


def test_an_image_in_a_zip_reads_as_in_its_folder(store, tmp_path):
    zipped = tmp_path / "image.ozx"
    stored_zip(store, zipped)
    a, b = mg.open(store)[0], mg.open(zipped)[0]
    assert b.name == "image.ozx"
    assert [lv.matrix for lv in a.levels] == [lv.matrix for lv in b.levels]
    assert [lv.shape for lv in a.levels] == [lv.shape for lv in b.levels]
    for la, lb in zip(a.levels, b.levels):
        np.testing.assert_array_equal(np.asarray(la), np.asarray(lb))


def test_reads_from_several_threads(store):
    im = mg.open(store)[0]
    errors = []

    def work(c):
        for _ in range(50):
            if not (im[c] == DATA[c]).all():
                errors.append(c)

    threads = [threading.Thread(target=work, args=(c % 2,)) for c in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


# -- plates and groups ---------------------------------------------------------------------------


def test_an_ngff_plate(tmp_path):
    path = tmp_path / "plate.zarr"
    plate_store(path)
    ds = mg.open(path)
    assert (ds.kind, len(ds), ds.names) == ("plate", 3, ["A1 field 0", "A1 field 1", "A2 field 0"])
    np.testing.assert_array_equal(ds[1][:], np.full((2, 2), 11))
    (plate,) = ds.plates
    assert (plate.name, plate.rows, plate.columns, plate.grid, plate.field_count) == (
        "screen", ["A"], ["1", "2"], (1, 2), 2)
    assert [(w.path, w.name, w.row, w.column) for w in plate.wells] == [
        ("A/1", "A1", 0, 0), ("A/2", "A2", 0, 1)]
    assert [f.path for f in plate.wells[0].fields] == ["0", "1"]
    for well, k, value in [("A2", 0, 20), ("A/1", 1, 11), (0, 0, 10)]:
        im = plate.field(well, k)
        np.testing.assert_array_equal(im[:], np.full((2, 2), value))
    assert plate.field("A1", 1).name == "A1 field 1"
    with pytest.raises(KeyError):
        plate.field("B1")
    with pytest.raises(IndexError):
        plate.field(2)
    with pytest.raises(ValueError):
        plate.field("A2", 1)

    well = mg.open(path / "A" / "1")
    assert (well.kind, well.names) == ("group", ["field 0", "field 1"])
    np.testing.assert_array_equal(well[-1][:], np.full((2, 2), 11))

    zipped = tmp_path / "plate.ozx"
    stored_zip(path, zipped)
    z = mg.open(zipped)
    assert (z.kind, z.names) == ("plate", ds.names)
    np.testing.assert_array_equal(z.plates[0].field("A2")[:], np.full((2, 2), 20))


# -- files -------------------------------------------------------------------------------------


def test_a_tiff_through_micro_reader(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    stack = (np.arange(3 * 20 * 30).reshape(3, 20, 30) % 251).astype(np.uint8)
    path = tmp_path / "stack.tif"
    tifffile.imwrite(path, stack, photometric="minisblack", metadata={"axes": "ZYX"})
    ds = mg.open(path)
    assert (ds.kind, ds.format, len(ds), ds.plates) == ("file", "tiff", 1, [])
    im = ds[0]
    assert im.version == "tiff (micro-reader)"
    assert im.levels[0].storage is None
    assert im.dtype == "uint8"
    data = im[...]
    assert data.size == stack.size
    np.testing.assert_array_equal(data.reshape(stack.shape), stack)
    lead = (0,) * (im.ndim - 2)
    np.testing.assert_array_equal(im[lead + (slice(None, None, 3), slice(1, None, 4))],
                                  data.reshape(im.shape)[lead + (slice(None, None, 3), slice(1, None, 4))])


def test_an_ome_tiff_plate_through_micro_reader(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    path = tmp_path / "plate.ome.tif"
    planes = np.stack([np.full((4, 4), k + 1, np.uint16) for k in range(4)])
    tifffile.imwrite(path, planes, photometric="minisblack", description=plate_xml(2, 2),
                     metadata=None)
    ds = mg.open(path)
    assert (ds.kind, len(ds)) == ("file", 4)
    (plate,) = ds.plates
    assert (plate.name, plate.grid, [w.name for w in plate.wells]) == ("P1", (1, 2), ["A1", "A2"])
    im = plate.field("A2", 1)
    assert im.index["well"] == 1
    np.testing.assert_array_equal(im[...].reshape(4, 4), np.full((4, 4), 4))
    assert ds.names[3] == im.name


def test_missing_paths_and_gates(tmp_path, store):
    with pytest.raises(FileNotFoundError):
        mg.open(tmp_path / "missing.zarr")
    gate = mg.Gate(memory=512 << 20, threads=2)
    assert gate.threads == 2
    shares = gate.shares
    assert set(shares) == {"decode", "cache", "margin"}
    assert sum(shares.values()) <= 512 << 20
    np.testing.assert_array_equal(gate.open(store)[0][0], DATA[0])
    assert mg.Gate().shares is None
    with pytest.raises(ValueError):
        mg.Gate(threads=0)
    assert issubclass(mg.MicrogateError, Exception)


# -- editing a store's metadata ----------------------------------------------------------------


def ome_of(path: Path) -> dict:
    return json.loads((path / "zarr.json").read_text())["attributes"]["ome"]


def test_edit_an_images_sizes_units_and_channels(store):
    notes = mg.edit(store, scales={"x": 0.1}, units={"y": "nanometer"},
                    channels={0: {"label": "Hoechst"},
                              "GFP": {"color": "magenta", "window": {"start": 5, "end": 50}}})
    assert notes == []
    ome = ome_of(store)
    ds = ome["multiscales"][0]["datasets"]
    assert ds[0]["coordinateTransformations"][0]["scale"] == [1, 0.5, 0.1]
    # level 1 keeps its factor 2, and its translation moves with the size
    assert ds[1]["coordinateTransformations"][0]["scale"] == [1, 1.0, 0.2]
    assert ds[1]["coordinateTransformations"][1]["translation"] == pytest.approx([0, 0.25, 0.05])
    assert ome["multiscales"][0]["axes"][1]["unit"] == "nanometer"
    dapi, gfp = ome["omero"]["channels"]
    assert dapi["label"] == "Hoechst" and dapi["color"] == "0000FF"
    assert gfp["color"] == "FF00FF" and gfp["window"] == {"start": 5, "end": 50}
    # the model reads the edit back
    image = mg.open(store)[0]
    assert [c.label for c in image.channels] == ["Hoechst", "GFP"]
    assert image.levels[0].scale == pytest.approx((1, 0.5, 0.1))


@pytest.mark.parametrize("windows, dapi, gfp", [
    ("data", (0, 57), (1000, 1057)),          # level 0's minimum and maximum
    ("dtype", (0, 65535), (0, 65535)),
])
def test_edit_windows(store, windows, dapi, gfp):
    mg.edit(store, windows=windows)
    found = [(c["window"]["start"], c["window"]["end"])
             for c in ome_of(store)["omero"]["channels"]]
    assert found == [dapi, gfp]
    mg.edit(store, windows="none")
    assert all("window" not in c for c in ome_of(store)["omero"]["channels"])


def test_edit_every_field_of_a_plate(tmp_path):
    path = tmp_path / "plate.zarr"
    plate_store(path)
    mg.edit(path, scales={"y": 2.0})
    for field in ("A/1/0", "A/1/1", "A/2/0"):
        ds = ome_of(path / field)["multiscales"][0]["datasets"][0]
        assert ds["coordinateTransformations"][0]["scale"] == [2.0, 1], field


def test_a_refused_edit_writes_nothing(store, tmp_path):
    before = (store / "zarr.json").read_text()
    with pytest.raises(ValueError, match="furlong"):
        mg.edit(store, units={"x": "furlong"})
    with pytest.raises(ValueError, match="keep, dtype, data, auto or none"):
        mg.edit(store, windows="minmax")
    with pytest.raises(TypeError, match="index"):
        mg.edit(store, channels={1.5: {"label": "x"}})
    with pytest.raises(TypeError, match="cannot be stored"):
        mg.edit(store, channels={0: {"label": object()}})
    assert (store / "zarr.json").read_text() == before
    zipped = tmp_path / "image.ozx"
    stored_zip(store, zipped)
    with pytest.raises(ValueError):
        mg.edit(zipped, scales={"x": 1.0})
    with pytest.raises(FileNotFoundError):
        mg.edit(tmp_path / "none.zarr", scales={"x": 1.0})
