# microgate-rs

microgate in Python. It opens every format micro-reader reads, and OME-Zarr images,
plates, wells and collections, as one model, and reads regions into NumPy arrays. The
opening, the metadata and the reads all run in Rust (microgate, with micro-reader,
ome-zarr-pyramid and dyna-zarr under it). The Python objects are built by Rust and are
read-only.

```
pip install microgate-rs
```

One wheel per platform (Linux x86_64 and aarch64, macOS arm64 and x86_64, Windows x64)
serves every Python from 3.11 on. The wheels hold microgate and every library under it;
their licences are in `THIRD_PARTY_LICENSES.txt`.

```python
import microgate_rs as mg

ds = mg.open("plate.ome.zarr")          # or a .ozx zip, a CZI, an ND2, a LIF, ...
ds.kind                                 # "image", "plate", "group" or "file"
ds.names                                # every image's name, nothing opened yet

image = ds[0]
image.dims, image.shape, image.dtype    # ('c', 'z', 'y', 'x'), (2, 10, 512, 512), 'uint16'
image.axes[2].unit                      # 'micrometer'
level = image.levels[1]
level.scale, level.translation          # from the level's matrix
level.storage                           # an OME-Zarr level's chunks, shards and codecs
image.channels[0].label, image.channels[0].color

plane = image[0, 5]                     # level 0, channel 0, plane 5: a NumPy array
small = level[:, 5, ::4, ::4]           # every 4th pixel, read stepped
same = image.read(z=5, c=0)             # by axis name

plate = ds.plates[0]
plate.grid, [w.name for w in plate.wells]
field = plate.field("B3", 0)            # a well by name, path or index
```

A `Gate` sets a memory budget for reading, shared out between micro-reader's decoding
and its cache: `mg.Gate(memory=2 << 30, threads=8).open(path)`. Without a gate,
`mg.open` uses micro-reader's own limits.

`mg.edit` edits a stored OME-Zarr's metadata in place, an image or every field of a
plate, with the arguments and the results of ome-zarr-pyramid's `IO().update_metadata`:

```python
mg.edit("image.ome.zarr", scales={"x": 0.1, "y": 0.1}, units={"x": "micrometer"},
        channels={0: {"label": "DAPI", "color": "blue"}, "GFP": {"active": False}},
        windows="auto")         # or "keep", "dtype", "data", "none"
```

Not here yet: writing whole OME-Zarr images (microgate's Workplan task MG2).
