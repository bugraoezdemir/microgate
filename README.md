# microgate

microgate reads any microscopy format and, later, writes OME-Zarr, in Rust. It is one
gate to three libraries and adds no reader of its own:

| Library | What it does | Rust crate | Python package |
|---|---|---|---|
| [micro-reader](https://github.com/bugraoezdemir/micro-reader) | reads the microscopes' own formats: CZI, ND2, LIF, OME-TIFF, the slide scanners, the HCS plates and more | `micro-reader` | `micro-reader` |
| [ome-zarr-pyramid](https://github.com/Euro-BioImaging/ome_zarr_pyramid) | reads and writes OME-Zarr | `ome-zarr-pyramid` | `ome-zarr-pyramid` |
| [dyna-zarr](https://github.com/bugraoezdemir/dyna_zarr) | arrays, and the engine that reads, transforms and writes them | `dyna-zarr-arrays` and others | `dyna-zarr` |
| **microgate** | one `open` for all of them; later, conversion to OME-Zarr | `microgate` | `microgate-rs` (on PyPI from 0.0.1) |

Programs depend on microgate alone, not on the three libraries, so one set of versions
travels together. The first user is [micro-glancer](https://github.com/bugraoezdemir/micro-glancer),
the viewer.

## Status

microgate is new. `microgate::open` opens every format micro-reader reads and lists its
images, levels and metadata, and `File::read` reads regions. `ImageSource` gives one
level of an image as a dyna-zarr source, so dyna's views (slices, transposes,
concatenations, casts) and its engine read it; `microgate::levels` gives every level of
an image that way. `Gate::with_budget(bytes, threads)` gives reading one memory budget:
micro-reader's decoding gets what the files need, and its cache gets the rest, so a
viewer finds its tiles again. ome-zarr-pyramid's crate (`microgate::ozp`) and dyna-zarr's
transforms crate (`microgate::transforms`) are re-exported at the commits microgate
pins, so a program that reads OME-Zarr today depends on microgate alone.

`microgate::model` describes an image the same way whatever it was read from: an
OME-Zarr image (`model::Image::from_zarr`, levels read straight from its Zarr arrays) or
an image of a file (`model::Image::from_file`). Plates (`model::Plate`, from an NGFF
plate or from a file's wells and fields) and groups of images (`model::Group`: a well, a
bioformats2raw or NGFF 0.6 collection) give their images in the same form. An image has
named axes with their kinds
and units, levels as dyna-zarr arrays each with its matrix from index to world
coordinates, its channels and rendering settings, and its role (an image or a label
image). An OME-Zarr image keeps everything NGFF stores, NGFF 0.6 coordinate systems
included; a file's image is placed from its pixel sizes and position, as its converted
OME-Zarr would be.

`Gate::open_dataset` opens whatever a path holds as that model (`model::Dataset`): an
OME-Zarr image, plate, well or collection, or a file in one of the microscopes' own
formats with the plates it describes.

`microgate::edit` edits a stored OME-Zarr's metadata in place (pixel sizes, units,
channels, display windows, the OME-XML beside it), an image or every field of a plate,
by ome-zarr-pyramid's rules.

The Python binding `microgate-rs` (in [`python/`](python/README.md), module
`microgate_rs`) shows the same model in Python, reads regions into NumPy and edits
metadata, all in Rust.

Not yet:

- OME-Zarr through `microgate::open`, which returns a micro-reader file: it refuses an
  OME-Zarr store with a message that names ome-zarr-pyramid. Use `Gate::open_dataset`.
- Writing whole OME-Zarr images and converting.
- A writer's share of the memory budget (with writing).
- A release on crates.io. Depend on it by git commit for now.

## Use

```toml
[dependencies]
microgate = { git = "https://github.com/bugraoezdemir/microgate", rev = "<commit>" }
```

```rust
let file = microgate::open("scan.czi")?;
for (i, image) in file.images().iter().enumerate() {
    println!("{i}: {} {} {:?}", image.name, image.axes, image.levels[0].shape);
}

// the first 512 x 512 pixels of the first plane of image 0, full resolution
let image = &file.images()[0];
let region = [(0, 1), (0, 1), (0, 1), (0, 512), (0, 512)]; // t, c, z, y, x
let mut out = vec![0u8; image.region_bytes(&region)];
file.read(0, 0, &region, &mut out)?;
```

Files opened through one `microgate::Gate` share its reader's cache and threads.

## Build

- Rust 1.98 (pinned in `rust-toolchain.toml`).
- `cmake` on the path: micro-reader's codecs build libjpeg-turbo with it. With NASM
  also on the path, libjpeg-turbo gets its SIMD code; without, JPEG decoding is slower.
- A C compiler (MSVC on Windows).

`Cargo.lock` keeps `libdeflate-sys` at 1.26.1: 1.27.0 does not compile with MSVC
("C atomics require C11 or later"), as of 2026-12-09.

```
cargo test --locked
```

The Python binding, into a virtual environment (with `maturin`, `numpy`, `pytest` and
`tifffile` installed in it):

```
cd python
maturin develop --release
python -m pytest tests
python tests/parity.py PATH ...      # against micro-reader's and ome-zarr-pyramid's Python
```

## Licence

MIT. See [LICENSE](LICENSE).
