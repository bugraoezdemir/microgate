# Changelog

## 0.0.1 (unreleased)

- `microgate::open` and `Gate::open`: open every format micro-reader reads, through
  micro-reader's reader crate. Files opened through one `Gate` share
  its reader's cache and threads.
- `Gate::open_with(path, OpenOptions)`: micro-reader's open options (a tiled scene as one
  stitched image with `mosaic`, ...); `OpenOptions` is re-exported.
- An OME-Zarr store is refused with an `Unsupported` error that names ome-zarr-pyramid;
  `microgate::is_ome_zarr` tells one apart.
- `ImageSource`: one level of one image of an opened file as a dyna-zarr `Source`, so
  dyna's views and engine read it. A read decodes straight into the destination when its
  region is one block of it, and through a buffer otherwise. `microgate::levels` gives
  every level of an image; `microgate::array_dtype` maps micro-reader's element types to
  dyna's. A read decodes on the threads dyna passes to it (`File::read_with_threads`).
- `Gate::keep(bytes)`: a viewer keeps part of the budget for what it keeps of what it
  read (micro-glancer's every-8th-pixel planes of a plate's fields), taken from
  micro-reader's cache share, so reading and keeping stay within one budget (Bugra,
  2026-12-16). It returns what is granted: the cache gives what it has. `Shares` has a
  new field `kept` (0 unless asked for) and `Shares::keeping(wanted)`.
- `Gate::with_budget(bytes, threads)`: one memory budget for reading (Workplan decision
  MG-2). micro-reader's decoding gets what the files' read units need
  (`max(threads x min(unit, 16 MB), unit, micro-reader's floor)`), a margin of an eighth
  (at most 256 MB) stays free for dyna's view buffers, and micro-reader's cache gets the
  rest. Each opened file may raise the decoding share; a file that declares no read unit
  counts as 16 MB, the unit assumed at the start. Before (fixed 2026-12-14), such a file
  was left out, so a smaller unit declared earlier held the decoding limit at
  micro-reader's 64 MB floor: micro-glancer opened a DICOM (1 MB units) and then an
  InCell plate whose reads need 20 MB per thread, and hung (with micro-reader's nested
  reservations, fixed there). `Gate::shares` shows the split,
  `Shares::of` computes it, `largest_unit` gives a file's largest read unit. The limits
  are micro-reader's for the whole process: one gate with a budget per process.
- `ImageSource`'s cost counts only the buffer a read decodes into; micro-reader's own
  memory is booked in a gate's budget.
- `Source::stepped` on `ImageSource`: a stepped view of an image (every n-th pixel, as
  dyna's `sliced` asks for) reads through micro-reader's `File::read_stepped`, which
  decodes only the read units that hold kept positions, instead of reading the whole
  region and dropping the rest. Its cost is the region read plus one piece of a stepped
  read (`micro_reader::stepped::STEPPED_READ_BYTES`).
- micro-reader pinned at fe37e5d, its release 0.8.0 (with `Reader::open_format`,
  `File::read_with_threads`, `File::read_stepped`, reservations that do not wait on a
  thread already holding part of the budget, memory reserved per job instead of per
  batch, a CZI's metadata XML parsed once per file, and reads of a set of many files
  that no longer wait for one another).
- dyna-zarr pinned at 0092730 (its main with the public `Out::write` and
  `Out::contiguous_mut`).
- Re-exports micro-reader's reader crate (`microgate::reader`) and dyna-zarr's arrays
  crate (`microgate::arrays`) at the commits microgate pins.
- Re-exports ome-zarr-pyramid's crate (`microgate::ozp`, pinned at e49ebc4, its crate
  with the OME-Zarr model, on the same dyna-zarr) and dyna-zarr's transforms crate
  (`microgate::transforms`), so micro-glancer depends on microgate alone and one set of
  pins travels together.
- CI: fmt, clippy, cargo test on Linux, macOS and Windows, and a check that only one
  copy of each dyna-zarr crate is built.
- `microgate::model` (Workplan decision MG-3 = b): one description of an image for
  every source. `model::Image::from_zarr(group, rel, name, scene)` reads an OME-Zarr image
  through ome-zarr-pyramid's crate: its first multiscale, every level's array (straight
  from the Zarr array, with its decode unit) and matrix with the image's placement among
  its neighbours (NGFF 0.6 scenes), its `omero` block, its role (`Role::Label` for an
  `image-label`), its NGFF version, coordinate system and edges.
  `model::Image::from_file(file, i)` describes image `i` of a micro-reader file the same
  way: micro-reader's axes with NGFF kinds, matrices from the file's pixel sizes and
  position (coarser levels as ome-zarr-pyramid writes them), the channels' names and
  colours, and the file's index values (plate, well, field, ...).
- `model::Plate`: a plate of wells and their fields, from an NGFF plate
  (`Plate::read`, through ome-zarr-pyramid's crate, wells read in parallel) or from a
  file (`Plate::of_file`: the images that lie in wells, grouped by plate, and split by
  acquisition only when a field of a well was taken in several). `Plate::field` gives a
  field as a `model::Image`, placed by its well's NGFF 0.6 scene when there is one;
  `Plate::image_index` names a file's image for a well's field.
- `model::Group`: the images of a well, of a bioformats2raw collection or of an NGFF 0.6
  collection, each by its path and name (`Group::read`, `Group::image`).
- Tests of the model on stores the tests write: NGFF 0.4 (Zarr v2), 0.5 and 0.6 images,
  label images, an image and a plate in a zip (stored, as .ozx) read as in their folder,
  NGFF and file plates, a bioformats2raw collection.
- `Gate::open_dataset(path, options)` and `microgate::open_dataset(path)`: whatever a
  path holds as `model::Dataset`, the one open every caller shares. An NGFF plate, an
  OME-Zarr well or collection, an OME-Zarr image (a folder, or a `.zip` / `.ozx`), or a
  file in one of the microscopes' own formats with the plates it describes. Its images
  open when asked for (`Dataset::image(k)`: a group's members, a plate's fields well by
  well, a file's images), and `Dataset::name(k)` names them without opening them.
  `model::is_original` tells a microscope's file from an OME-Zarr store.
  `Plate::well_field` and `Plate::field_name` give a plate's k-th field and its name;
  `model::Image` and `model::Level` are `Clone`.
- **The Python binding `microgate-rs`** (module `microgate_rs`, in `python/`; Workplan
  MG3, decisions MG-1 = b and MG-3 = b): `microgate_rs.open(path)` and
  `Gate(memory, threads).open(path)` give a `Dataset` (a sequence of images, and its
  plates) with the model built by Rust: images with named axes (kinds, units), levels
  with shapes, matrices, scales and translations, channels with labels, colours and
  windows, a role; plates with their wells and fields. Reads index like NumPy (integers,
  slices with steps, `...`; `image.read(z=3)` by axis name; `numpy.asarray(level)`) and
  fill a NumPy array the binding allocates, without Python's lock. A dataset builds each
  of its images once and keeps it, for `dataset[k]` and `plate.field(...)` alike (a CZI
  image's metadata takes 7 ms to parse; asked for again it costs 0.2 µs). One abi3 wheel per
  platform for Python 3.11 and later. Tests on stores and files they write
  (`python/tests`), and `python/tests/parity.py`, which compares every image of the paths
  given with micro-reader's Python (files) and ome-zarr-pyramid's Python (stores).
- CI: the binding's fmt, clippy and one-dyna check, and its wheel built and tested on
  Linux, macOS and Windows with Python 3.11 and 3.14.
- `Image::storage(level)` and `model::Storage` (Workplan MG5): how an OME-Zarr level is
  stored, as the store keeps it: its Zarr format, its chunk grid (the shard when it is
  sharded), the inner chunk when it is sharded, and the array's metadata as stored (its
  codecs or compressor included). A file's levels have none. In the binding,
  `Level.storage` gives `zarr_format`, `chunks` (the chunk read and written, the inner
  one when sharded), `shards` (or `None`) and `metadata` (a dict), as zarr-python names
  them, so eubi's Inspect page shows chunks, shards and compression without zarr-python.
- **Releases to PyPI** (`publish.yml`): publishing a GitHub release tagged with the
  binding's version (`v0.0.1`) runs the full tests and uploads microgate-rs' wheels and
  sdist through trusted publishing. `build-wheels.yml` builds one abi3 wheel for each of
  Linux x86_64 and aarch64, macOS arm64 and x86_64 and Windows x64, with libjpeg-turbo's
  SIMD (a wheel without it fails), and imports each on its platform; the Python tests
  now run on these wheels. The wheels carry `THIRD_PARTY_LICENSES.txt` (201 crates and
  the C libraries c-blosc, libdeflate, zlib, LZ4, OpenJPEG, Snappy, zstd, libjpeg-turbo
  and jxrlib), written by `scripts/third_party_licenses.py`; CI checks it is current.
  The binding's copy of the licence moved to `python/licenses/microgate/LICENSE`:
  as `python/LICENSE`, the sdist put it at its root beside the repository's own, and
  maturin refused to build the sdist. The Rust crate stays unpublished (pinned by git
  commit).
- `open_dataset` opens a zip whose store is the one folder inside it (`X.ome.zarr/` in
  `X.ome.zarr.zip`, as zipping a store's folder makes it), not only a zip whose root is
  the store. Files beside that folder at the zip's root are ignored.
- **Metadata edits** (Workplan MG2): `microgate::edit(path, &Edit)` edits a stored
  OME-Zarr's metadata in place, an image in a local folder or every field of a plate
  there, by ome-zarr-pyramid's rules (its crate's `edit` module, which ozp's CI compares
  with its Python `IO().update_metadata` on NGFF 0.4, 0.5 and 0.6 images and plates):
  pixel sizes (coarser levels keep their factor, and their translations move with it),
  units (a unit on the channel axis removed), channels by index or label (colours
  stored as `RRGGBB`, windows merged, a field given as null removed), display windows
  (kept, the data type's range, removed, or measured from the pixels: `Data`, each
  channel's minimum and maximum on level 0; `Auto`, its 0.1 and 99.9 percentiles on the
  coarsest level as NumPy computes them) and the OME-XML beside the image (its sizes
  refreshed, or a document written). A zip is refused; a refused edit writes nothing
  for that image. `Edit`, `Edited`, `ChannelKey`, `Windows` and `OmeXml` are
  re-exported. The ozp pin moves to the merge of ozp's PR #27 (5e442f5), which adds
  the edits.
- In the binding (microgate-rs 0.0.2): `microgate_rs.edit(path, *, scales, units,
  channels, windows, ome_xml)` with the arguments ome-zarr-pyramid's Python
  `update_metadata` takes (a channel's key an int index or a str label). It returns the
  notes to report, releases Python's lock while it works, and raises `ValueError` for a
  refused edit, `TypeError` for a value metadata cannot hold.
