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
- `Gate::with_budget(bytes, threads)`: one memory budget for reading (Workplan decision
  MG-2). micro-reader's decoding gets what the files' read units need
  (`max(threads x min(unit, 16 MB), unit, micro-reader's floor)`), a margin of an eighth
  (at most 256 MB) stays free for dyna's view buffers, and micro-reader's cache gets the
  rest. Each opened file may raise the decoding share. `Gate::shares` shows the split,
  `Shares::of` computes it, `largest_unit` gives a file's largest read unit. The limits
  are micro-reader's for the whole process: one gate with a budget per process.
- `ImageSource`'s cost counts only the buffer a read decodes into; micro-reader's own
  memory is booked in a gate's budget.
- `Source::stepped` on `ImageSource`: a stepped view of an image (every n-th pixel, as
  dyna's `sliced` asks for) reads through micro-reader's `File::read_stepped`, which
  decodes only the read units that hold kept positions, instead of reading the whole
  region and dropping the rest. Its cost is the region read plus one piece of a stepped
  read (`micro_reader::stepped::STEPPED_READ_BYTES`).
- micro-reader pinned at 194acd6 (its main after 0.7.0, with `Reader::open_format` and
  `File::read_with_threads`).
- dyna-zarr pinned at 0092730 (its main with the public `Out::write` and
  `Out::contiguous_mut`).
- Re-exports micro-reader's reader crate (`microgate::reader`) and dyna-zarr's arrays
  crate (`microgate::arrays`) at the commits microgate pins.
- Re-exports ome-zarr-pyramid's crate (`microgate::ozp`, pinned at 5f1ccdd, its crate on
  the same dyna-zarr) and dyna-zarr's transforms crate (`microgate::transforms`), so
  micro-glancer depends on microgate alone and one set of pins travels together.
- CI: fmt, clippy, cargo test on Linux, macOS and Windows, and a check that only one
  copy of each dyna-zarr crate is built.
