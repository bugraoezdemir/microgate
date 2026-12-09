# Changelog

## 0.0.1 (unreleased)

- `microgate::open` and `Gate::open`: open every format micro-reader reads, through
  micro-reader's reader crate (micro-reader 0.7.0). Files opened through one `Gate` share
  its reader's cache and threads.
- An OME-Zarr store is refused with an `Unsupported` error that names ome-zarr-pyramid;
  `microgate::is_ome_zarr` tells one apart.
- `ImageSource`: one level of one image of an opened file as a dyna-zarr `Source`, so
  dyna's views and engine read it. A read decodes straight into the destination when its
  region is one block of it, and through a buffer otherwise. `microgate::levels` gives
  every level of an image; `microgate::array_dtype` maps micro-reader's element types to
  dyna's. Reads use the file's own threads; the memory cost is an estimate.
- dyna-zarr pinned at 0092730 (its main with the public `Out::write` and
  `Out::contiguous_mut`).
- Re-exports micro-reader's reader crate (`microgate::reader`) and dyna-zarr's arrays
  crate (`microgate::arrays`) at the commits microgate pins.
- CI: fmt, clippy, cargo test on Linux, macOS and Windows, and a check that only one
  copy of each dyna-zarr crate is built.
