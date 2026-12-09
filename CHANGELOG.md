# Changelog

## 0.0.1 (unreleased)

- `microgate::open` and `Gate::open`: open every format micro-reader reads, through
  micro-reader's reader crate (micro-reader 0.7.0). Files opened through one `Gate` share
  its reader's cache and threads.
- An OME-Zarr store is refused with an `Unsupported` error that names ome-zarr-pyramid;
  `microgate::is_ome_zarr` tells one apart.
- Re-exports micro-reader's reader crate (`microgate::reader`) and dyna-zarr's arrays
  crate (`microgate::arrays`) at the commits microgate pins.
- CI: fmt, clippy, cargo test on Linux, macOS and Windows, and a check that only one
  copy of each dyna-zarr crate is built.
