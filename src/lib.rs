//! microgate: one gate to microscopy data in Rust.
//!
//! microgate joins three libraries and adds no reader of its own:
//!
//! - [micro-reader](https://github.com/bugraoezdemir/micro-reader) reads the microscopes'
//!   own formats (CZI, ND2, LIF, OME-TIFF, the slide scanners, the HCS plates and more);
//! - [ome-zarr-pyramid](https://github.com/Euro-BioImaging/ome_zarr_pyramid) reads and
//!   writes OME-Zarr (joining in a later release);
//! - [dyna-zarr](https://github.com/bugraoezdemir/dyna_zarr) holds the arrays and the
//!   engine that reads, transforms and writes them.
//!
//! Programs such as micro-glancer depend on microgate alone, never on the three
//! libraries directly, so one set of versions travels together.
//!
//! ```no_run
//! let file = microgate::open("scan.czi")?;
//! for (i, image) in file.images().iter().enumerate() {
//!     println!("{i}: {} {} {:?}", image.name, image.axes, image.levels[0].shape);
//! }
//! # Ok::<(), microgate::Error>(())
//! ```
//!
//! What this release does: [`open`] opens every format micro-reader reads, through
//! micro-reader's reader crate, and refuses an OME-Zarr store with a message that says
//! how to read it today. [`ImageSource`] gives one level of an opened image as a
//! dyna-zarr [`Source`](arrays::Source), so dyna's views and engine read it, and
//! [`levels`] gives every level of an image that way. OME-Zarr and writing follow.
//!
//! ```no_run
//! use std::sync::Arc;
//! use microgate::arrays;
//!
//! let file = Arc::new(microgate::open("scan.czi")?);
//! let src = microgate::ImageSource::new(file, 0, 0)?;
//! let stop: Vec<u64> = arrays::Source::shape(&src).to_vec();
//! let bytes = arrays::read(&src, &vec![0; stop.len()], &stop, 4).unwrap();
//! # Ok::<(), microgate::Error>(())
//! ```

use std::path::Path;

mod source;

pub use source::{array_dtype, levels, ImageSource};

/// dyna-zarr's arrays crate, as microgate pins it.
pub use dyna_zarr_arrays as arrays;
/// micro-reader's reader crate, as microgate pins it.
pub use micro_reader as reader;

pub use micro_reader::{DType, Error, ErrorKind, File, ImageInfo, LevelInfo, Reader, Result};

/// The gate: opens files with one [`Reader`], so the files it opens share that reader's
/// cache of decoded data and its thread count.
#[derive(Clone, Default)]
pub struct Gate {
    reader: Reader,
}

impl Gate {
    /// A gate over `reader` (its cache limits and threads).
    pub fn new(reader: Reader) -> Self {
        Self { reader }
    }

    /// The reader this gate opens files with.
    pub fn reader(&self) -> &Reader {
        &self.reader
    }

    /// Open `path`: a file, or a folder micro-reader reads as one dataset.
    ///
    /// An OME-Zarr store is refused for now (an [`ErrorKind::Unsupported`] error that
    /// names ome-zarr-pyramid); microgate opens OME-Zarr in a later release.
    pub fn open(&self, path: impl AsRef<Path>) -> Result<File> {
        let path = path.as_ref();
        if is_ome_zarr(path) {
            return Err(Error::new(
                ErrorKind::Unsupported,
                format!(
                    "{} is an OME-Zarr store: microgate does not open OME-Zarr yet; \
                     read it with ome-zarr-pyramid for now",
                    path.display()
                ),
            ));
        }
        self.reader.open(path)
    }
}

/// Open `path` with a default gate (a reader with micro-reader's default cache and every
/// CPU the process may use). See [`Gate::open`].
pub fn open(path: impl AsRef<Path>) -> Result<File> {
    Gate::default().open(path)
}

/// Whether `path` is an OME-Zarr store (a folder named `*.zarr`, or one holding
/// `zarr.json`, `.zattrs` or `.zgroup`), by micro-reader's own rule.
pub fn is_ome_zarr(path: &Path) -> bool {
    micro_reader::folders::is_zarr_store(path)
}
