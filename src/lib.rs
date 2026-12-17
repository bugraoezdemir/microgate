//! microgate: one gate to microscopy data in Rust.
//!
//! microgate joins three libraries and adds no reader of its own:
//!
//! - [micro-reader](https://github.com/bugraoezdemir/micro-reader) reads the microscopes'
//!   own formats (CZI, ND2, LIF, OME-TIFF, the slide scanners, the HCS plates and more);
//! - [ome-zarr-pyramid](https://github.com/Euro-BioImaging/ome_zarr_pyramid) reads and
//!   writes OME-Zarr (re-exported as [`ozp`]; [`open`] takes OME-Zarr in a later release);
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
//! [`levels`] gives every level of an image that way. [`edit`] edits a stored OME-Zarr's
//! metadata in place. Writing whole images follows.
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
use std::sync::Arc;

mod budget;
pub mod model;
mod source;

pub use budget::{largest_unit, Shares};
pub use source::{array_dtype, levels, ImageSource};

/// dyna-zarr's arrays crate, as microgate pins it.
pub use dyna_zarr_arrays as arrays;
/// dyna-zarr's transforms crate (coordinate systems and their edges), as microgate pins it.
pub use dyna_zarr_transforms as transforms;
/// micro-reader's reader crate, as microgate pins it.
pub use micro_reader as reader;
/// ome-zarr-pyramid's crate (OME-Zarr images, levels and their matrices), as microgate
/// pins it: on the same dyna-zarr as [`arrays`], so its levels are the same Source type.
pub use ome_zarr_pyramid as ozp;

pub use micro_reader::{
    DType, Error, ErrorKind, File, ImageInfo, LevelInfo, OpenOptions, Reader, Result,
};
/// An edit of a stored OME-Zarr's metadata, for [`edit`]: ome-zarr-pyramid's own types,
/// so its rules (the same results as its Python `IO().update_metadata`) are the ones used.
pub use ome_zarr_pyramid::edit::{ChannelKey, Edit, Edited, OmeXml, Windows};

/// The gate: opens files with one [`Reader`], so the files it opens share that reader's
/// cache of decoded data and its thread count.
#[derive(Clone, Default)]
pub struct Gate {
    reader: Reader,
    budget: Option<Arc<budget::Budget>>,
}

impl Gate {
    /// A gate over `reader` (its cache limits and threads), with no budget of its own:
    /// micro-reader's decoding keeps its own limit (a quarter of the memory unless set).
    pub fn new(reader: Reader) -> Self {
        Self {
            reader,
            budget: None,
        }
    }

    /// A gate whose reading may hold `bytes` in all, reading on `threads` threads
    /// (Workplan decision MG-2 = a): micro-reader's decoding gets what the files' read
    /// units need, a margin stays free for dyna's view buffers, and micro-reader's cache
    /// gets the rest ([`Shares::of`]). Each file the gate opens may raise the decoding
    /// share, if its read unit is the largest so far; a file that declares no read unit
    /// counts as 16 MB, the unit assumed before any file is opened. A writer takes its
    /// share when it starts (a later release).
    ///
    /// The shares are micro-reader's limits for the whole process (its decoding limit and
    /// the cache of its process engine, which this gate reads through), as eubi-bridge
    /// sets them: use one gate with a budget per process. The memory a caller reads into
    /// is not counted.
    pub fn with_budget(bytes: usize, threads: usize) -> Self {
        Self {
            reader: Reader::with_engine(micro_reader::settings::engine(), threads),
            budget: Some(Arc::new(budget::Budget::new(bytes, threads))),
        }
    }

    /// Keep up to `bytes` of this gate's budget for what a viewer keeps of what it read
    /// (micro-glancer's every-8th-pixel planes of a plate's fields), taken from
    /// micro-reader's cache share, so reading and keeping stay within the budget
    /// together (Bugra, 2026-12-16). Returns the bytes granted: the cache gives what it
    /// has, and a later file whose read unit raises the decoding share can lower it (read
    /// [`Gate::shares`] again). A new call replaces the earlier one; 0 gives it back. A
    /// gate without a budget grants `bytes`: nothing bounds it here.
    pub fn keep(&self, bytes: usize) -> usize {
        match &self.budget {
            Some(b) => b.keep(bytes),
            None => bytes,
        }
    }

    /// How this gate's budget is shared out now; None for a gate without a budget.
    pub fn shares(&self) -> Option<Shares> {
        self.budget.as_ref().map(|b| b.shares())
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
        self.open_with(path, OpenOptions::default())
    }

    /// [`Gate::open`] with micro-reader's open options: a tiled scene as one stitched
    /// image (`mosaic`), a plate's file alone, every resolution level as an image, ...
    /// ([`OpenOptions`], micro-reader's Python defaults when left at their default).
    pub fn open_with(&self, path: impl AsRef<Path>, options: OpenOptions) -> Result<File> {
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
        let file = self.reader.open_with(path, options)?;
        if let Some(b) = &self.budget {
            b.saw(&file)?;
        }
        Ok(file)
    }

    /// Open whatever `path` holds as microgate's model ([`model::Dataset`]): an NGFF
    /// plate, an OME-Zarr well or collection, an OME-Zarr image (a folder, or a `.zip` /
    /// `.ozx`), or a file in one of the microscopes' own formats (opened with `options`,
    /// which only files use). The images open when asked for ([`model::Dataset::image`]).
    pub fn open_dataset(
        &self,
        path: impl AsRef<Path>,
        options: OpenOptions,
    ) -> Result<model::Dataset> {
        let path = path.as_ref();
        if model::is_original(path) {
            let file = Arc::new(self.open_with(path, options)?);
            let plates = model::Plate::of_file(&file);
            return Ok(model::Dataset::File { file, plates });
        }
        if !path.exists() && !path.ancestors().any(|a| a.is_file()) {
            return Err(Error::new(
                ErrorKind::NotFound,
                format!("{}: no such file or folder", path.display()),
            ));
        }
        let location = zip_root(ozp::Location::of(path));
        if let Some(plate) = model::Plate::read(&location) {
            return Ok(model::Dataset::Plate(plate));
        }
        if let Some(group) = model::Group::read(&location) {
            return Ok(model::Dataset::Group(group));
        }
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        model::Image::from_zarr(&location, "", &name, None).map(model::Dataset::Image)
    }
}

/// A zip's store where it is: the zip's root when that is a Zarr node, else the one top
/// folder that is (X.ome.zarr/ in X.ome.zarr.zip, as ome-zarr-pyramid's Python writes a
/// zipped store). Any other location as it is.
fn zip_root(location: ozp::Location) -> ozp::Location {
    use zarrs::storage::{ListableStorageTraits, StorePrefix};
    let ozp::Location::Zip { zip, inner } = &location else {
        return location;
    };
    if !inner.is_empty() || location.attributes().is_ok() {
        return location;
    }
    let tops = (|| {
        let dir = zip.parent().filter(|p| !p.as_os_str().is_empty())?;
        let store = zarrs::filesystem::FilesystemStore::new(dir).ok()?;
        let key = zarrs::storage::StoreKey::new(zip.file_name()?.to_str()?).ok()?;
        let adapter = zarrs_zip::ZipStorageAdapter::new(Arc::new(store), key).ok()?;
        adapter.list_dir(&StorePrefix::root()).ok()
    })();
    let Some(tops) = tops else {
        return location;
    };
    match tops.prefixes().as_slice() {
        [one] => {
            let candidate = ozp::Location::Zip {
                zip: zip.clone(),
                inner: one.as_str().trim_end_matches('/').to_string(),
            };
            if candidate.attributes().is_ok() {
                candidate
            } else {
                location
            }
        }
        _ => location,
    }
}

/// Open `path` with a default gate (a reader with micro-reader's default cache and every
/// CPU the process may use). See [`Gate::open`].
pub fn open(path: impl AsRef<Path>) -> Result<File> {
    Gate::default().open(path)
}

/// Open whatever `path` holds with a default gate. See [`Gate::open_dataset`].
pub fn open_dataset(path: impl AsRef<Path>) -> Result<model::Dataset> {
    Gate::default().open_dataset(path, OpenOptions::default())
}

/// Edit the metadata of the OME-Zarr at `path` in place: an image in a local folder, or
/// every field of a plate there (in the plate's order of wells and each well's order of
/// fields, stopping at the first that fails). The pixels are never touched. The rules are
/// ome-zarr-pyramid's (`ozp::edit`): pixel sizes (coarser levels and their translations
/// follow), units, channels, display windows (kept, the data type's range, removed, or
/// measured from the pixels) and the OME-XML beside the image. A zip cannot be edited in
/// place and is refused, as an NGFF RFC 8 store is. Returns what each image's edit did.
/// A refused edit is an [`ErrorKind::Argument`] error.
pub fn edit(path: impl AsRef<Path>, edit: &Edit) -> Result<Vec<Edited>> {
    let path = path.as_ref();
    if !path.exists() && !path.ancestors().any(|a| a.is_file()) {
        return Err(Error::new(
            ErrorKind::NotFound,
            format!("{}: no such file or folder", path.display()),
        ));
    }
    ozp::edit::edit_store(&ozp::Location::of(path), edit)
        .map_err(|e| Error::new(ErrorKind::Argument, e.message))
}

/// Whether `path` is an OME-Zarr store (a folder named `*.zarr`, or one holding
/// `zarr.json`, `.zattrs` or `.zgroup`), by micro-reader's own rule.
pub fn is_ome_zarr(path: &Path) -> bool {
    micro_reader::folders::is_zarr_store(path)
}
