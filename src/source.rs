//! micro-reader's images as dyna-zarr sources: one level of one image read through
//! dyna-zarr's arrays and views (slices, transposes, resampling, the engine), with
//! micro-reader decoding the pixels.

use std::sync::Arc;

use dyna_zarr_arrays::{region, DType as ArrayDType, Out, ReadError, Source, SourceRef};
use micro_reader::{DType, Error, ErrorKind, File, Result};

/// One level of one image of a micro-reader [`File`], as a dyna-zarr [`Source`].
///
/// Its axes are the image's (`tczyx`, RGB samples folded into `c`), its shape is the
/// level's real shape (levels do not halve exactly), and its element type is the
/// image's. A read decodes straight into the destination when the destination region is
/// one block of it (a plain read, or a view that keeps the layout), and otherwise decodes
/// into a buffer and copies it in.
///
/// Reads use the file's reader's threads (micro-reader's `Reader::with_threads`), not
/// the `threads` dyna passes to a read.
///
/// Its [`cost`](Source::cost) is an estimate, not the checked bound dyna's own sources
/// give: micro-reader does not report the memory its decoders hold, so it counts the
/// buffer a read may decode into and one decoded tile (one plane when the level stores
/// no tiles).
pub struct ImageSource {
    file: Arc<File>,
    image: usize,
    level: usize,
    shape: Vec<u64>,
    dtype: ArrayDType,
    grid: Option<Vec<u64>>,
}

impl ImageSource {
    /// Level `level` (0: full resolution) of image `image` of `file`.
    pub fn new(file: Arc<File>, image: usize, level: usize) -> Result<Self> {
        let info = file.images().get(image).ok_or_else(|| {
            Error::new(
                ErrorKind::Argument,
                format!(
                    "image {image} of a file with {} images",
                    file.images().len()
                ),
            )
        })?;
        let lv = info.levels.get(level).ok_or_else(|| {
            Error::new(
                ErrorKind::Argument,
                format!(
                    "level {level} of image {image}, which has {} levels",
                    info.levels.len()
                ),
            )
        })?;
        let dtype = array_dtype(info.dtype)?;
        let shape: Vec<u64> = lv.shape.iter().map(|&n| n as u64).collect();
        // the stored tiles along y and x, one plane deep: the natural read size
        let grid = match lv.tile {
            (0, _) | (_, 0) => None,
            (ty, tx) if shape.len() >= 2 => {
                let mut g = vec![1u64; shape.len()];
                let n = g.len();
                g[n - 2] = (ty as u64).min(shape[n - 2]).max(1);
                g[n - 1] = (tx as u64).min(shape[n - 1]).max(1);
                Some(g)
            }
            _ => None,
        };
        Ok(Self {
            file,
            image,
            level,
            shape,
            dtype,
            grid,
        })
    }

    /// The file it reads.
    pub fn file(&self) -> &Arc<File> {
        &self.file
    }

    /// The image's index in the file.
    pub fn image(&self) -> usize {
        self.image
    }

    /// The level (0: full resolution).
    pub fn level(&self) -> usize {
        self.level
    }
}

/// Every level of image `image` of `file` as dyna-zarr sources, full resolution first.
pub fn levels(file: &Arc<File>, image: usize) -> Result<Vec<SourceRef>> {
    let n = file
        .images()
        .get(image)
        .map(|i| i.levels.len())
        .ok_or_else(|| {
            Error::new(
                ErrorKind::Argument,
                format!(
                    "image {image} of a file with {} images",
                    file.images().len()
                ),
            )
        })?;
    (0..n)
        .map(|level| Ok(Arc::new(ImageSource::new(file.clone(), image, level)?) as SourceRef))
        .collect()
}

/// dyna-zarr's element type for micro-reader's.
pub fn array_dtype(dtype: DType) -> Result<ArrayDType> {
    Ok(match dtype {
        DType::Bool => ArrayDType::Bool,
        DType::I8 => ArrayDType::Int8,
        DType::I16 => ArrayDType::Int16,
        DType::I32 => ArrayDType::Int32,
        DType::I64 => ArrayDType::Int64,
        DType::U8 => ArrayDType::UInt8,
        DType::U16 => ArrayDType::UInt16,
        DType::U32 => ArrayDType::UInt32,
        DType::U64 => ArrayDType::UInt64,
        DType::F16 => ArrayDType::Float16,
        DType::F32 => ArrayDType::Float32,
        DType::F64 => ArrayDType::Float64,
        DType::C64 => ArrayDType::Complex64,
        DType::C128 => ArrayDType::Complex128,
    })
}

fn read_error(e: Error) -> ReadError {
    ReadError::new(e.message)
}

impl Source for ImageSource {
    fn shape(&self) -> &[u64] {
        &self.shape
    }

    fn dtype(&self) -> ArrayDType {
        self.dtype
    }

    fn grid(&self) -> Option<Vec<u64>> {
        self.grid.clone()
    }

    fn read_into(
        &self,
        start: &[u64],
        stop: &[u64],
        out: &Out,
        _threads: usize,
    ) -> std::result::Result<(), ReadError> {
        let r = region(&self.shape, start, stop)?;
        if out.dtype() != self.dtype {
            return Err(ReadError::new(format!(
                "reading {} into a {} destination",
                self.dtype.name(),
                out.dtype().name()
            )));
        }
        if r.contains(&0) {
            return Ok(());
        }
        let pairs: Vec<(usize, usize)> = start
            .iter()
            .zip(stop)
            .map(|(&a, &b)| (a as usize, b as usize))
            .collect();
        // SAFETY: this read owns its region of the destination (Source::read_into's
        // contract), and only this thread writes it.
        if let Some(block) = unsafe { out.contiguous_mut(&r)? } {
            return self
                .file
                .read(self.image, self.level, &pairs, block)
                .map_err(read_error);
        }
        let mut buf = vec![0u8; r.iter().product::<u64>() as usize * self.dtype.size()];
        self.file
            .read(self.image, self.level, &pairs, &mut buf)
            .map_err(read_error)?;
        // SAFETY: as above
        unsafe { out.write(&r, &buf) }
    }

    fn cost(
        &self,
        start: &[u64],
        stop: &[u64],
        _threads: usize,
    ) -> std::result::Result<u64, ReadError> {
        let r = region(&self.shape, start, stop)?;
        let item = self.dtype.size() as u64;
        // the buffer a read decodes into when its destination region is not one block
        let buffer = r.iter().product::<u64>() * item;
        // one decoded tile, or one plane when the level stores no tiles
        let n = self.shape.len();
        let tile = match &self.grid {
            Some(g) => g[n - 2] * g[n - 1],
            None if n >= 2 => self.shape[n - 2] * self.shape[n - 1],
            None => 1,
        } * item;
        Ok(buffer + tile)
    }
}
