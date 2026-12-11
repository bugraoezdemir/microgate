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
/// A read decodes on the `threads` dyna passes to it (micro-reader's
/// `File::read_with_threads`), not the file's reader's.
///
/// Its [`cost`](Source::cost) counts the buffer a read may decode into: micro-reader's
/// own decoding memory and cache are bounded by micro-reader's limits, which a
/// [`Gate::with_budget`](crate::Gate::with_budget) books in its [`Shares`](crate::Shares)
/// (Workplan decision MG-2), not per read.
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
        threads: usize,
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
                .read_with_threads(self.image, self.level, &pairs, block, threads)
                .map_err(read_error);
        }
        let mut buf = vec![0u8; r.iter().product::<u64>() as usize * self.dtype.size()];
        self.file
            .read_with_threads(self.image, self.level, &pairs, &mut buf, threads)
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
        // the buffer a read decodes into when its destination region is not one block
        let r = region(&self.shape, start, stop)?;
        Ok(r.iter().product::<u64>() * self.dtype.size() as u64)
    }

    /// Every `step`-th element from `phase` on, read by micro-reader's stepped reads
    /// (`File::read_stepped`): only the read units (rows, strips, tiles) that hold kept
    /// elements are decoded, so a strided overview of a large image reads a fraction of
    /// it (dyna's `sliced` and `stride` take it).
    fn stepped(&self, phase: &[u64], step: &[u64]) -> Option<SourceRef> {
        if phase.len() != self.shape.len() || step.len() != self.shape.len() || step.contains(&0) {
            return None;
        }
        let shape = self
            .shape
            .iter()
            .zip(phase.iter().zip(step))
            .map(|(&n, (&p, &s))| n.saturating_sub(p).div_ceil(s))
            .collect();
        Some(Arc::new(SteppedImage {
            file: self.file.clone(),
            image: self.image,
            level: self.level,
            phase: phase.to_vec(),
            step: step.to_vec(),
            shape,
            dtype: self.dtype,
        }))
    }
}

/// An [`ImageSource`]'s every `step`-th element from `phase` on (see
/// [`Source::stepped`]): element `i` is the image's `phase + i * step`, per axis.
struct SteppedImage {
    file: Arc<File>,
    image: usize,
    level: usize,
    phase: Vec<u64>,
    step: Vec<u64>,
    shape: Vec<u64>,
    dtype: ArrayDType,
}

impl Source for SteppedImage {
    fn shape(&self) -> &[u64] {
        &self.shape
    }

    fn dtype(&self) -> ArrayDType {
        self.dtype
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
        // the image's span of each axis, from the first kept element to just past the last
        let spans: Vec<(usize, usize)> = (0..r.len())
            .map(|i| {
                let first = self.phase[i] + start[i] * self.step[i];
                let last = self.phase[i] + (stop[i] - 1) * self.step[i];
                (first as usize, last as usize + 1)
            })
            .collect();
        let steps: Vec<usize> = self.step.iter().map(|&s| s as usize).collect();
        // SAFETY: this read owns its region of the destination (Source::read_into's
        // contract), and only this thread writes it.
        if let Some(block) = unsafe { out.contiguous_mut(&r)? } {
            return self
                .file
                .read_stepped(self.image, self.level, &spans, &steps, block)
                .map(|_| ())
                .map_err(read_error);
        }
        let mut buf = vec![0u8; r.iter().product::<u64>() as usize * self.dtype.size()];
        self.file
            .read_stepped(self.image, self.level, &spans, &steps, &mut buf)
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
        // the output buffer and one piece of a stepped read at most
        let r = region(&self.shape, start, stop)?;
        Ok(r.iter().product::<u64>() * self.dtype.size() as u64
            + micro_reader::stepped::STEPPED_READ_BYTES as u64)
    }
}
