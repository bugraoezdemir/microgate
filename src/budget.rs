//! One memory budget for reading (Workplan decision MG-2 = a): micro-reader's decoding
//! gets what the files' read units need, a margin stays free for dyna's view buffers, and
//! micro-reader's cache gets the rest, so a viewer that pans and zooms finds its tiles
//! again. A writer (a later release) takes its share when it starts.

use std::sync::Mutex;

use micro_reader::{memory, present, settings, File, Result};

/// Blocks larger than this are streamed by rows where their codec allows, so a decoding
/// thread holds at most this much of one (micro-reader's stream threshold; eubi's
/// `STREAM_MB`). Also the unit assumed before a file says its own.
pub const STREAM_BYTES: usize = 16 << 20;
/// The margin left free for dyna's view buffers: an eighth of the budget, at most this.
pub const MAX_MARGIN: usize = 256 << 20;

/// How a gate's budget is shared out, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shares {
    /// micro-reader's decoding limit (`micro_reader::memory::set_limit`): the blocks
    /// decoded at once never hold more
    pub decode: usize,
    /// what micro-reader's decoded-block cache may keep (`settings::set_cache_limit`)
    pub cache: usize,
    /// left free for the buffers of dyna's views (a slice, a downsample, a filter)
    pub margin: usize,
    /// kept by a viewer of what it read (micro-glancer's every-8th-pixel planes of a
    /// plate's fields), taken from the cache's share; 0 unless asked for ([`Gate::keep`])
    ///
    /// [`Gate::keep`]: crate::Gate::keep
    pub kept: usize,
}

impl Shares {
    /// The shares of `total` bytes for reading on `threads` threads, when the largest read
    /// unit is `unit` bytes (None: not known yet, or no file declares one).
    ///
    /// Decoding gets `max(threads x min(unit, 16 MB), unit, micro-reader's floor)`: each
    /// thread decodes one unit at once, larger units are streamed where their codec
    /// allows, and a unit that cannot be streamed is never refused. More would not make
    /// decoding faster. The margin is an eighth of the budget, at most 256 MB. The cache
    /// gets the rest (none when decoding and the margin take it all).
    pub fn of(total: usize, threads: usize, unit: Option<usize>) -> Self {
        let unit = unit.unwrap_or(STREAM_BYTES);
        let decode = (threads.max(1) * unit.min(STREAM_BYTES))
            .max(unit)
            .max(memory::minimum_limit());
        let margin = (total / 8).min(MAX_MARGIN);
        let cache = total.saturating_sub(decode + margin);
        Self {
            decode,
            cache,
            margin,
            kept: 0,
        }
    }

    /// These shares with up to `wanted` bytes moved from the cache to what a viewer
    /// keeps: the cache gives what it has, so the shares never add up to more than the
    /// budget.
    pub fn keeping(self, wanted: usize) -> Self {
        let kept = wanted.min(self.cache);
        Self {
            cache: self.cache - kept,
            kept,
            ..self
        }
    }

    /// Hand the shares to micro-reader: its decoding limit and its cache, both for the
    /// whole process.
    pub(crate) fn apply(&self) {
        memory::set_limit(Some(self.decode));
        settings::set_cache_limit(Some(self.cache));
    }
}

/// A gate's budget: its total, its threads and the largest read unit of the files it has
/// opened.
#[derive(Debug)]
pub(crate) struct Budget {
    total: usize,
    threads: usize,
    unit: Mutex<Option<usize>>,
    /// what a viewer asked to keep ([`Shares::keeping`])
    kept: Mutex<usize>,
}

impl Budget {
    pub(crate) fn new(total: usize, threads: usize) -> Self {
        let b = Self {
            total,
            threads: threads.max(1),
            unit: Mutex::new(None),
            kept: Mutex::new(0),
        };
        b.shares().apply();
        b
    }

    pub(crate) fn shares(&self) -> Shares {
        Shares::of(
            self.total,
            self.threads,
            *self.unit.lock().unwrap_or_else(|p| p.into_inner()),
        )
        .keeping(*self.kept.lock().unwrap_or_else(|p| p.into_inner()))
    }

    /// Ask to keep `bytes` of the cache's share (see [`Shares::keeping`]); the budget
    /// is shared out again. Returns what is granted now.
    pub(crate) fn keep(&self, bytes: usize) -> usize {
        *self.kept.lock().unwrap_or_else(|p| p.into_inner()) = bytes;
        let shares = self.shares();
        shares.apply();
        shares.kept
    }

    /// Count `file`'s largest read unit, and share the budget out again if it is the
    /// largest so far. A file that declares no read unit counts as [`STREAM_BYTES`]: it
    /// still decodes blocks, up to the stream threshold each (an InCell or MetaXpress
    /// TIFF reserves that much per read), so it must not keep the share of a smaller
    /// unit another file declared before it. Leaving it out let a DICOM's 1 MB unit hold
    /// micro-reader's decoding limit at its 64 MB floor while the plate opened next
    /// needed 20 MB per thread (2026-12-14).
    pub(crate) fn saw(&self, file: &File) -> Result<()> {
        let unit = largest_unit(file)?.unwrap_or(STREAM_BYTES);
        let mut largest = self.unit.lock().unwrap_or_else(|p| p.into_inner());
        if largest.is_some_and(|u| u >= unit) {
            return Ok(());
        }
        *largest = Some(unit);
        drop(largest);
        self.shares().apply();
        Ok(())
    }
}

/// The largest read unit of `file` in bytes, over its images and levels (micro-reader's
/// `read_unit`, what eubi plans with): None when no image declares one.
pub fn largest_unit(file: &File) -> Result<Option<usize>> {
    let mut largest: Option<usize> = None;
    for (k, info) in file.images().iter().enumerate() {
        let view = file.view(k, &present::Presentation::default())?;
        for unit in file.view_units(k, &view)?.into_iter().flatten() {
            let bytes = unit.iter().product::<usize>() * info.dtype.itemsize();
            largest = Some(largest.map_or(bytes, |l| l.max(bytes)));
        }
    }
    Ok(largest)
}
