//! A file through microgate, for micro-reader's comparison tool (micro-reader's
//! `tools/reader_parity.py`, with `READER_PARITY_DUMP` set to this program): the same
//! protocol as micro-reader's own `reader/examples/dump.rs`, but every read goes
//! through microgate: a [`microgate::Gate`], an [`microgate::ImageSource`] per image
//! and level, and dyna-zarr's `arrays::read`.
//!
//! `dump <path> [--threads N] [--budget MB] [--padded]`, then commands on standard
//! input, one per line:
//!
//! - `list`: one JSON line per image (name, index, axes, samples, dtype, level shapes,
//!   unreadable), then `end`;
//! - `read <image> <level> <out file> <start> <stop> ...`: the region's bytes (C order
//!   over the axes) written to the out file, then `ok <milliseconds>`;
//! - `quit`: the program ends.
//!
//! `--threads N`: the threads each read passes to dyna (default: every CPU).
//! `--budget MB`: open through `Gate::with_budget` (micro-reader's decoding and cache
//! limits from the budget) instead of a default gate.
//! `--padded`: read into a destination one element larger along y and x, at an offset,
//! so the region is not one block of it: the read goes through a buffer and
//! `Out::write` instead of decoding in place.
//!
//! Opening answers `open` or `err <message>`; a failed command answers `err <message>`.

use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::sync::Arc;

use microgate::arrays::{self, Out, Source};
use microgate::{File, Gate, ImageSource};

fn json_str(s: &str) -> String {
    let mut out = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn list(file: &File) -> String {
    let mut out = String::new();
    for im in file.images() {
        let index: Vec<String> = im
            .index
            .iter()
            .map(|(k, v)| format!("[{},{v}]", json_str(k)))
            .collect();
        let levels: Vec<String> = im
            .levels
            .iter()
            .map(|l| {
                let dims: Vec<String> = l.shape.iter().map(|n| n.to_string()).collect();
                format!("[{}]", dims.join(","))
            })
            .collect();
        out.push_str(&format!(
            "{{\"name\":{},\"index\":[{}],\"axes\":{},\"samples\":{},\"dtype\":{},\"levels\":[{}],\"unreadable\":{}}}\n",
            json_str(&im.name),
            index.join(","),
            json_str(&im.axes),
            im.samples,
            json_str(im.dtype.name()),
            levels.join(","),
            im.unreadable.as_deref().map_or("null".into(), json_str)
        ));
    }
    out.push_str("end");
    out
}

struct Dump {
    file: Arc<File>,
    threads: usize,
    padded: bool,
    sources: HashMap<(usize, usize), Arc<ImageSource>>,
}

impl Dump {
    fn source(&mut self, image: usize, level: usize) -> Result<Arc<ImageSource>, String> {
        if let Some(s) = self.sources.get(&(image, level)) {
            return Ok(s.clone());
        }
        let s = Arc::new(ImageSource::new(self.file.clone(), image, level).map_err(|e| e.message)?);
        self.sources.insert((image, level), s.clone());
        Ok(s)
    }

    fn read(&mut self, words: &[&str]) -> Result<String, String> {
        let num = |s: &str| s.parse::<u64>().map_err(|e| format!("{s:?}: {e}"));
        if words.len() < 3 || !(words.len() - 3).is_multiple_of(2) {
            return Err("read <image> <level> <out file> <start> <stop> ...".into());
        }
        let (image, level, path) = (num(words[0])? as usize, num(words[1])? as usize, words[2]);
        let (mut start, mut stop) = (Vec::new(), Vec::new());
        for pair in words[3..].chunks(2) {
            start.push(num(pair[0])?);
            stop.push(num(pair[1])?);
        }
        let src = self.source(image, level)?;
        let t = std::time::Instant::now();
        let data = if self.padded {
            padded_read(src.as_ref(), &start, &stop, self.threads)?
        } else {
            arrays::read(src.as_ref(), &start, &stop, self.threads).map_err(|e| e.message)?
        };
        let ms = t.elapsed().as_secs_f64() * 1e3;
        std::fs::write(path, &data).map_err(|e| format!("{path}: {e}"))?;
        Ok(format!("ok {ms:.3}"))
    }
}

/// The region read into a destination one element larger along the last two axes, at
/// (1, 1) there, then cut out: the region is not one block of the destination, so the
/// source decodes into a buffer and copies it in with `Out::write`.
fn padded_read(
    src: &dyn Source,
    start: &[u64],
    stop: &[u64],
    threads: usize,
) -> Result<Vec<u8>, String> {
    let r: Vec<u64> = start.iter().zip(stop).map(|(a, b)| b - a).collect();
    let n = r.len();
    if n < 2 || r.contains(&0) {
        return arrays::read(src, start, stop, threads).map_err(|e| e.message);
    }
    let item = src.dtype().size();
    let mut shape = r.clone();
    shape[n - 2] += 1;
    shape[n - 1] += 1;
    let mut at = vec![0u64; n];
    at[n - 2] = 1;
    at[n - 1] = 1;
    let mut big = vec![0u8; shape.iter().product::<u64>() as usize * item];
    {
        let out = Out::new(&mut big, &shape, &at, src.dtype()).map_err(|e| e.message)?;
        src.read_into(start, stop, &out, threads)
            .map_err(|e| e.message)?;
    }
    // cut the region out, row by row (the rows along x are contiguous in both)
    let (ry, rx) = (r[n - 2] as usize, r[n - 1] as usize);
    let (sy, sx) = (shape[n - 2] as usize, shape[n - 1] as usize);
    let outer: usize = r[..n - 2].iter().product::<u64>() as usize;
    let mut data = Vec::with_capacity(outer * ry * rx * item);
    for o in 0..outer {
        for y in 0..ry {
            let from = ((o * sy + y + 1) * sx + 1) * item;
            data.extend_from_slice(&big[from..from + rx * item]);
        }
    }
    Ok(data)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first() else {
        eprintln!("usage: dump <path> [--threads N] [--budget MB] [--padded]");
        std::process::exit(2);
    };
    let value = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse::<usize>().ok())
    };
    let threads = value("--threads")
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    let gate = match value("--budget") {
        Some(mb) => Gate::with_budget(mb << 20, threads),
        None => Gate::default(),
    };
    let padded = args.iter().any(|a| a == "--padded");
    let stdout = std::io::stdout();
    let say = |line: String| {
        let mut out = stdout.lock();
        let _ = writeln!(out, "{line}");
        let _ = out.flush();
    };
    let file = match gate.open(path) {
        Ok(f) => Arc::new(f),
        Err(e) => {
            say(format!("err {}", e.message.replace('\n', " ")));
            return;
        }
    };
    say("open".into());
    let mut dump = Dump {
        file,
        threads,
        padded,
        sources: HashMap::new(),
    };
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let words: Vec<&str> = line.split_whitespace().collect();
        let answer = match words.first() {
            Some(&"list") => Ok(list(&dump.file)),
            Some(&"read") => dump.read(&words[1..]),
            Some(&"quit") => break,
            Some(other) => Err(format!("unknown command {other}")),
            None => continue,
        };
        say(match answer {
            Ok(a) => a,
            Err(e) => format!("err {}", e.replace('\n', " ")),
        });
    }
}
