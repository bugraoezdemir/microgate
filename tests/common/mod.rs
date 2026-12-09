//! Files the tests write themselves, so CI needs no sample data.

use std::path::{Path, PathBuf};

/// A fresh folder for one test under the system's temporary folder.
pub fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("microgate-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A baseline little-endian TIFF: one uint16 plane of `width` x `height`, uncompressed,
/// one strip.
pub fn write_tiff(path: &Path, width: u16, height: u16, pixels: &[u16]) {
    write(path, width, height, pixels, false);
}

/// As [`write_tiff`], its one strip PackBits-compressed: micro-reader then declares the
/// strip as the image's read unit (an uncompressed plane declares none).
#[allow(dead_code)] // not every test program uses it
pub fn write_tiff_packbits(path: &Path, width: u16, height: u16, pixels: &[u16]) {
    write(path, width, height, pixels, true);
}

/// PackBits as literal runs only (a header byte n - 1, then n bytes, n <= 128).
fn packbits(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for run in data.chunks(128) {
        out.push((run.len() - 1) as u8);
        out.extend_from_slice(run);
    }
    out
}

fn write(path: &Path, width: u16, height: u16, pixels: &[u16], compress: bool) {
    assert_eq!(pixels.len(), width as usize * height as usize);
    let raw: Vec<u8> = pixels.iter().flat_map(|p| p.to_le_bytes()).collect();
    let data = if compress { packbits(&raw) } else { raw };
    let entries: [(u16, u16, u32, u32); 9] = {
        let data_offset = 8 + 2 + 9 * 12 + 4;
        [
            (256, 3, 1, width as u32),                     // ImageWidth
            (257, 3, 1, height as u32),                    // ImageLength
            (258, 3, 1, 16),                               // BitsPerSample
            (259, 3, 1, if compress { 32773 } else { 1 }), // Compression: PackBits or none
            (262, 3, 1, 1),                 // PhotometricInterpretation: black is zero
            (273, 4, 1, data_offset),       // StripOffsets
            (277, 3, 1, 1),                 // SamplesPerPixel
            (278, 3, 1, height as u32),     // RowsPerStrip
            (279, 4, 1, data.len() as u32), // StripByteCounts
        ]
    };
    let mut b = Vec::new();
    b.extend_from_slice(b"II");
    b.extend_from_slice(&42u16.to_le_bytes());
    b.extend_from_slice(&8u32.to_le_bytes());
    b.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (tag, kind, count, value) in entries {
        b.extend_from_slice(&tag.to_le_bytes());
        b.extend_from_slice(&kind.to_le_bytes());
        b.extend_from_slice(&count.to_le_bytes());
        if kind == 3 {
            b.extend_from_slice(&(value as u16).to_le_bytes());
            b.extend_from_slice(&[0, 0]);
        } else {
            b.extend_from_slice(&value.to_le_bytes());
        }
    }
    b.extend_from_slice(&0u32.to_le_bytes()); // no next IFD
    b.extend_from_slice(&data);
    std::fs::write(path, b).unwrap();
}
