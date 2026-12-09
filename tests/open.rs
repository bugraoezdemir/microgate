//! microgate::open on files written here, so CI needs no sample data.

use std::path::{Path, PathBuf};

/// A fresh folder for one test under the system's temporary folder.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("microgate-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A baseline little-endian TIFF: one uint16 plane of `width` x `height`, uncompressed,
/// one strip.
fn write_tiff(path: &Path, width: u16, height: u16, pixels: &[u16]) {
    assert_eq!(pixels.len(), width as usize * height as usize);
    let entries: [(u16, u16, u32, u32); 9] = {
        let data_offset = 8 + 2 + 9 * 12 + 4;
        let bytes = (pixels.len() * 2) as u32;
        [
            (256, 3, 1, width as u32),  // ImageWidth
            (257, 3, 1, height as u32), // ImageLength
            (258, 3, 1, 16),            // BitsPerSample
            (259, 3, 1, 1),             // Compression: none
            (262, 3, 1, 1),             // PhotometricInterpretation: black is zero
            (273, 4, 1, data_offset),   // StripOffsets
            (277, 3, 1, 1),             // SamplesPerPixel
            (278, 3, 1, height as u32), // RowsPerStrip
            (279, 4, 1, bytes),         // StripByteCounts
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
    for p in pixels {
        b.extend_from_slice(&p.to_le_bytes());
    }
    std::fs::write(path, b).unwrap();
}

#[test]
fn opens_a_tiff_and_reads_a_region() {
    let dir = scratch("tiff");
    let path = dir.join("plane.tif");
    let (w, h) = (8u16, 6u16);
    let pixels: Vec<u16> = (0..w * h).map(|i| i * 3).collect();
    write_tiff(&path, w, h, &pixels);

    let file = microgate::open(&path).unwrap();
    let images = file.images();
    assert_eq!(images.len(), 1);
    let image = &images[0];
    assert_eq!(image.axes, "tczyx");
    assert_eq!(image.dtype, microgate::DType::U16);
    assert_eq!(image.levels[0].shape, vec![1, 1, 1, h as usize, w as usize]);

    // rows 2..5, columns 1..7
    let region = [(0, 1), (0, 1), (0, 1), (2, 5), (1, 7)];
    let mut out = vec![0u8; 3 * 6 * 2];
    file.read(0, 0, &region, &mut out).unwrap();
    let got: Vec<u16> = out
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_ne_bytes(*c))
        .collect();
    let mut want = Vec::new();
    for y in 2..5 {
        for x in 1..7 {
            want.push(pixels[y * w as usize + x]);
        }
    }
    assert_eq!(got, want);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn refuses_an_ome_zarr_store_by_name() {
    let dir = scratch("zarr");
    let store = dir.join("image.zarr");
    std::fs::create_dir_all(&store).unwrap();
    std::fs::write(
        store.join("zarr.json"),
        br#"{"zarr_format": 3, "node_type": "group"}"#,
    )
    .unwrap();

    assert!(microgate::is_ome_zarr(&store));
    let Err(err) = microgate::open(&store) else {
        panic!("an OME-Zarr store must be refused");
    };
    assert_eq!(err.kind, microgate::ErrorKind::Unsupported);
    assert!(err.message.contains("ome-zarr-pyramid"), "{}", err.message);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_gate_shares_its_reader() {
    let dir = scratch("gate");
    let path = dir.join("plane.tif");
    write_tiff(&path, 4, 4, &[7; 16]);
    let gate = microgate::Gate::new(microgate::Reader::default().with_threads(1));
    assert_eq!(gate.reader().threads(), 1);
    let file = gate.open(&path).unwrap();
    assert_eq!(file.images().len(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}
