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
#[allow(dead_code)] // not every test program uses it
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

/// A Zarr v3 group at `dir` with `attributes`.
#[allow(dead_code)] // not every test program uses it
pub fn write_group(dir: &Path, attributes: serde_json::Value) {
    std::fs::create_dir_all(dir).unwrap();
    let doc = serde_json::json!({"zarr_format": 3, "node_type": "group", "attributes": attributes});
    std::fs::write(dir.join("zarr.json"), doc.to_string()).unwrap();
}

/// A Zarr v3 uint16 array at `dir` of `shape` (any number of axes), one uncompressed
/// chunk holding `values` (C order).
#[allow(dead_code)]
pub fn write_array_u16(dir: &Path, shape: &[u64], values: &[u16]) {
    assert_eq!(values.len() as u64, shape.iter().product::<u64>());
    std::fs::create_dir_all(dir).unwrap();
    let doc = serde_json::json!({
        "zarr_format": 3, "node_type": "array", "shape": shape, "data_type": "uint16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": shape}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
    });
    std::fs::write(dir.join("zarr.json"), doc.to_string()).unwrap();
    let mut chunk = dir.join("c");
    for _ in shape {
        chunk = chunk.join("0");
    }
    std::fs::create_dir_all(chunk.parent().unwrap()).unwrap();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(chunk, bytes).unwrap();
}

/// An OME-TIFF of `planes` uint16 planes of `width` x `height` (plane k's pixels all
/// k + 1), one IFD each, uncompressed, with `xml` (the OME-XML) as the first IFD's
/// ImageDescription.
#[allow(dead_code)]
pub fn write_ome_tiff(path: &Path, width: u16, height: u16, planes: usize, xml: &str) {
    let plane_bytes = width as usize * height as usize * 2;
    let mut desc = xml.as_bytes().to_vec();
    desc.push(0);
    // layout: header, the description, the planes' data, then the IFDs
    let desc_at = 8u32;
    let data_at = desc_at + desc.len() as u32;
    let ifds_at = data_at + (planes * plane_bytes) as u32;
    let mut b = Vec::new();
    b.extend_from_slice(b"II");
    b.extend_from_slice(&42u16.to_le_bytes());
    b.extend_from_slice(&ifds_at.to_le_bytes());
    b.extend_from_slice(&desc);
    for k in 0..planes {
        for _ in 0..plane_bytes / 2 {
            b.extend_from_slice(&(k as u16 + 1).to_le_bytes());
        }
    }
    let mut at = ifds_at;
    for k in 0..planes {
        let mut entries: Vec<(u16, u16, u32, u32)> = vec![
            (256, 3, 1, width as u32),
            (257, 3, 1, height as u32),
            (258, 3, 1, 16),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
        ];
        if k == 0 {
            entries.push((270, 2, desc.len() as u32, desc_at));
        }
        entries.extend([
            (273, 4, 1, data_at + (k * plane_bytes) as u32),
            (277, 3, 1, 1),
            (278, 3, 1, height as u32),
            (279, 4, 1, plane_bytes as u32),
        ]);
        let size = 2 + entries.len() as u32 * 12 + 4;
        let next = if k + 1 < planes { at + size } else { 0 };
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
        b.extend_from_slice(&next.to_le_bytes());
        at += size;
    }
    std::fs::write(path, b).unwrap();
}

/// OME-XML for a plate of one row and `wells` columns, `fields` fields per well, every
/// field one 4 x 4 uint16 image in IFD order (well by well); the images of well w are
/// in acquisition `acquisition(w, f)`.
#[allow(dead_code)]
pub fn plate_xml(
    wells: usize,
    fields: usize,
    acquisition: impl Fn(usize, usize) -> usize,
) -> String {
    let mut images = String::new();
    let mut ws = String::new();
    let mut runs = std::collections::BTreeMap::<usize, Vec<String>>::new();
    let mut k = 0;
    for w in 0..wells {
        let mut samples = String::new();
        for f in 0..fields {
            samples.push_str(&format!(
                r#"<WellSample ID="WellSample:{w}:{f}" Index="{k}"><ImageRef ID="Image:{k}"/></WellSample>"#
            ));
            runs.entry(acquisition(w, f))
                .or_default()
                .push(format!("WellSample:{w}:{f}"));
            images.push_str(&format!(
                r#"<Image ID="Image:{k}" Name="w{w}f{f}"><Pixels ID="Pixels:{k}" DimensionOrder="XYZCT" Type="uint16" SizeX="4" SizeY="4" SizeZ="1" SizeC="1" SizeT="1" BigEndian="false"><Channel ID="Channel:{k}:0" SamplesPerPixel="1"/><TiffData IFD="{k}" PlaneCount="1"/></Pixels></Image>"#
            ));
            k += 1;
        }
        ws.push_str(&format!(
            r#"<Well ID="Well:{w}" Row="0" Column="{w}">{samples}</Well>"#
        ));
    }
    let acq: String = runs
        .iter()
        .map(|(a, refs)| {
            let r: String = refs.iter().map(|s| format!(r#"<WellSampleRef ID="{s}"/>"#)).collect();
            format!(r#"<PlateAcquisition ID="PlateAcquisition:{a}" Name="run {a}">{r}</PlateAcquisition>"#)
        })
        .collect();
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"><Plate ID="Plate:0" Name="P1" Rows="1" Columns="{wells}" RowNamingConvention="letter" ColumnNamingConvention="number">{ws}{acq}</Plate>{images}</OME>"#
    )
}

/// A Zarr v2 group at `dir` with `attributes` (`.zgroup`, `.zattrs`): an NGFF 0.4 store.
#[allow(dead_code)]
pub fn write_v2_group(dir: &Path, attributes: serde_json::Value) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join(".zgroup"), r#"{"zarr_format": 2}"#).unwrap();
    std::fs::write(dir.join(".zattrs"), attributes.to_string()).unwrap();
}

/// A Zarr v2 uint16 array at `dir` of `shape`, one uncompressed chunk holding `values`
/// (C order, chunk keys with "/").
#[allow(dead_code)]
pub fn write_v2_array_u16(dir: &Path, shape: &[u64], values: &[u16]) {
    assert_eq!(values.len() as u64, shape.iter().product::<u64>());
    std::fs::create_dir_all(dir).unwrap();
    let doc = serde_json::json!({
        "zarr_format": 2, "shape": shape, "chunks": shape, "dtype": "<u2",
        "compressor": null, "filters": null, "fill_value": 0, "order": "C",
        "dimension_separator": "/"
    });
    std::fs::write(dir.join(".zarray"), doc.to_string()).unwrap();
    let mut chunk = dir.to_path_buf();
    for _ in shape {
        chunk = chunk.join("0");
    }
    std::fs::create_dir_all(chunk.parent().unwrap()).unwrap();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(chunk, bytes).unwrap();
}

/// CRC-32 (IEEE), as a zip entry records it.
fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// Every file below `dir`, its path relative to `dir` with "/".
fn files_below(dir: &Path, prefix: &str, out: &mut Vec<(String, PathBuf)>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap())
        .collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let name = format!("{prefix}{}", e.file_name().to_string_lossy());
        if e.file_type().unwrap().is_dir() {
            files_below(&e.path(), &format!("{name}/"), out);
        } else {
            out.push((name, e.path()));
        }
    }
}

/// `dir`'s files as a zip at `zip`, stored (not compressed), the folder's contents at
/// the zip's root, as an .ozx holds a store.
#[allow(dead_code)]
pub fn write_stored_zip(dir: &Path, zip: &Path) {
    let mut files = Vec::new();
    files_below(dir, "", &mut files);
    let mut out = Vec::new();
    let mut central = Vec::new();
    for (name, path) in &files {
        let data = std::fs::read(path).unwrap();
        let (crc, size, offset) = (crc32(&data), data.len() as u32, out.len() as u32);
        let header = |sig: u32, central: bool| {
            let mut h = Vec::new();
            h.extend_from_slice(&sig.to_le_bytes());
            if central {
                h.extend_from_slice(&20u16.to_le_bytes()); // made by
            }
            for v in [20u16, 0, 0, 0, 0] {
                // needed, flags, method stored, time, date
                h.extend_from_slice(&v.to_le_bytes());
            }
            for v in [crc, size, size] {
                h.extend_from_slice(&v.to_le_bytes());
            }
            h.extend_from_slice(&(name.len() as u16).to_le_bytes());
            h.extend_from_slice(&0u16.to_le_bytes()); // extra
            if central {
                for v in [0u16, 0, 0] {
                    // comment, disk, internal attributes
                    h.extend_from_slice(&v.to_le_bytes());
                }
                h.extend_from_slice(&0u32.to_le_bytes()); // external attributes
                h.extend_from_slice(&offset.to_le_bytes());
            }
            h.extend_from_slice(name.as_bytes());
            h
        };
        out.extend(header(0x0403_4b50, false));
        out.extend_from_slice(&data);
        central.extend(header(0x0201_4b50, true));
    }
    let (cd_offset, cd_size) = (out.len() as u32, central.len() as u32);
    out.extend(central);
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    for v in [0u16, 0, files.len() as u16, files.len() as u16] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment
    std::fs::write(zip, out).unwrap();
}
