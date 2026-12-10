//! microgate::open on files written here, so CI needs no sample data.

mod common;

use common::{scratch, write_tiff};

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

/// ome-zarr-pyramid's levels and microgate's sources are dyna-zarr Sources of one crate
/// (one dyna): both go into one list of `SourceRef`. Compiling is the test.
#[allow(dead_code)]
fn ozp_levels_and_image_sources_share_one_dyna(
    image: &microgate::ozp::Image,
    file: std::sync::Arc<microgate::File>,
) -> Vec<microgate::arrays::SourceRef> {
    let zarr = image.level_array(0, 0).unwrap();
    let ours = microgate::ImageSource::new(file, 0, 0).unwrap();
    vec![std::sync::Arc::new(zarr), std::sync::Arc::new(ours)]
}

#[test]
fn open_with_takes_micro_readers_options() {
    let dir = scratch("open_with");
    let path = dir.join("plane.tif");
    let pixels: Vec<u16> = (0..12).collect();
    write_tiff(&path, 4, 3, &pixels);

    let gate = microgate::Gate::default();
    let plain = gate.open(&path).unwrap();
    let options = microgate::OpenOptions {
        mosaic: true,
        ..Default::default()
    };
    let stitched = gate.open_with(&path, options).unwrap();
    // a file without tiles: the same image either way
    assert_eq!(plain.images().len(), stitched.images().len());
    assert_eq!(plain.images()[0].levels, stitched.images()[0].levels);
}
