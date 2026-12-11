//! micro-reader images read through dyna-zarr as sources, on files written here.

mod common;

use std::sync::Arc;

use common::{scratch, write_tiff};
use microgate::arrays::{self, DType, Out, Source, SourceRef, Transpose};
use microgate::ImageSource;

const W: u16 = 8;
const H: u16 = 6;

/// An 8 x 6 uint16 plane (value = 3 * index) and the opened file.
fn plane(name: &str) -> (std::path::PathBuf, Arc<microgate::File>, Vec<u16>) {
    let dir = scratch(name);
    let path = dir.join("plane.tif");
    let pixels: Vec<u16> = (0..W * H).map(|i| i * 3).collect();
    write_tiff(&path, W, H, &pixels);
    let file = Arc::new(microgate::open(&path).unwrap());
    (dir, file, pixels)
}

fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_ne_bytes(*c))
        .collect()
}

/// The plane's values in rows `ys` and columns `xs`, row by row.
fn window(pixels: &[u16], ys: std::ops::Range<usize>, xs: std::ops::Range<usize>) -> Vec<u16> {
    let mut v = Vec::new();
    for y in ys {
        for x in xs.clone() {
            v.push(pixels[y * W as usize + x]);
        }
    }
    v
}

#[test]
fn an_image_is_a_source_of_its_shape_and_type() {
    let (dir, file, _) = plane("source-shape");
    let src = ImageSource::new(file.clone(), 0, 0).unwrap();
    assert_eq!(src.shape(), &[1, 1, 1, H as u64, W as u64]);
    assert_eq!(src.dtype(), DType::UInt16);
    assert_eq!((src.image(), src.level()), (0, 0));
    // the grid follows the level's stored tiles along y and x, one plane deep
    let (ty, tx) = file.images()[0].levels[0].tile;
    match src.grid() {
        None => assert!(ty == 0 || tx == 0),
        Some(g) => {
            assert_eq!(&g[..3], &[1, 1, 1]);
            assert_eq!(g[3], (ty as u64).min(H as u64));
            assert_eq!(g[4], (tx as u64).min(W as u64));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn reads_the_whole_image_and_a_region() {
    let (dir, file, pixels) = plane("source-read");
    let src = ImageSource::new(file, 0, 0).unwrap();

    let all = arrays::read(&src, &[0; 5], &[1, 1, 1, H as u64, W as u64], 2).unwrap();
    assert_eq!(u16s(&all), pixels);

    let part = arrays::read(&src, &[0, 0, 0, 2, 1], &[1, 1, 1, 5, 7], 2).unwrap();
    assert_eq!(u16s(&part), window(&pixels, 2..5, 1..7));
    // the threads dyna passes reach micro-reader's read; the pixels do not depend on them
    for threads in [0, 1, 3] {
        let again = arrays::read(&src, &[0, 0, 0, 2, 1], &[1, 1, 1, 5, 7], threads).unwrap();
        assert_eq!(again, part, "threads {threads}");
    }

    // the buffer the region may be decoded into (micro-reader's own memory is booked in
    // a gate's budget, not per read)
    let cost = src.cost(&[0, 0, 0, 2, 1], &[1, 1, 1, 5, 7], 2).unwrap();
    assert_eq!(cost, 3 * 6 * 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn reads_into_part_of_a_larger_destination() {
    // a region narrower than its destination is not one block of it: the read goes
    // through a buffer and Out::write
    let (dir, file, pixels) = plane("source-corner");
    let src = ImageSource::new(file, 0, 0).unwrap();
    let dshape = [1u64, 1, 1, 5, 10];
    let mut buf = vec![0u8; 5 * 10 * 2];
    {
        let out = Out::new(&mut buf, &dshape, &[0, 0, 0, 1, 2], DType::UInt16).unwrap();
        src.read_into(&[0, 0, 0, 2, 1], &[1, 1, 1, 5, 7], &out, 1)
            .unwrap();
    }
    let got = u16s(&buf);
    let want_rows = window(&pixels, 2..5, 1..7);
    for y in 0..5 {
        for x in 0..10 {
            let v = got[y * 10 + x];
            if (1..4).contains(&y) && (2..8).contains(&x) {
                assert_eq!(v, want_rows[(y - 1) * 6 + (x - 2)], "at {y},{x}");
            } else {
                assert_eq!(v, 0, "outside the region at {y},{x}");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn reads_through_dyna_views() {
    let (dir, file, pixels) = plane("source-views");
    let src: SourceRef = Arc::new(ImageSource::new(file, 0, 0).unwrap());

    // every other column of rows 1..5
    let s = arrays::sliced(
        src.clone(),
        &[0, 0, 0, 1, 0],
        &[1, 1, 1, 5, W as u64],
        &[1, 1, 1, 1, 2],
    )
    .unwrap();
    assert_eq!(s.shape(), &[1, 1, 1, 4, 4]);
    let got = u16s(&arrays::read(s.as_ref(), &[0; 5], &[1, 1, 1, 4, 4], 1).unwrap());
    let mut want = Vec::new();
    for y in 1..5 {
        for x in (0..W as usize).step_by(2) {
            want.push(pixels[y * W as usize + x]);
        }
    }
    assert_eq!(got, want);

    // y and x swapped
    let t = Transpose::new(src, &[0, 1, 2, 4, 3]).unwrap();
    let got = u16s(&arrays::read(&t, &[0; 5], &[1, 1, 1, W as u64, H as u64], 1).unwrap());
    let mut want = Vec::new();
    for x in 0..W as usize {
        for y in 0..H as usize {
            want.push(pixels[y * W as usize + x]);
        }
    }
    assert_eq!(got, want);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn reads_every_nth_pixel_by_stepped_reads() {
    let (dir, file, pixels) = plane("source-stepped");
    let src: SourceRef = Arc::new(ImageSource::new(file, 0, 0).unwrap());
    // the image's own stepped view (micro-reader's stepped reads), from a phase on
    let v = src.stepped(&[0, 0, 0, 1, 2], &[1, 1, 1, 2, 3]).unwrap();
    assert_eq!(v.shape(), &[1, 1, 1, 3, 2]);
    let got = u16s(&arrays::read(v.as_ref(), &[0; 5], &[1, 1, 1, 3, 2], 1).unwrap());
    let want: Vec<u16> = [1usize, 3, 5]
        .iter()
        .flat_map(|&y| [2usize, 5].map(|x| pixels[y * W as usize + x]))
        .collect();
    assert_eq!(got, want);
    // a part of it, into part of a larger destination
    let part = u16s(&arrays::read(v.as_ref(), &[0, 0, 0, 1, 1], &[1, 1, 1, 3, 2], 1).unwrap());
    assert_eq!(part, vec![want[3], want[5]]);
    // a strided overview through dyna's sliced, which takes the stepped view: elements
    // 0, f, 2f, ... (dyna's stride gives the same through a plain stepped slice)
    let s = arrays::sliced(src.clone(), &[0; 5], src.shape(), &[1, 1, 1, 4, 4]).unwrap();
    assert_eq!(s.shape(), &[1, 1, 1, 2, 2]);
    let got = u16s(&arrays::read(s.as_ref(), &[0; 5], &[1, 1, 1, 2, 2], 1).unwrap());
    assert_eq!(got, window_stepped(&pixels, 4));
    let plain = arrays::stride(src, &[1, 1, 1, 4, 4]).unwrap();
    let got = u16s(&arrays::read(&plain, &[0; 5], &[1, 1, 1, 2, 2], 1).unwrap());
    assert_eq!(got, window_stepped(&pixels, 4));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Every `f`-th row and column of the plane.
fn window_stepped(pixels: &[u16], f: usize) -> Vec<u16> {
    (0..H as usize)
        .step_by(f)
        .flat_map(|y| {
            (0..W as usize)
                .step_by(f)
                .map(move |x| pixels[y * W as usize + x])
        })
        .collect()
}

#[test]
fn every_level_of_an_image() {
    let (dir, file, pixels) = plane("source-levels");
    let levels = microgate::levels(&file, 0).unwrap();
    assert_eq!(levels.len(), file.images()[0].levels.len());
    let all = arrays::read(
        levels[0].as_ref(),
        &[0; 5],
        &[1, 1, 1, H as u64, W as u64],
        1,
    )
    .unwrap();
    assert_eq!(u16s(&all), pixels);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn refuses_what_is_not_there() {
    let (dir, file, _) = plane("source-refusals");
    let Err(e) = ImageSource::new(file.clone(), 1, 0) else {
        panic!("image 1 of a one-image file");
    };
    assert_eq!(e.kind, microgate::ErrorKind::Argument);
    let levels = file.images()[0].levels.len();
    assert!(ImageSource::new(file.clone(), 0, levels).is_err());
    assert!(microgate::levels(&file, 3).is_err());

    let src = ImageSource::new(file, 0, 0).unwrap();
    // outside the image
    assert!(arrays::read(&src, &[0; 5], &[1, 1, 1, H as u64 + 1, W as u64], 1).is_err());
    // a destination of another type
    let mut buf = vec![0u8; (H as usize) * (W as usize) * 4];
    let out = Out::new(
        &mut buf,
        &[1, 1, 1, H as u64, W as u64],
        &[0; 5],
        DType::Float32,
    )
    .unwrap();
    let err = src
        .read_into(&[0; 5], &[1, 1, 1, H as u64, W as u64], &out, 1)
        .unwrap_err();
    assert!(err.message.contains("uint16"), "{}", err.message);
    let _ = std::fs::remove_dir_all(&dir);
}
