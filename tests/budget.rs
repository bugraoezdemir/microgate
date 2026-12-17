//! A gate's memory budget (Workplan decision MG-2 = a). The shares are micro-reader's
//! limits for the whole process, so only one test here sets them; the others check the
//! arithmetic alone.

mod common;

use common::{scratch, write_tiff, write_tiff_packbits};
use microgate::reader::{memory, settings};
use microgate::{Gate, Shares};

const MB: usize = 1 << 20;

#[test]
fn decoding_gets_what_the_unit_needs_the_cache_the_rest() {
    let floor = memory::minimum_limit();
    // no unit known yet: 16 MB per thread
    let s = Shares::of(1024 * MB, 8, None);
    assert_eq!(s.decode, (8 * 16 * MB).max(floor));
    assert_eq!(s.margin, 128 * MB);
    assert_eq!(s.cache, 1024 * MB - s.decode - s.margin);

    // small units: micro-reader's floor
    let s = Shares::of(1024 * MB, 4, Some(100 << 10));
    assert_eq!(s.decode, floor.max(400 << 10));
    assert_eq!(s.cache, 1024 * MB - s.decode - 128 * MB);

    // a unit above the stream threshold counts 16 MB per thread, but is never refused
    let s = Shares::of(1024 * MB, 2, Some(300 * MB));
    assert_eq!(s.decode, 300 * MB);
    let s = Shares::of(1024 * MB, 8, Some(40 * MB));
    assert_eq!(s.decode, (8 * 16 * MB).max(40 * MB));
}

#[test]
fn the_margin_is_an_eighth_up_to_256_mb_and_the_cache_never_negative() {
    assert_eq!(Shares::of(8192 * MB, 4, None).margin, 256 * MB);
    assert_eq!(Shares::of(800 * MB, 4, None).margin, 100 * MB);
    // a budget smaller than decoding needs: no cache, decoding still gets its floor
    let s = Shares::of(10 * MB, 4, Some(MB));
    assert_eq!(s.cache, 0);
    assert!(s.decode >= memory::minimum_limit());
}

#[test]
fn a_gate_with_a_budget_sets_micro_readers_limits_and_reads() {
    // the only test of this file that sets process-wide limits
    assert_eq!(Gate::default().shares(), None);

    let total = 512 * MB;
    let gate = Gate::with_budget(total, 8);
    assert_eq!(gate.reader().threads(), 8);
    let before = gate.shares().unwrap();
    assert_eq!(before, Shares::of(total, 8, None));
    assert_eq!(memory::limit(), before.decode);
    assert_eq!(settings::cache_limit(), before.cache);

    let dir = scratch("budget");
    let pixels: Vec<u16> = (0..64 * 48).map(|i| i as u16).collect();

    // a compressed strip is its read unit: the shares follow it, and micro-reader got them
    let packed = dir.join("packed.tif");
    write_tiff_packbits(&packed, 64, 48, &pixels);
    let file = gate.open(&packed).unwrap();
    let unit = microgate::largest_unit(&file).unwrap();
    assert_eq!(unit, Some(64 * 48 * 2));
    let after = gate.shares().unwrap();
    assert_eq!(after, Shares::of(total, 8, unit));
    assert_ne!(after, before);
    assert_eq!(memory::limit(), after.decode);
    assert_eq!(settings::cache_limit(), after.cache);

    // a file with a smaller unit does not lower the decoding share again
    let small = dir.join("small.tif");
    write_tiff_packbits(&small, 8, 8, &pixels[..64]);
    gate.open(&small).unwrap();
    assert_eq!(gate.shares().unwrap(), after);

    // an uncompressed plane declares no read unit, but its reads still decode blocks up
    // to the stream threshold: it counts as the 16 MB assumed at the start, so the small
    // unit before it does not hold the share down (2026-12-14: a DICOM's 1 MB unit, then
    // a plate that needed 20 MB per thread, hung micro-glancer)
    let plain = dir.join("plain.tif");
    write_tiff(&plain, 64, 48, &pixels);
    let plain_file = gate.open(&plain).unwrap();
    assert_eq!(microgate::largest_unit(&plain_file).unwrap(), None);
    assert_eq!(gate.shares().unwrap(), before);
    assert_eq!(memory::limit(), before.decode);
    assert_eq!(settings::cache_limit(), before.cache);

    // reading through the gate's reader (the process engine) still works
    let mut out = vec![0u8; 64 * 48 * 2];
    file.read(0, 0, &[(0, 1), (0, 1), (0, 1), (0, 48), (0, 64)], &mut out)
        .unwrap();
    let got: Vec<u16> = out
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_ne_bytes(*c))
        .collect();
    assert_eq!(got, pixels);

    // a viewer keeps part of the budget: the cache gives it, micro-reader's cache limit
    // follows, and the shares still add up to the budget
    let granted = gate.keep(100 * MB);
    assert_eq!(granted, 100 * MB);
    let kept = gate.shares().unwrap();
    assert_eq!(kept, before.keeping(100 * MB));
    assert_eq!(kept.cache, before.cache - 100 * MB);
    assert_eq!(settings::cache_limit(), kept.cache);
    assert_eq!(memory::limit(), kept.decode);
    // more than the cache has: all of it, no more
    assert_eq!(gate.keep(usize::MAX), before.cache);
    assert_eq!(settings::cache_limit(), 0);
    // given back
    assert_eq!(gate.keep(0), 0);
    assert_eq!(gate.shares().unwrap(), before);
    assert_eq!(settings::cache_limit(), before.cache);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn what_a_viewer_keeps_comes_from_the_cache_only() {
    let s = Shares::of(1024 * MB, 8, None);
    assert_eq!(s.kept, 0);
    let k = s.keeping(200 * MB);
    assert_eq!((k.decode, k.margin), (s.decode, s.margin));
    assert_eq!((k.cache, k.kept), (s.cache - 200 * MB, 200 * MB));
    assert_eq!(
        k.decode + k.cache + k.margin + k.kept,
        s.decode + s.cache + s.margin
    );
    // never more than the cache has
    let all = s.keeping(usize::MAX);
    assert_eq!((all.cache, all.kept), (0, s.cache));
    // a budget with no cache share keeps nothing
    assert_eq!(Shares::of(10 * MB, 4, Some(MB)).keeping(MB).kept, 0);
}
