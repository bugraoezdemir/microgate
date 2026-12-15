//! microgate's model (decision MG-3 = b): an OME-Zarr image and a file's image described
//! alike, on stores and files written here.

mod common;

use std::sync::Arc;

use common::{
    scratch, write_array_u16, write_group, write_stored_zip, write_tiff, write_v2_array_u16,
    write_v2_group,
};
use microgate::arrays;
use microgate::model::{Image, Role};
use microgate::ozp::{Location, Scene};
use serde_json::json;

fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_ne_bytes(*c))
        .collect()
}

fn multiscale(version: &str, scale: [f64; 2]) -> serde_json::Value {
    json!({"axes": [{"name": "y", "type": "space", "unit": "micrometer"},
                    {"name": "x", "type": "space", "unit": "micrometer"}],
           "datasets": [{"path": "0", "coordinateTransformations":
                         [{"type": "scale", "scale": scale}]}],
           "version": version})
}

#[test]
fn an_ome_zarr_image_with_its_omero_block_and_its_label_image() {
    let dir = scratch("model-zarr");
    let values: Vec<u16> = (0..24).collect();
    write_group(
        &dir,
        json!({"ome": {"version": "0.5", "multiscales": [multiscale("0.5", [0.5, 2.0])],
               "omero": {"channels": [{"label": "DAPI", "color": "0000FF",
                                       "window": {"start": 1, "end": 20}}],
                         "rdefs": {"defaultZ": 0}}}}),
    );
    write_array_u16(&dir.join("0"), &[4, 6], &values);
    write_group(
        &dir.join("labels"),
        json!({"ome": {"version": "0.5", "labels": ["cells"]}}),
    );
    write_group(
        &dir.join("labels/cells"),
        json!({"ome": {"version": "0.5", "multiscales": [multiscale("0.5", [0.5, 2.0])],
               "image-label": {"colors": []}}}),
    );
    write_array_u16(&dir.join("labels/cells/0"), &[4, 6], &[7; 24]);

    let root = Location::Folder(dir.clone());
    let im = Image::from_zarr(&root, "", "img", None).unwrap();
    assert_eq!(im.axis_names(), vec!["y", "x"]);
    assert_eq!(
        im.units(),
        vec![Some("micrometer".into()), Some("micrometer".into())]
    );
    assert_eq!(
        (im.role, im.version.as_str(), im.shape()),
        (Role::Image, "0.5", &[4u64, 6][..])
    );
    assert_eq!(im.levels[0].matrix.apply(&[1.0, 1.0]), vec![0.5, 2.0]);
    // one chunk of the whole array: what the store decodes at once
    assert_eq!(im.levels[0].unit, Some(vec![4, 6]));
    assert_eq!(im.omero.channels[0].label.as_deref(), Some("DAPI"));
    assert_eq!(im.omero.channels[0].rgb(), Some([0, 0, 255]));
    assert_eq!(im.channel_axis(), None);
    let got = arrays::read(im.levels[0].array.as_ref(), &[0, 0], &[4, 6], 1).unwrap();
    assert_eq!(u16s(&got), values);

    let label = Image::from_zarr(&root, "labels/cells", "cells", None).unwrap();
    assert_eq!(label.role, Role::Label);
    assert_eq!(label.rel, "labels/cells");
    let got = arrays::read(label.levels[0].array.as_ref(), &[0, 0], &[4, 6], 1).unwrap();
    assert_eq!(u16s(&got), vec![7; 24]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn an_ngff_06_field_is_placed_by_its_wells_scene() {
    let dir = scratch("model-scene");
    let well = json!({"ome": {"version": "0.6",
        "well": {"images": [{"path": "0"}]},
        "scene": {"coordinateSystems": [{"name": "well", "axes": [{"name": "y"}, {"name": "x"}]}],
                  "coordinateTransformations": [{"type": "translation", "translation": [100.0, 50.0],
                      "input": {"name": "physical", "path": "0"}, "output": {"name": "well"}}]}}});
    write_group(&dir, well);
    write_group(
        &dir.join("0"),
        json!({"ome": {"version": "0.6", "multiscales": [{
            "coordinateSystems": [{"name": "physical", "axes": [{"name": "y", "type": "space"},
                                                                {"name": "x", "type": "space"}]}],
            "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale",
                "scale": [2.0, 2.0], "input": {"path": "0"}, "output": {"name": "physical"}}]}]}]}}),
    );
    write_array_u16(&dir.join("0/0"), &[2, 2], &[1, 2, 3, 4]);
    let group = Location::Folder(dir.clone());
    // with the well's scene given, and found above the image without it: the same place
    let scene = Scene::read(&group).unwrap();
    for given in [Some(&scene), None] {
        let im = Image::from_zarr(&group, "0", "field 0", given).unwrap();
        assert_eq!(im.version, "0.6");
        assert_eq!(im.system.as_deref(), Some("physical"));
        assert_eq!(im.levels[0].matrix.apply(&[1.0, 1.0]), vec![102.0, 52.0]);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_files_image_in_the_same_model() {
    let dir = scratch("model-file");
    let path = dir.join("plane.tif");
    let pixels: Vec<u16> = (0..48).map(|i| i * 3).collect();
    write_tiff(&path, 8, 6, &pixels);
    let file = Arc::new(microgate::open(&path).unwrap());
    let im = Image::from_file(&file, 0).unwrap();
    assert_eq!(im.axis_names(), vec!["t", "c", "z", "y", "x"]);
    let kinds: Vec<Option<&str>> = im.axes.iter().map(|a| a.kind.as_deref()).collect();
    assert_eq!(
        kinds,
        vec![
            Some("time"),
            Some("channel"),
            Some("space"),
            Some("space"),
            Some("space")
        ]
    );
    assert_eq!(im.channel_axis(), Some(1));
    assert_eq!((im.role, im.rel.as_str()), (Role::Image, "0"));
    assert!(im.version.ends_with("(micro-reader)"), "{}", im.version);
    assert_eq!(im.shape(), &[1, 1, 1, 6, 8]);
    // no pixel size in the file: one world unit per pixel, no unit
    assert_eq!(
        im.levels[0].matrix.apply(&[0.0, 0.0, 0.0, 2.0, 3.0]),
        vec![0.0, 0.0, 0.0, 2.0, 3.0]
    );
    assert!(im.units().iter().all(Option::is_none));
    let got = arrays::read(im.levels[0].array.as_ref(), &[0; 5], &[1, 1, 1, 6, 8], 1).unwrap();
    assert_eq!(u16s(&got), pixels);
    assert!(Image::from_file(&file, 1).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_files_plate_with_its_wells_and_fields() {
    use common::{plate_xml, write_ome_tiff};
    use microgate::model::Plate;
    let dir = scratch("model-file-plate");
    let path = dir.join("plate.ome.tif");
    // 2 wells x 2 fields, one acquisition: one plate; plane k holds k + 1
    write_ome_tiff(&path, 4, 4, 4, &plate_xml(2, 2, |_, _| 0));
    let file = Arc::new(microgate::open(&path).unwrap());
    let plates = Plate::of_file(&file);
    assert_eq!(plates.len(), 1);
    let p = &plates[0];
    assert_eq!(
        (p.name.as_deref(), p.index, p.acquisition),
        (Some("P1"), Some(0), None)
    );
    assert_eq!(p.grid(), (1, 2));
    assert_eq!(p.field_count(), 2);
    let names: Vec<&str> = p.wells.iter().map(|w| w.name.as_str()).collect();
    assert_eq!(names, vec!["A1", "A2"]);
    assert_eq!(p.wells[1].field_paths(), vec!["0", "1"]);
    assert!(p.location().is_none() && p.well_scene(0).is_none());
    let k = p.image_index(1, 1).unwrap();
    let im = p.field(1, 1, None).unwrap();
    assert_eq!(im.rel, "1");
    assert_eq!(im.index_value("well"), Some(1));
    let got = arrays::read(im.levels[0].array.as_ref(), &[0; 5], &[1, 1, 1, 4, 4], 1).unwrap();
    assert_eq!(u16s(&got), vec![k as u16 + 1; 16]);
    assert!(p.field(1, 2, None).is_err() && p.field(2, 0, None).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_files_plate_splits_by_acquisition_only_when_a_field_repeats() {
    use common::{plate_xml, write_ome_tiff};
    use microgate::model::Plate;
    let dir = scratch("model-file-plate-runs");
    let path = dir.join("plate.ome.tif");
    // field 0 of each well taken in acquisitions 0 and 1
    write_ome_tiff(&path, 4, 4, 4, &plate_xml(2, 2, |_, f| f));
    let file = Arc::new(microgate::open(&path).unwrap());
    let plates = Plate::of_file(&file);
    let runs: Vec<Option<i64>> = plates.iter().map(|p| p.acquisition).collect();
    assert_eq!(runs, vec![Some(0), Some(1)]);
    for p in &plates {
        assert_eq!(p.wells.len(), 2);
        assert!(p.wells.iter().all(|w| w.field_paths() == vec!["0"]));
        assert_eq!(p.acquisitions.len(), 2);
    }
    let a = plates[1].field(0, 0, None).unwrap();
    assert_eq!(a.index_value("acquisition"), Some(1));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `x` (an object) under "ome", with version 0.5.
fn v(mut x: serde_json::Value) -> serde_json::Value {
    x["version"] = json!("0.5");
    json!({ "ome": x })
}

/// A 0.5 plate of wells A/1 (fields 0, 1) and A/2 (field 0); field k of well w holds
/// 10 * (w + 1) + k everywhere.
fn ngff_plate(dir: &std::path::Path) {
    write_group(
        dir,
        v(json!({"plate": {"name": "screen", "rows": [{"name": "A"}],
            "columns": [{"name": "1"}, {"name": "2"}],
            "wells": [{"path": "A/1", "rowIndex": 0, "columnIndex": 0},
                      {"path": "A/2", "rowIndex": 0, "columnIndex": 1}]}})),
    );
    write_group(&dir.join("A"), json!({}));
    for (w, fields) in [(1u16, 2u16), (2, 1)] {
        let well = dir.join(format!("A/{w}"));
        let images: Vec<serde_json::Value> = (0..fields)
            .map(|k| json!({"path": k.to_string()}))
            .collect();
        write_group(&well, v(json!({"well": {"images": images}})));
        for k in 0..fields {
            let f = well.join(k.to_string());
            write_group(
                &f,
                v(json!({"multiscales": [multiscale("0.5", [1.0, 1.0])]})),
            );
            write_array_u16(&f.join("0"), &[2, 2], &[10 * w + k; 4]);
        }
    }
}

#[test]
fn an_ngff_plate_and_its_wells_as_groups() {
    use microgate::model::{Group, Plate};
    use microgate::ozp::NodeKind;
    let dir = scratch("model-ngff-plate");
    ngff_plate(&dir);
    let root = Location::Folder(dir.clone());
    let p = Plate::read(&root).unwrap();
    assert_eq!(
        (p.name.as_deref(), p.grid(), p.field_count()),
        (Some("screen"), (1, 2), 2)
    );
    assert_eq!(p.location(), Some(&root));
    assert!(p.image_index(0, 0).is_none());
    let im = p.field(0, 1, p.well_scene(0).as_ref()).unwrap();
    assert_eq!((im.name.as_str(), im.rel.as_str()), ("A1 field 1", "1"));
    let got = arrays::read(im.levels[0].array.as_ref(), &[0, 0], &[2, 2], 1).unwrap();
    assert_eq!(u16s(&got), vec![11; 4]);
    assert!(Plate::read(&root.child("A/1")).is_none());

    let g = Group::read(&root.child("A/1")).unwrap();
    assert_eq!(g.kind, NodeKind::Well);
    assert_eq!(
        g.members,
        vec![
            ("0".into(), "field 0".into()),
            ("1".into(), "field 1".into())
        ]
    );
    let got = arrays::read(
        g.image(1).unwrap().levels[0].array.as_ref(),
        &[0, 0],
        &[2, 2],
        1,
    )
    .unwrap();
    assert_eq!(u16s(&got), vec![11; 4]);
    assert!(g.image(2).is_err());
    assert!(Group::read(&root).is_none());
    assert!(Group::read(&root.child("A/1/0")).is_none());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_bioformats2raw_collection_as_a_group() {
    use microgate::model::Group;
    use microgate::ozp::NodeKind;
    let dir = scratch("model-b2r");
    write_group(&dir, json!({"bioformats2raw.layout": 3}));
    for s in 0..2u16 {
        let d = dir.join(s.to_string());
        write_group(&d, json!({"multiscales": [multiscale("0.4", [1.0, 1.0])]}));
        write_array_u16(&d.join("0"), &[2, 2], &[s; 4]);
    }
    let g = Group::read(&Location::Folder(dir.clone())).unwrap();
    assert_eq!(g.kind, NodeKind::Collection);
    assert_eq!(g.members[1].1, "series 1");
    let im = g.image(1).unwrap();
    assert_eq!((im.version.as_str(), im.name.as_str()), ("0.4", "series 1"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A level as (path, shape, where index (1, 1) lands, pixels).
type LevelFacts = (String, Vec<u64>, Vec<f64>, Vec<u16>);

/// The levels of `im`, each as [`LevelFacts`].
fn levels_of(im: &Image) -> Vec<LevelFacts> {
    im.levels
        .iter()
        .map(|l| {
            let shape = l.array.shape().to_vec();
            let got = arrays::read(l.array.as_ref(), &vec![0; shape.len()], &shape, 1).unwrap();
            (
                l.path.clone(),
                shape,
                l.matrix.apply(&[1.0, 1.0]),
                u16s(&got),
            )
        })
        .collect()
}

/// A 0.5 image of two levels (4 x 6 and 2 x 3) at `dir`.
fn two_levels(dir: &std::path::Path) {
    write_group(
        dir,
        v(
            json!({"multiscales": [{"axes": [{"name": "y", "type": "space"},
                                           {"name": "x", "type": "space"}],
            "datasets": [
                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [0.5, 2.0]}]},
                {"path": "1", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 4.0]},
                    {"type": "translation", "translation": [0.25, 1.0]}]}]}]}),
        ),
    );
    write_array_u16(&dir.join("0"), &[4, 6], &(0..24).collect::<Vec<_>>());
    write_array_u16(&dir.join("1"), &[2, 3], &[0, 2, 4, 12, 14, 16]);
}

#[test]
fn an_ngff_04_image_reads_from_its_zarr_v2_arrays() {
    let dir = scratch("model-v04");
    write_v2_group(
        &dir,
        json!({"multiscales": [{"version": "0.4",
            "axes": [{"name": "y", "type": "space", "unit": "micrometer"},
                     {"name": "x", "type": "space", "unit": "micrometer"}],
            "datasets": [
                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [0.5, 2.0]}]},
                {"path": "1", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 4.0]},
                    {"type": "translation", "translation": [0.25, 1.0]}]}]}],
            "omero": {"channels": [{"label": "GFP", "color": "00FF00"}]}}),
    );
    write_v2_array_u16(&dir.join("0"), &[4, 6], &(0..24).collect::<Vec<_>>());
    write_v2_array_u16(&dir.join("1"), &[2, 3], &[0, 2, 4, 12, 14, 16]);
    let im = Image::from_zarr(&Location::Folder(dir.clone()), "", "img", None).unwrap();
    assert_eq!((im.version.as_str(), im.role), ("0.4", Role::Image));
    assert_eq!(
        im.units(),
        vec![Some("micrometer".into()), Some("micrometer".into())]
    );
    assert_eq!(im.omero.channels[0].rgb(), Some([0, 255, 0]));
    assert_eq!(
        levels_of(&im),
        vec![
            ("0".into(), vec![4, 6], vec![0.5, 2.0], (0..24).collect()),
            (
                "1".into(),
                vec![2, 3],
                vec![1.25, 5.0],
                vec![0, 2, 4, 12, 14, 16]
            ),
        ]
    );
    assert_eq!(im.levels[1].unit, Some(vec![2, 3]));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn an_image_in_a_zip_reads_as_in_its_folder() {
    let dir = scratch("model-zip");
    let store = dir.join("img.zarr");
    two_levels(&store);
    let zip = dir.join("img.ozx");
    write_stored_zip(&store, &zip);
    let folder = Image::from_zarr(&Location::Folder(store), "", "img", None).unwrap();
    let zipped = Image::from_zarr(&Location::of(&zip), "", "img", None).unwrap();
    assert!(matches!(zipped.location, Some(Location::Zip { .. })));
    assert_eq!(levels_of(&zipped), levels_of(&folder));
    assert_eq!(
        levels_of(&folder)[1].2,
        vec![1.25, 5.0],
        "level 1: scale then translation"
    );
    let units: Vec<_> = zipped.levels.iter().map(|l| l.unit.clone()).collect();
    assert_eq!(units, vec![Some(vec![4, 6]), Some(vec![2, 3])]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_plate_in_a_zip_reads_as_in_its_folder() {
    use microgate::model::Plate;
    let dir = scratch("model-zip-plate");
    let store = dir.join("plate.zarr");
    ngff_plate(&store);
    let zip = dir.join("plate.ozx");
    write_stored_zip(&store, &zip);
    let p = Plate::read(&Location::of(&zip)).unwrap();
    assert_eq!(
        (p.name.as_deref(), p.grid(), p.field_count()),
        (Some("screen"), (1, 2), 2)
    );
    let fields: Vec<Vec<String>> = p.wells.iter().map(|w| w.field_paths()).collect();
    assert_eq!(
        fields,
        vec![vec!["0".to_string(), "1".into()], vec!["0".into()]]
    );
    let im = p.field(1, 0, p.well_scene(1).as_ref()).unwrap();
    assert_eq!(im.name, "A2 field 0");
    let got = arrays::read(im.levels[0].array.as_ref(), &[0, 0], &[2, 2], 1).unwrap();
    assert_eq!(u16s(&got), vec![20; 4]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn open_dataset_tells_an_image_a_plate_a_group_and_a_file_apart() {
    use common::{plate_xml, write_ome_tiff};
    use microgate::model::Dataset;
    use microgate::{Gate, OpenOptions};
    let dir = scratch("model-open-dataset");
    let gate = Gate::default();
    let open = |p: &std::path::Path| gate.open_dataset(p, OpenOptions::default()).unwrap();

    // an OME-Zarr image, in a folder and in a zip: one image named by the path
    let image = dir.join("two.zarr");
    two_levels(&image);
    let zip = dir.join("two.ozx");
    write_stored_zip(&image, &zip);
    for (path, name) in [(&image, "two.zarr"), (&zip, "two.ozx")] {
        let ds = open(path);
        assert!(matches!(ds, Dataset::Image(_)));
        assert_eq!((ds.len(), ds.name(0).as_deref()), (1, Some(name)));
        let im = ds.image(0).unwrap();
        assert_eq!((im.name.as_str(), im.levels.len()), (name, 2));
        assert!(ds.image(1).is_err() && ds.plates().is_empty());
    }

    // an NGFF plate: its fields well by well, named before they open
    let plate = dir.join("plate.zarr");
    ngff_plate(&plate);
    let ds = open(&plate);
    assert!(matches!(ds, Dataset::Plate(_)));
    let names: Vec<String> = (0..ds.len()).map(|k| ds.name(k).unwrap()).collect();
    assert_eq!(names, ["A1 field 0", "A1 field 1", "A2 field 0"]);
    let im = ds.image(2).unwrap();
    assert_eq!(im.name, names[2]);
    let got = arrays::read(im.levels[0].array.as_ref(), &[0, 0], &[2, 2], 1).unwrap();
    assert_eq!(u16s(&got), vec![20; 4]);
    assert_eq!(ds.plates().len(), 1);
    assert!(ds.image(3).is_err() && ds.name(3).is_none());

    // one of its wells: a group of its fields
    let ds = open(&plate.join("A/1"));
    assert!(matches!(ds, Dataset::Group(_)));
    assert_eq!((ds.len(), ds.name(1).as_deref()), (2, Some("field 1")));

    // a file with a plate: its images, and the plate they make
    let tif = dir.join("plate.ome.tif");
    write_ome_tiff(&tif, 4, 4, 4, &plate_xml(2, 2, |_, _| 0));
    let ds = open(&tif);
    assert!(matches!(ds, Dataset::File { .. }));
    assert_eq!((ds.len(), ds.plates().len()), (4, 1));
    let p = ds.plates()[0];
    let k = p.image_index(1, 1).unwrap();
    assert_eq!(p.field_name(1, 1), ds.name(k));
    assert_eq!(p.well_field(3), Some((1, 1)));
    let got = arrays::read(
        ds.image(k).unwrap().levels[0].array.as_ref(),
        &[0; 5],
        &[1, 1, 1, 4, 4],
        1,
    )
    .unwrap();
    assert_eq!(u16s(&got), vec![k as u16 + 1; 16]);

    // a plain TIFF: one image, no plate
    let plain = dir.join("plain.tif");
    write_tiff(&plain, 3, 2, &[1, 2, 3, 4, 5, 6]);
    let ds = open(&plain);
    assert_eq!((ds.len(), ds.plates().len()), (1, 0));

    // nothing there
    let missing = gate.open_dataset(dir.join("missing.zarr"), OpenOptions::default());
    assert!(matches!(missing, Err(e) if e.kind == microgate::ErrorKind::NotFound));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_levels_storage_as_the_store_keeps_it() {
    // Zarr v3, one chunk per level: no inner chunk, the codecs as stored
    let dir = scratch("model-storage-v3");
    two_levels(&dir);
    let im = Image::from_zarr(&Location::Folder(dir.clone()), "", "img", None).unwrap();
    let st = im.storage(1).unwrap().unwrap();
    assert_eq!(
        (st.zarr_format, st.chunks.clone(), st.inner.clone()),
        (3, vec![2, 3], None)
    );
    let doc: serde_json::Value = serde_json::from_str(&st.metadata).unwrap();
    assert_eq!(doc["codecs"][0]["name"], "bytes");
    assert!(im.storage(2).is_none());
    std::fs::remove_dir_all(&dir).unwrap();

    // Zarr v3 with sharding: the shard is the chunk grid, the inner chunk is decoded
    let dir = scratch("model-storage-shard");
    write_group(
        &dir,
        v(
            json!({"multiscales": [{"axes": [{"name": "y", "type": "space"},
                                          {"name": "x", "type": "space"}],
            "datasets": [{"path": "0", "coordinateTransformations":
                          [{"type": "scale", "scale": [1.0, 1.0]}]}]}]}),
        ),
    );
    std::fs::create_dir_all(dir.join("0")).unwrap();
    let array = json!({
        "zarr_format": 3, "node_type": "array", "shape": [8, 8], "data_type": "uint16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [{"name": "sharding_indexed", "configuration": {
            "chunk_shape": [4, 4],
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}},
                       {"name": "zstd", "configuration": {"level": 5, "checksum": false}}],
            "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}},
                             {"name": "crc32c"}],
            "index_location": "end"}}]
    });
    std::fs::write(dir.join("0").join("zarr.json"), array.to_string()).unwrap();
    let im = Image::from_zarr(&Location::Folder(dir.clone()), "", "img", None).unwrap();
    let st = im.storage(0).unwrap().unwrap();
    assert_eq!(
        (st.zarr_format, st.chunks.clone(), st.inner.clone()),
        (3, vec![8, 8], Some(vec![4, 4]))
    );
    let doc: serde_json::Value = serde_json::from_str(&st.metadata).unwrap();
    assert_eq!(
        doc["codecs"][0]["configuration"]["codecs"][1]["name"],
        "zstd"
    );
    std::fs::remove_dir_all(&dir).unwrap();

    // Zarr v2: compressor and filters as stored
    let dir = scratch("model-storage-v2");
    write_v2_group(
        &dir,
        json!({"multiscales": [{"version": "0.4",
            "axes": [{"name": "y", "type": "space"}, {"name": "x", "type": "space"}],
            "datasets": [{"path": "0", "coordinateTransformations":
                          [{"type": "scale", "scale": [1.0, 1.0]}]}]}]}),
    );
    write_v2_array_u16(&dir.join("0"), &[2, 3], &[1, 2, 3, 4, 5, 6]);
    let im = Image::from_zarr(&Location::Folder(dir.clone()), "", "img", None).unwrap();
    let st = im.storage(0).unwrap().unwrap();
    assert_eq!(
        (st.zarr_format, st.chunks.clone(), st.inner.clone()),
        (2, vec![2, 3], None)
    );
    let doc: serde_json::Value = serde_json::from_str(&st.metadata).unwrap();
    assert_eq!(doc["dtype"], "<u2");
    assert!(doc["compressor"].is_null());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_files_levels_have_no_storage() {
    let dir = scratch("model-storage-file");
    let path = dir.join("a.tif");
    write_tiff(&path, 3, 2, &[1, 2, 3, 4, 5, 6]);
    let file = Arc::new(microgate::open(&path).unwrap());
    let im = Image::from_file(&file, 0).unwrap();
    assert!(im.storage(0).is_none());
    drop((im, file));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_zip_whose_store_is_one_folder_inside_it() {
    // X.ome.zarr/ inside X.ome.zarr.zip, as ome-zarr-pyramid's Python zips a store
    let dir = scratch("model-zip-inner");
    let wrap = dir.join("wrap");
    two_levels(&wrap.join("img.ome.zarr"));
    let zip = dir.join("img.ome.zarr.zip");
    write_stored_zip(&wrap, &zip);
    let gate = microgate::Gate::default();
    let ds = gate
        .open_dataset(&zip, microgate::OpenOptions::default())
        .unwrap();
    let im = ds.image(0).unwrap();
    let folder = Image::from_zarr(
        &Location::Folder(wrap.join("img.ome.zarr")),
        "",
        "img",
        None,
    )
    .unwrap();
    assert_eq!(levels_of(&im), levels_of(&folder));
    std::fs::remove_dir_all(&dir).unwrap();
}
