//! microgate::edit (Workplan MG2): a stored OME-Zarr's metadata edited in place, an image
//! or every field of a plate, by ome-zarr-pyramid's rules. ozp's own tests compare those
//! rules with its Python; these check that microgate reaches them.

mod common;

use common::{scratch, write_array_u16, write_group, write_stored_zip};
use microgate::{ChannelKey, Edit, ErrorKind, Windows};
use serde_json::{json, Map, Value};

fn image(version: &str, scale: [f64; 2]) -> Value {
    json!({"ome": {"version": version, "multiscales": [{
        "axes": [{"name": "y", "type": "space", "unit": "micrometer"},
                 {"name": "x", "type": "space", "unit": "micrometer"}],
        "datasets": [{"path": "0", "coordinateTransformations":
                      [{"type": "scale", "scale": scale}]},
                     {"path": "1", "coordinateTransformations":
                      [{"type": "scale", "scale": [scale[0] * 2.0, scale[1] * 2.0]}]}]}],
        "omero": {"channels": [{"label": "DAPI", "color": "0000FF",
                                "window": {"min": 0, "max": 65535, "start": 0, "end": 65535}}]}}})
}

fn attributes(dir: &std::path::Path) -> Value {
    let doc: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("zarr.json")).unwrap()).unwrap();
    doc["attributes"]["ome"].clone()
}

fn fields(pairs: &[(&str, Value)]) -> Map<String, Value> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect()
}

#[test]
fn an_image_gets_its_sizes_channels_and_measured_windows() {
    let dir = scratch("edit-image");
    write_group(&dir, image("0.5", [0.5, 0.25]));
    let values: Vec<u16> = (100..124).collect();
    write_array_u16(&dir.join("0"), &[4, 6], &values);
    write_array_u16(&dir.join("1"), &[2, 3], &[100, 104, 108, 112, 116, 120]);

    let edit = Edit {
        scales: vec![("x".into(), 0.1)],
        units: vec![("y".into(), "nanometer".into())],
        channels: vec![(
            ChannelKey::Label("DAPI".into()),
            fields(&[("label", json!("Hoechst")), ("color", json!("cyan"))]),
        )],
        windows: Windows::Data,
        ..Edit::default()
    };
    let done = microgate::edit(&dir, &edit).unwrap();
    assert_eq!(done.len(), 1);

    let ome = attributes(&dir);
    let ms = &ome["multiscales"][0];
    assert_eq!(
        ms["datasets"][0]["coordinateTransformations"][0]["scale"],
        json!([0.5, 0.1])
    );
    // a coarser level keeps its factor to level 0
    assert_eq!(
        ms["datasets"][1]["coordinateTransformations"][0]["scale"],
        json!([1.0, 0.2])
    );
    assert_eq!(ms["axes"][0]["unit"], json!("nanometer"));
    let ch = &ome["omero"]["channels"][0];
    assert_eq!(ch["label"], json!("Hoechst"));
    assert_eq!(ch["color"], json!("00FFFF"));
    // "data": level 0's minimum and maximum, the dtype's range kept as min / max
    assert_eq!(
        ch["window"],
        json!({"min": 0, "max": 65535, "start": 100, "end": 123})
    );
    // what microgate's model reads back
    let ds = microgate::open_dataset(&dir).unwrap();
    let im = ds.image(0).unwrap();
    assert_eq!(im.omero.channels[0].label.as_deref(), Some("Hoechst"));
}

#[test]
fn a_plate_has_every_field_edited() {
    let dir = scratch("edit-plate");
    let v = |mut x: Value| {
        x["version"] = json!("0.5");
        json!({ "ome": x })
    };
    write_group(
        &dir,
        v(json!({"plate": {"rows": [{"name": "A"}],
            "columns": [{"name": "1"}, {"name": "2"}],
            "wells": [{"path": "A/1", "rowIndex": 0, "columnIndex": 0},
                      {"path": "A/2", "rowIndex": 0, "columnIndex": 1}]}})),
    );
    write_group(&dir.join("A"), json!({}));
    let mut all = Vec::new();
    for (w, n) in [(1, 2), (2, 1)] {
        let well = dir.join(format!("A/{w}"));
        let images: Vec<Value> = (0..n).map(|k| json!({"path": k.to_string()})).collect();
        write_group(&well, v(json!({"well": {"images": images}})));
        for k in 0..n {
            let f = well.join(k.to_string());
            write_group(&f, image("0.5", [1.0, 1.0]));
            write_array_u16(&f.join("0"), &[2, 2], &[1; 4]);
            write_array_u16(&f.join("1"), &[1, 1], &[1]);
            all.push(f);
        }
    }
    let edit = Edit {
        scales: vec![("y".into(), 3.0)],
        ..Edit::default()
    };
    assert_eq!(microgate::edit(&dir, &edit).unwrap().len(), 3);
    for f in all {
        assert_eq!(
            attributes(&f)["multiscales"][0]["datasets"][0]["coordinateTransformations"][0]
                ["scale"],
            json!([3.0, 1.0]),
            "{}",
            f.display()
        );
    }
}

#[test]
fn a_refused_edit_writes_nothing() {
    let dir = scratch("edit-refused");
    write_group(&dir, image("0.5", [0.5, 0.25]));
    write_array_u16(&dir.join("0"), &[4, 6], &[1; 24]);
    write_array_u16(&dir.join("1"), &[2, 3], &[1; 6]);
    let before = std::fs::read_to_string(dir.join("zarr.json")).unwrap();
    let edit = Edit {
        units: vec![("x".into(), "furlong".into())],
        ..Edit::default()
    };
    let e = microgate::edit(&dir, &edit).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Argument);
    assert!(e.message.contains("furlong"), "{}", e.message);
    assert_eq!(
        std::fs::read_to_string(dir.join("zarr.json")).unwrap(),
        before
    );
}

#[test]
fn a_zip_and_a_missing_store_are_refused() {
    let dir = scratch("edit-zip");
    let store = dir.join("img.ome.zarr");
    write_group(&store, image("0.5", [0.5, 0.25]));
    write_array_u16(&store.join("0"), &[4, 6], &[1; 24]);
    write_array_u16(&store.join("1"), &[2, 3], &[1; 6]);
    let zip = dir.join("img.ome.zarr.zip");
    write_stored_zip(&store, &zip);
    let edit = Edit {
        scales: vec![("x".into(), 1.0)],
        ..Edit::default()
    };
    assert_eq!(
        microgate::edit(&zip, &edit).unwrap_err().kind,
        ErrorKind::Argument
    );
    assert_eq!(
        microgate::edit(dir.join("none.ome.zarr"), &edit)
            .unwrap_err()
            .kind,
        ErrorKind::NotFound
    );
}
