//! microgate's one model of an image (Workplan decision MG-3 = b), whatever it was read
//! from: an OME-Zarr image through ome-zarr-pyramid, or an image of a file in one of the
//! microscopes' own formats through micro-reader.
//!
//! An [`Image`] has named axes (with their kinds and units), levels as dyna-zarr arrays
//! each with its matrix from array index to world coordinates (homogeneous, over the
//! image's axes, its place among its neighbours applied), its rendering block (channels
//! with labels, colours, windows; the planes it opens on), and its role (an image or a
//! label image). Nothing NGFF stores is dropped: an OME-Zarr image keeps its axis names,
//! every level's own transformations and its NGFF 0.6 coordinate system with the edges
//! into other systems. An image of a file has the axes micro-reader gives (`t`, `c`,
//! `z`, `y`, `x`, RGB samples as channels), its matrices made from the file's pixel sizes
//! and position as its converted OME-Zarr would be, and the file's index values (plate,
//! well, field, ...).
//!
//! OME-Zarr levels are read straight from their Zarr arrays (dyna-zarr's arrays, never
//! TensorStore); a file's levels through [`ImageSource`].

use std::sync::Arc;

use dyna_zarr_arrays::SourceRef;
use dyna_zarr_transforms::{Matrix, Transformation};
use micro_reader::{Error, ErrorKind, File, Result};
use ome_zarr_pyramid::{self as ozp, Axis, Location, Omero, Scene};

use crate::ImageSource;

/// What an image holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Intensities.
    Image,
    /// A label image (NGFF `image-label`): integer ids, one per object.
    Label,
}

/// One resolution level.
#[derive(Clone)]
pub struct Level {
    /// Its name: the array's path below the image (OME-Zarr), or its index ("0", "1",
    /// ...) in a file.
    pub path: String,
    /// The level's array.
    pub array: SourceRef,
    /// Array index to world coordinates, over the image's axes (homogeneous), with the
    /// image's placement among its neighbours applied.
    pub matrix: Matrix,
    /// What the store decodes at once when it says (an OME-Zarr array's inner chunk of a
    /// sharding codec, else its chunk); None for a file's levels.
    pub unit: Option<Vec<u64>>,
}

/// How an OME-Zarr level is stored ([`Image::storage`]): what eubi's Inspect page shows
/// beside the level's shape.
#[derive(Clone, Debug, PartialEq)]
pub struct Storage {
    /// 2 or 3.
    pub zarr_format: u8,
    /// The chunk grid's shape: with sharding, the shard.
    pub chunks: Vec<u64>,
    /// The inner chunk of a sharding codec; None without sharding.
    pub inner: Option<Vec<u64>>,
    /// The array's metadata as stored (JSON text): Zarr v3's `zarr.json` (codecs, chunk
    /// grid, fill value) or v2's `.zarray` (compressor, filters).
    pub metadata: String,
}

/// One image (see the module's notes).
#[derive(Clone)]
pub struct Image {
    /// Its name: the name it was opened with (OME-Zarr), or micro-reader's image name.
    pub name: String,
    /// Where it is below what was opened: the path below an OME-Zarr group ("0",
    /// "A/1/0"), or its index in a file ("0", "1", ...).
    pub rel: String,
    pub axes: Vec<Axis>,
    /// Finest first.
    pub levels: Vec<Level>,
    /// Channels and rendering: an OME-Zarr image's `omero` block as stored, or a file's
    /// channel names and colours in its form. Nothing filled in.
    pub omero: Omero,
    pub role: Role,
    /// The NGFF version ("0.4", "0.5", "0.6"), or "<format> (micro-reader)" for a file.
    pub version: String,
    /// NGFF 0.6: the image's own coordinate system (its levels' output).
    pub system: Option<String>,
    /// NGFF 0.6: the multiscale's transformations into other coordinate systems, as read.
    pub edges: Vec<Transformation>,
    /// A file's index values for this image ("plate", "well", "field", "series", ...).
    pub index: Vec<(String, i64)>,
    /// Where an OME-Zarr image is (None for a file's image).
    pub location: Option<Location>,
}

fn err(kind: ErrorKind, message: impl Into<String>) -> Error {
    Error::new(kind, message.into())
}

fn ome(e: ozp::OmeError) -> Error {
    err(ErrorKind::Malformed, e.message)
}

/// The kind micro-reader's axis letter has in NGFF terms.
fn file_axis_kind(a: char) -> Option<String> {
    match a {
        't' => Some("time"),
        'c' => Some("channel"),
        'z' | 'y' | 'x' => Some("space"),
        _ => None,
    }
    .map(str::to_string)
}

impl Image {
    /// The OME-Zarr image at `rel` below the group at `group` ("" for the group itself),
    /// named `name`: its first multiscale, every level's matrix with the image's
    /// placement (NGFF 0.6: its edge in `scene`, the scene of `group` when the caller has
    /// read it, else found above the image; 0.4 / 0.5: the levels place it).
    pub fn from_zarr(
        group: &Location,
        rel: &str,
        name: &str,
        scene: Option<&Scene>,
    ) -> Result<Image> {
        let loc = group.child(rel);
        let image = ozp::Image::at(loc.clone()).map_err(ome)?;
        let ms = image.multiscales.first().ok_or_else(|| {
            err(
                ErrorKind::Malformed,
                format!("{}: no multiscale", loc.label()),
            )
        })?;
        let n = ms.axes.len();
        let names: Vec<String> = ms.axes.iter().map(|a| a.name.clone()).collect();
        // the caller's scene first (one read for a group's members), else the image's own
        let place = match (scene, ms.system.as_deref()) {
            (Some(s), Some(system)) => s
                .placement(rel, system, &names, None)
                .or_else(|| ozp::placement(&loc, &image)),
            _ => ozp::placement(&loc, &image),
        };
        let mut levels = Vec::new();
        for (l, lv) in ms.levels.iter().enumerate() {
            let array: SourceRef = Arc::new(image.level_array(0, l).map_err(ome)?);
            if array.shape().len() != n {
                return Err(err(
                    ErrorKind::Malformed,
                    format!(
                        "{}: level {:?} has {} axes in the array, {n} in the metadata",
                        loc.label(),
                        lv.path,
                        array.shape().len()
                    ),
                ));
            }
            let matrix = match &place {
                Some(p) => p
                    .matmul(&lv.matrix)
                    .map_err(|e| err(ErrorKind::Malformed, e.message))?,
                None => lv.matrix.clone(),
            };
            levels.push(Level {
                unit: loc.child(&lv.path).decode_unit(n),
                path: lv.path.clone(),
                array,
                matrix,
            });
        }
        if levels.is_empty() {
            return Err(err(
                ErrorKind::Malformed,
                format!("{}: no levels", loc.label()),
            ));
        }
        Ok(Image {
            name: name.to_string(),
            rel: rel.to_string(),
            axes: ms.axes.clone(),
            levels,
            omero: image.omero_info().unwrap_or_default(),
            role: if image.image_label.is_some() {
                Role::Label
            } else {
                Role::Image
            },
            version: image.version.clone(),
            system: ms.system.clone(),
            edges: ms.edges.clone(),
            index: Vec::new(),
            location: Some(loc),
        })
    }

    /// Image `i` of `file`, placed as its converted OME-Zarr is: level 0's scale is the
    /// file's pixel sizes (1 where it gives none, in the units it gives), its translation
    /// the image's position; a coarser level's scale is level 0's times the ratio of the
    /// shapes, and its translation moves by half a level pixel less half a level-0 pixel
    /// (the window centre ome-zarr-pyramid writes for the levels it builds). An image
    /// micro-reader cannot read yet is refused, with why.
    pub fn from_file(file: &Arc<File>, i: usize) -> Result<Image> {
        let info = file.images().get(i).ok_or_else(|| {
            err(
                ErrorKind::Argument,
                format!("image {i} of a file with {} images", file.images().len()),
            )
        })?;
        if let Some(why) = &info.unreadable {
            return Err(err(
                ErrorKind::Unsupported,
                format!(
                    "{}: cannot be read yet ({}): {why}",
                    info.name,
                    file.format()
                ),
            ));
        }
        let named = |e: Error| Error::new(e.kind, format!("{}: {}", info.name, e.message));
        let md = file.metadata(i).map_err(named)?;
        let letters: Vec<char> = info.axes.chars().collect();
        let n = letters.len();
        let value = |list: &[(char, micro_reader::Quantity)], a: char| {
            list.iter().find(|(k, _)| *k == a).map(|(_, q)| q.value)
        };
        let scale0: Vec<f64> = letters
            .iter()
            .map(|&a| {
                value(&md.pixel_sizes, a)
                    .filter(|v| *v > 0.0)
                    .unwrap_or(1.0)
            })
            .collect();
        let position: Vec<f64> = letters
            .iter()
            .map(|&a| value(&md.position, a).unwrap_or(0.0))
            .collect();
        let axes: Vec<Axis> = letters
            .iter()
            .map(|&a| Axis {
                name: a.to_string(),
                kind: file_axis_kind(a),
                unit: md
                    .pixel_sizes
                    .iter()
                    .find(|(k, q)| *k == a && q.value > 0.0)
                    .map(|(_, q)| q.unit.to_string()),
            })
            .collect();
        let shape0 = &info.levels[0].shape;
        let mut levels = Vec::new();
        for (l, lv) in info.levels.iter().enumerate() {
            let array: SourceRef = Arc::new(ImageSource::new(file.clone(), i, l).map_err(named)?);
            let rows: Vec<Vec<f64>> = (0..n)
                .map(|a| {
                    let ratio = shape0[a] as f64 / lv.shape[a].max(1) as f64;
                    let s = scale0[a] * ratio;
                    let mut row = vec![0.0; n + 1];
                    row[a] = s;
                    row[n] = position[a] + (s - scale0[a]) / 2.0;
                    row
                })
                .collect();
            levels.push(Level {
                path: l.to_string(),
                array,
                matrix: Matrix::from_rows(&rows)
                    .map_err(|e| err(ErrorKind::Malformed, e.message))?,
                unit: None,
            });
        }
        if levels.is_empty() {
            return Err(err(
                ErrorKind::Malformed,
                format!("{}: no levels", info.name),
            ));
        }
        let channels = md
            .channels
            .iter()
            .map(|c| ozp::Channel {
                label: c.name.clone(),
                color: c.color.clone(),
                window: None,
                active: None,
            })
            .collect();
        Ok(Image {
            name: info.name.clone(),
            rel: i.to_string(),
            axes,
            levels,
            omero: Omero {
                channels,
                ..Omero::default()
            },
            role: Role::Image,
            version: format!("{} (micro-reader)", file.format()),
            system: None,
            edges: Vec::new(),
            index: info
                .index
                .iter()
                .map(|&(k, v)| (k.to_string(), v))
                .collect(),
            location: None,
        })
    }

    /// The finest level's shape.
    pub fn shape(&self) -> &[u64] {
        self.levels[0].array.shape()
    }

    /// The axes' names.
    pub fn axis_names(&self) -> Vec<String> {
        self.axes.iter().map(|a| a.name.clone()).collect()
    }

    /// How level `level` is stored: its array's metadata read again from the store
    /// (OME-Zarr only; None for a file's levels or a level out of range).
    pub fn storage(&self, level: usize) -> Option<Result<Storage>> {
        let loc = self.location.as_ref()?.child(&self.levels.get(level)?.path);
        Some((|| {
            let array = loc.open_array().map_err(ome)?;
            let chunks = array.chunks().to_vec();
            let metadata = array.metadata_json();
            // the level's decode unit is the sharding codec's inner chunk when there is one
            let sharded = metadata.contains("\"sharding_indexed\"");
            Ok(Storage {
                zarr_format: array.zarr_format(),
                inner: if sharded {
                    self.levels[level].unit.clone()
                } else {
                    None
                },
                chunks,
                metadata,
            })
        })())
    }

    /// Per axis, its unit where the image gives one.
    pub fn units(&self) -> Vec<Option<String>> {
        self.axes.iter().map(|a| a.unit.clone()).collect()
    }

    /// The channel axis: the one of kind "channel", else the one named "c"; never y or
    /// x (the last two).
    pub fn channel_axis(&self) -> Option<usize> {
        let lead = &self.axes[..self.axes.len().saturating_sub(2)];
        lead.iter()
            .position(|a| a.kind.as_deref() == Some("channel"))
            .or_else(|| lead.iter().position(|a| a.name == "c"))
    }

    /// Index value `key` ("plate", "well", "field", ...), if the image has one.
    pub fn index_value(&self, key: &str) -> Option<i64> {
        self.index.iter().find(|(k, _)| k == key).map(|&(_, v)| v)
    }
}

/// A plate, from an NGFF store or from a file in one of the microscopes' own formats:
/// its rows, columns and wells, each well with its fields in order, and a way to open
/// each field as an [`Image`].
///
/// A file's plate lists the file's images that its index values put in a well of it
/// (index values "plate", "well", "field", "acquisition"; a slide's attachments aside).
/// A field's path is its "field" value ("0" without one). When a field of a well was
/// taken in several acquisitions, the file's plate is split into one [`Plate`] per
/// acquisition ([`Plate::acquisition`]); otherwise (a Yokogawa CQ1 names one acquisition
/// per well) it stays one.
pub struct Plate {
    pub name: Option<String>,
    pub rows: Vec<String>,
    pub columns: Vec<String>,
    /// Every well of the plate, with or without fields (an NGFF well's path is its path
    /// in the plate, "A/1"; a file's well's path is its name).
    pub wells: Vec<ozp::Well>,
    pub acquisitions: Vec<ozp::Acquisition>,
    /// A file's plate split by acquisition: the acquisition this one holds.
    pub acquisition: Option<i64>,
    /// A file's plate: its index among the file's plates.
    pub index: Option<usize>,
    source: PlateSource,
}

enum PlateSource {
    Zarr(Location),
    /// The file, and per well per field the image's index in it.
    File(Arc<File>, Vec<Vec<usize>>),
}

impl Plate {
    /// The NGFF plate at `loc`, or None when `loc` is not a plate (its wells' metadata
    /// read on several threads).
    pub fn read(loc: &Location) -> Option<Plate> {
        let p = ozp::Plate::read(loc)?;
        Some(Plate {
            name: p.name,
            rows: p.rows,
            columns: p.columns,
            wells: p.wells,
            acquisitions: p.acquisitions,
            acquisition: None,
            index: None,
            source: PlateSource::Zarr(loc.clone()),
        })
    }

    /// The plates `file` describes (see the type's notes), in the order their first
    /// image comes in the file.
    pub fn of_file(file: &Arc<File>) -> Vec<Plate> {
        let infos = file.images();
        let value = |i: usize, key: &str| {
            infos[i]
                .index
                .iter()
                .find(|(k, _)| *k == key)
                .map(|&(_, v)| v)
        };
        let plates = file.plates();
        // the images in a well of a plate the file describes, by plate
        let mut by_plate: Vec<(usize, Vec<usize>)> = Vec::new();
        for (i, info) in infos.iter().enumerate() {
            if info.attachment || value(i, "well").is_none() {
                continue;
            }
            let Some(p) = usize::try_from(value(i, "plate").unwrap_or(0))
                .ok()
                .filter(|&p| p < plates.len())
            else {
                continue;
            };
            match by_plate.iter_mut().find(|(k, _)| *k == p) {
                Some((_, list)) => list.push(i),
                None => by_plate.push((p, vec![i])),
            }
        }
        let mut out = Vec::new();
        for (p, list) in by_plate {
            // split by acquisition only when a field of a well repeats in another one
            let mut seen = std::collections::HashMap::new();
            let repeated = list.iter().any(|&i| {
                let a = value(i, "acquisition");
                seen.insert((value(i, "well"), value(i, "field")), a)
                    .is_some_and(|b| b != a)
            });
            let mut parts: Vec<(Option<i64>, Vec<usize>)> = Vec::new();
            for &i in &list {
                let a = repeated.then(|| value(i, "acquisition").unwrap_or(0));
                match parts.iter_mut().find(|(k, _)| *k == a) {
                    Some((_, l)) => l.push(i),
                    None => parts.push((a, vec![i])),
                }
            }
            let plate = &plates[p];
            for (a, images) in parts {
                let mut wells: Vec<ozp::Well> = plate
                    .wells
                    .iter()
                    .map(|w| ozp::Well {
                        path: w.name.clone(),
                        name: w.name.clone(),
                        row: w.row,
                        column: w.column,
                        fields: Vec::new(),
                    })
                    .collect();
                let mut at: Vec<Vec<usize>> = vec![Vec::new(); wells.len()];
                for i in images {
                    let Some(wi) = value(i, "well")
                        .and_then(|w| usize::try_from(w).ok())
                        .filter(|&w| w < wells.len())
                    else {
                        continue;
                    };
                    wells[wi].fields.push(ozp::Field {
                        path: value(i, "field").unwrap_or(0).to_string(),
                        acquisition: value(i, "acquisition"),
                    });
                    at[wi].push(i);
                }
                out.push(Plate {
                    name: Some(plate.name.clone()).filter(|n| !n.is_empty()),
                    rows: plate.row_names.clone(),
                    columns: plate.column_names.clone(),
                    wells,
                    acquisitions: plate
                        .acquisitions
                        .iter()
                        .map(|q| ozp::Acquisition {
                            id: q.id,
                            name: Some(q.name.clone()).filter(|n| !n.is_empty()),
                        })
                        .collect(),
                    acquisition: a,
                    index: Some(p),
                    source: PlateSource::File(file.clone(), at),
                });
            }
        }
        out
    }

    /// Where an NGFF plate is (None for a file's plate).
    pub fn location(&self) -> Option<&Location> {
        match &self.source {
            PlateSource::Zarr(loc) => Some(loc),
            PlateSource::File(..) => None,
        }
    }

    /// Well `well`'s NGFF 0.6 scene, if it has one (read once, then given to
    /// [`Plate::field`] for each of its fields); None for a file's plate.
    pub fn well_scene(&self, well: usize) -> Option<Scene> {
        match &self.source {
            PlateSource::Zarr(loc) => Scene::read(&loc.child(&self.wells.get(well)?.path)),
            PlateSource::File(..) => None,
        }
    }

    /// The index in the file of field `field` of well `well` (a file's plate).
    pub fn image_index(&self, well: usize, field: usize) -> Option<usize> {
        match &self.source {
            PlateSource::File(_, at) => at.get(well)?.get(field).copied(),
            PlateSource::Zarr(_) => None,
        }
    }

    /// Field `field` (its place in the well's list) of well `well`, as an image; `scene`
    /// is the well's scene when the caller has read it ([`Plate::well_scene`]). An NGFF
    /// field is named "<well> field <path>"; a file's field keeps its image's name. Its
    /// `rel` is the field's path.
    pub fn field(&self, well: usize, field: usize, scene: Option<&Scene>) -> Result<Image> {
        let w = self.wells.get(well).ok_or_else(|| {
            err(
                ErrorKind::Argument,
                format!("well {well} of a plate with {} wells", self.wells.len()),
            )
        })?;
        let f = w.fields.get(field).ok_or_else(|| {
            err(
                ErrorKind::Argument,
                format!(
                    "field {field} of well {}, which has {}",
                    w.name,
                    w.fields.len()
                ),
            )
        })?;
        match &self.source {
            PlateSource::Zarr(loc) => Image::from_zarr(
                &loc.child(&w.path),
                &f.path,
                &format!("{} field {}", w.name, f.path),
                scene,
            ),
            PlateSource::File(file, at) => {
                let mut image = Image::from_file(file, at[well][field])?;
                image.rel = f.path.clone();
                Ok(image)
            }
        }
    }

    /// The grid's size: (rows, columns), at least as large as every well's indices.
    pub fn grid(&self) -> (usize, usize) {
        let r = self.wells.iter().map(|w| w.row + 1).max().unwrap_or(0);
        let c = self.wells.iter().map(|w| w.column + 1).max().unwrap_or(0);
        (self.rows.len().max(r), self.columns.len().max(c))
    }

    /// The most fields any well has.
    pub fn field_count(&self) -> usize {
        self.wells.iter().map(|w| w.fields.len()).max().unwrap_or(0)
    }

    /// The (well, field) of the `k`-th field, counting well by well.
    pub fn well_field(&self, k: usize) -> Option<(usize, usize)> {
        let mut k = k;
        for (w, well) in self.wells.iter().enumerate() {
            if k < well.fields.len() {
                return Some((w, k));
            }
            k -= well.fields.len();
        }
        None
    }

    /// The name [`Plate::field`] gives field `field` of well `well`, without opening it.
    pub fn field_name(&self, well: usize, field: usize) -> Option<String> {
        let w = self.wells.get(well)?;
        let f = w.fields.get(field)?;
        Some(match &self.source {
            PlateSource::Zarr(_) => format!("{} field {}", w.name, f.path),
            PlateSource::File(file, at) => file.images()[at[well][field]].name.clone(),
        })
    }
}

/// What a path holds, as microgate's model sees it: the one open for every caller (the
/// Python binding, a viewer), so each tells a store from a file the same way.
pub enum Dataset {
    /// One OME-Zarr image (a folder, or a `.zip` / `.ozx` holding the image).
    Image(Image),
    /// An NGFF plate.
    Plate(Plate),
    /// An OME-Zarr well or collection (bioformats2raw, NGFF 0.6), with its members.
    Group(Group),
    /// A file in one of the microscopes' own formats, opened through micro-reader: its
    /// images by [`Image::from_file`], and the plates it describes ([`Plate::of_file`]).
    File { file: Arc<File>, plates: Vec<Plate> },
}

impl Dataset {
    /// The number of images, in the order [`Dataset::image`] gives them: one for an
    /// image, a group's members, a plate's fields well by well, a file's images (its
    /// attachments and the images on its plates included).
    pub fn len(&self) -> usize {
        match self {
            Dataset::Image(_) => 1,
            Dataset::Plate(p) => p.wells.iter().map(|w| w.fields.len()).sum(),
            Dataset::Group(g) => g.members.len(),
            Dataset::File { file, .. } => file.images().len(),
        }
    }

    /// Whether it holds no image.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Image `k`'s name, without opening it.
    pub fn name(&self, k: usize) -> Option<String> {
        match self {
            Dataset::Image(im) => (k == 0).then(|| im.name.clone()),
            Dataset::Plate(p) => {
                let (w, f) = p.well_field(k)?;
                p.field_name(w, f)
            }
            Dataset::Group(g) => g.members.get(k).map(|(_, name)| name.clone()),
            Dataset::File { file, .. } => file.images().get(k).map(|i| i.name.clone()),
        }
    }

    /// Image `k` (see [`Dataset::len`] for the order). A file's image micro-reader cannot
    /// read yet is refused, with why.
    pub fn image(&self, k: usize) -> Result<Image> {
        let out_of = || {
            err(
                ErrorKind::Argument,
                format!("image {k} of {} images", self.len()),
            )
        };
        match self {
            Dataset::Image(im) if k == 0 => Ok(im.clone()),
            Dataset::Image(_) => Err(out_of()),
            Dataset::Plate(p) => {
                let (w, f) = p.well_field(k).ok_or_else(out_of)?;
                p.field(w, f, p.well_scene(w).as_ref())
            }
            Dataset::Group(g) => g.image(k),
            Dataset::File { file, .. } => Image::from_file(file, k),
        }
    }

    /// The plates it holds: an NGFF plate, or those a file describes.
    pub fn plates(&self) -> Vec<&Plate> {
        match self {
            Dataset::Plate(p) => vec![p],
            Dataset::File { plates, .. } => plates.iter().collect(),
            _ => Vec::new(),
        }
    }
}

/// Whether `path` is a file (or folder) in one of the microscopes' own formats rather than
/// an OME-Zarr store: not a `.zip` / `.ozx`, and not a folder holding OME-Zarr metadata.
pub fn is_original(path: &std::path::Path) -> bool {
    let zipped = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("zip") || e.eq_ignore_ascii_case("ozx"));
    !zipped && path.exists() && !crate::is_ome_zarr(path)
}

/// Images of an OME-Zarr group that belong together: a well's fields ("field 0", ...)
/// or a bioformats2raw collection's series ("series 0", ...).
pub struct Group {
    pub location: Location,
    /// [`NodeKind::Well`](ozp::NodeKind::Well) or
    /// [`NodeKind::Collection`](ozp::NodeKind::Collection).
    pub kind: ozp::NodeKind,
    /// (path below the group, name) of each member, in order.
    pub members: Vec<(String, String)>,
    /// The group's NGFF 0.6 scene, if it has one (it places the members).
    pub scene: Option<Scene>,
}

impl Group {
    /// The group at `loc`, or None when it is not a well or a collection, or holds no
    /// member.
    pub fn read(loc: &Location) -> Option<Group> {
        let members = ozp::members(loc)?;
        Some(Group {
            kind: ozp::NodeKind::at(loc).ok()?,
            scene: Scene::read(loc),
            location: loc.clone(),
            members,
        })
    }

    /// Member `k` as an image.
    pub fn image(&self, k: usize) -> Result<Image> {
        let (rel, name) = self.members.get(k).ok_or_else(|| {
            err(
                ErrorKind::Argument,
                format!("member {k} of a group of {}", self.members.len()),
            )
        })?;
        Image::from_zarr(&self.location, rel, name, self.scene.as_ref())
    }
}
