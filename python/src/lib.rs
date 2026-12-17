//! microgate in Python (Workplan MG3, decisions MG-1 = b and MG-3 = b): open whatever a
//! path holds as microgate's one model, and read regions into NumPy, all in Rust.
//!
//! The objects are built by Rust and read-only: a dataset, its images (named axes with
//! kinds and units, levels with shapes and matrices, channels, a role), its plates and
//! wells. A read fills a NumPy array the binding allocates, without Python's lock, on
//! the reader's own threads. Nothing is parsed again in Python. [`edit`] edits a stored
//! OME-Zarr's metadata in place, by ome-zarr-pyramid's rules.

use std::sync::{Arc, OnceLock};

use microgate::arrays::{self, Out, SourceRef};
use microgate::model;
use microgate::ozp::{Location, Window};
use microgate::{Error, ErrorKind, OpenOptions};
use pyo3::buffer::PyBuffer;
use pyo3::create_exception;
use pyo3::exceptions::{
    PyException, PyFileNotFoundError, PyIndexError, PyKeyError, PyOSError, PyTypeError,
    PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySlice, PyTuple};
use serde_json::Value;

create_exception!(
    microgate_rs,
    MicrogateError,
    PyException,
    "A file or store microgate cannot read: malformed, truncated, unsupported, or over a memory limit."
);

/// micro-reader's error as the Python exception that fits it.
fn fail(e: Error) -> PyErr {
    let m = e.message;
    match e.kind {
        ErrorKind::NotFound => PyFileNotFoundError::new_err(m),
        ErrorKind::Io => PyOSError::new_err(m),
        ErrorKind::Argument => PyValueError::new_err(m),
        ErrorKind::Key => PyKeyError::new_err(m),
        ErrorKind::Type => PyTypeError::new_err(m),
        _ => MicrogateError::new_err(m),
    }
}

fn read_fail(e: arrays::ReadError) -> PyErr {
    MicrogateError::new_err(e.to_string())
}

/// A string as Python writes it in a repr.
fn q(s: &str) -> String {
    format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'"))
}

/// An optional value as Python writes it in a repr.
fn qo(s: &Option<String>) -> String {
    s.as_deref().map_or("None".to_string(), q)
}

/// A sequence as a Python tuple.
fn qt<T: ToString>(items: &[T]) -> String {
    let parts: Vec<String> = items.iter().map(T::to_string).collect();
    if parts.len() == 1 {
        format!("({},)", parts[0])
    } else {
        format!("({})", parts.join(", "))
    }
}

fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// A JSON value as the Python value it reads as.
fn json_to_py<'py>(py: Python<'py>, v: &Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match v {
        Value::Null => py.None().into_bound(py),
        Value::Bool(b) => b.into_pyobject(py)?.to_owned().into_any(),
        Value::Number(n) => match (n.as_i64(), n.as_f64()) {
            (Some(i), _) => i.into_pyobject(py)?.into_any(),
            (None, Some(f)) => f.into_pyobject(py)?.into_any(),
            _ => py.None().into_bound(py),
        },
        Value::String(s) => s.into_pyobject(py)?.into_any(),
        Value::Array(a) => {
            let items = a
                .iter()
                .map(|x| json_to_py(py, x))
                .collect::<PyResult<Vec<_>>>()?;
            PyList::new(py, items)?.into_any()
        }
        Value::Object(o) => {
            let d = PyDict::new(py);
            for (k, x) in o {
                d.set_item(k, json_to_py(py, x)?)?;
            }
            d.into_any()
        }
    })
}

// -- opening --------------------------------------------------------------------------------

/// micro-reader's open options, each left at micro-reader's default unless given.
#[allow(clippy::too_many_arguments)]
fn options(
    mosaic: Option<bool>,
    plates: Option<bool>,
    multifile: Option<bool>,
    independent_files: Option<bool>,
    all_resolutions: Option<bool>,
    rename: Option<Vec<(String, String)>>,
    backend: Option<String>,
) -> OpenOptions {
    let mut o = OpenOptions::default();
    if let Some(v) = mosaic {
        o.mosaic = v;
    }
    if let Some(v) = plates {
        o.plates = v;
    }
    if let Some(v) = multifile {
        o.multifile = v;
    }
    if let Some(v) = independent_files {
        o.independent_files = v;
    }
    if let Some(v) = all_resolutions {
        o.all_resolutions = v;
    }
    if let Some(v) = rename {
        o.rename = v;
    }
    if backend.is_some() {
        o.backend = backend;
    }
    o
}

/// One gate to every format: the files it opens share one reader's cache and threads,
/// and, given ``memory`` (bytes), one memory budget for reading, shared out between
/// micro-reader's decoding and its cache (decision MG-2 = a). micro-reader's limits are
/// the process's: use one gate with a budget per process.
#[pyclass(frozen, module = "microgate_rs", name = "Gate")]
struct Gate {
    gate: microgate::Gate,
    threads: usize,
}

#[pymethods]
impl Gate {
    #[new]
    #[pyo3(signature = (memory=None, threads=None))]
    fn new(memory: Option<usize>, threads: Option<usize>) -> PyResult<Self> {
        let threads = threads.unwrap_or_else(default_threads);
        if threads == 0 {
            return Err(PyValueError::new_err("threads: at least 1"));
        }
        let gate = match memory {
            Some(bytes) => microgate::Gate::with_budget(bytes, threads),
            None => microgate::Gate::default(),
        };
        Ok(Self { gate, threads })
    }

    /// The threads a read uses.
    #[getter]
    fn threads(&self) -> usize {
        self.threads
    }

    /// How the memory budget is shared out now (bytes: ``decode``, ``cache``,
    /// ``margin``), or None for a gate without a budget.
    #[getter]
    fn shares<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(s) = self.gate.shares() else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("decode", s.decode)?;
        d.set_item("cache", s.cache)?;
        d.set_item("margin", s.margin)?;
        Ok(Some(d))
    }

    /// Open whatever ``path`` holds (see the module's ``open``).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (path, *, mosaic=None, plates=None, multifile=None,
                        independent_files=None, all_resolutions=None, rename=None, backend=None))]
    fn open(
        &self,
        py: Python<'_>,
        path: std::path::PathBuf,
        mosaic: Option<bool>,
        plates: Option<bool>,
        multifile: Option<bool>,
        independent_files: Option<bool>,
        all_resolutions: Option<bool>,
        rename: Option<Vec<(String, String)>>,
        backend: Option<String>,
    ) -> PyResult<Dataset> {
        let o = options(
            mosaic,
            plates,
            multifile,
            independent_files,
            all_resolutions,
            rename,
            backend,
        );
        let gate = &self.gate;
        let ds = py.detach(|| gate.open_dataset(&path, o)).map_err(fail)?;
        Ok(Dataset {
            shared: Arc::new(Shared::new(ds)),
            path: path.display().to_string(),
            threads: self.threads,
        })
    }

    fn __repr__(&self) -> String {
        match self.gate.shares() {
            Some(s) => format!(
                "Gate(threads={}, decode={}, cache={}, margin={})",
                self.threads, s.decode, s.cache, s.margin
            ),
            None => format!("Gate(threads={})", self.threads),
        }
    }
}

/// The process's default gate: micro-reader's own limits, every CPU.
fn default_gate() -> &'static Gate {
    static GATE: OnceLock<Gate> = OnceLock::new();
    GATE.get_or_init(|| Gate {
        gate: microgate::Gate::default(),
        threads: default_threads(),
    })
}

/// Open whatever ``path`` holds, with the default gate: an OME-Zarr image (a folder, or a
/// ``.zip`` / ``.ozx``), an NGFF plate, an OME-Zarr well or collection, or a file in one
/// of the microscopes' own formats (every format micro-reader reads). The keywords are
/// micro-reader's open options, for files; left out, micro-reader's defaults.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (path, *, mosaic=None, plates=None, multifile=None,
                    independent_files=None, all_resolutions=None, rename=None, backend=None))]
fn open(
    py: Python<'_>,
    path: std::path::PathBuf,
    mosaic: Option<bool>,
    plates: Option<bool>,
    multifile: Option<bool>,
    independent_files: Option<bool>,
    all_resolutions: Option<bool>,
    rename: Option<Vec<(String, String)>>,
    backend: Option<String>,
) -> PyResult<Dataset> {
    default_gate().open(
        py,
        path,
        mosaic,
        plates,
        multifile,
        independent_files,
        all_resolutions,
        rename,
        backend,
    )
}

// -- editing --------------------------------------------------------------------------------

/// A Python value as JSON: None, bool, int, float, str, and lists, tuples and str-keyed
/// dicts of them (NumPy's scalars too, as the numbers they hold).
fn py_to_json(v: &Bound<'_, PyAny>) -> PyResult<Value> {
    if v.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(b) = v.extract::<bool>() {
        return Ok(Value::Bool(b));
    }
    if let Ok(i) = v.extract::<i64>() {
        return Ok(Value::from(i));
    }
    if let Ok(u) = v.extract::<u64>() {
        return Ok(Value::from(u));
    }
    if let Ok(f) = v.extract::<f64>() {
        return serde_json::Number::from_f64(f)
            .map(Value::Number)
            .ok_or_else(|| PyValueError::new_err(format!("{f} is not a JSON number")));
    }
    if let Ok(s) = v.extract::<String>() {
        return Ok(Value::String(s));
    }
    if let Ok(d) = v.extract::<Bound<'_, PyDict>>() {
        let mut m = serde_json::Map::new();
        for (k, x) in d.iter() {
            let key = k
                .extract::<String>()
                .map_err(|_| PyTypeError::new_err(format!("a key must be a string, not {k}")))?;
            m.insert(key, py_to_json(&x)?);
        }
        return Ok(Value::Object(m));
    }
    if let Ok(l) = v.extract::<Bound<'_, PyList>>() {
        return l
            .iter()
            .map(|x| py_to_json(&x))
            .collect::<PyResult<_>>()
            .map(Value::Array);
    }
    if let Ok(t) = v.extract::<Bound<'_, PyTuple>>() {
        return t
            .iter()
            .map(|x| py_to_json(&x))
            .collect::<PyResult<_>>()
            .map(Value::Array);
    }
    Err(PyTypeError::new_err(format!(
        "{} cannot be stored in OME-Zarr's metadata",
        v.get_type().name()?
    )))
}

/// Edit the metadata of the OME-Zarr at ``path`` in place: an image in a local folder,
/// or every field of a plate there. The pixels are never touched. The rules and the
/// results are ome-zarr-pyramid's ``IO().update_metadata``:
///
/// - ``scales``: ``{axis: size}`` for level 0; every coarser level keeps its factor to
///   level 0, and its translation moves with it.
/// - ``units``: ``{axis: unit}``, a unit OME-Zarr knows for the axis' kind. A unit on
///   the channel axis is removed by every edit.
/// - ``channels``: ``{key: {field: value}}``, the key a channel's index (an int) or its
///   current label (a str); a colour as a name, hex or RGB, stored as ``RRGGBB``; a
///   window merged into the one there; a field given as None removed.
/// - ``windows``: ``"keep"``, ``"dtype"`` (the data type's range), ``"data"`` (each
///   channel's minimum and maximum on level 0), ``"auto"`` (its 0.1 and 99.9
///   percentiles on the coarsest level) or ``"none"`` (removed).
/// - ``ome_xml``: the OME-XML document to write beside the image; without it, a scale
///   or unit edit refreshes the sizes in the one there.
///
/// A zip is refused, as an NGFF RFC 8 store is. Returns the notes to report, one a
/// string. A refused edit raises ``ValueError`` and writes nothing for that image (a
/// plate keeps the fields edited before it).
#[pyfunction]
#[pyo3(signature = (path, *, scales=None, units=None, channels=None, windows="keep",
                    ome_xml=None))]
fn edit(
    py: Python<'_>,
    path: std::path::PathBuf,
    scales: Option<Bound<'_, PyDict>>,
    units: Option<Bound<'_, PyDict>>,
    channels: Option<Bound<'_, PyDict>>,
    windows: &str,
    ome_xml: Option<String>,
) -> PyResult<Vec<String>> {
    let mut e = microgate::Edit {
        windows: match windows {
            "keep" => microgate::Windows::Keep,
            "dtype" => microgate::Windows::Dtype,
            "data" => microgate::Windows::Data,
            "auto" => microgate::Windows::Auto,
            "none" => microgate::Windows::Remove,
            other => {
                return Err(PyValueError::new_err(format!(
                    "windows={other:?}: keep, dtype, data, auto or none"
                )))
            }
        },
        ..microgate::Edit::default()
    };
    if let Some(xml) = ome_xml {
        e.ome_xml = microgate::OmeXml::Write(xml);
    }
    for (axis, size) in scales.iter().flat_map(|d| d.iter()) {
        let size = size
            .extract::<f64>()
            .map_err(|_| PyTypeError::new_err(format!("scales[{axis}]: a number, not {size}")))?;
        e.scales.push((axis.extract::<String>()?, size));
    }
    for (axis, unit) in units.iter().flat_map(|d| d.iter()) {
        let unit = unit.extract::<String>().map_err(|_| {
            PyTypeError::new_err(format!("units[{axis}]: a unit's name, not {unit}"))
        })?;
        e.units.push((axis.extract::<String>()?, unit));
    }
    for (k, fields) in channels.iter().flat_map(|d| d.iter()) {
        let key = if k.extract::<bool>().is_ok() {
            None
        } else if let Ok(i) = k.extract::<usize>() {
            Some(microgate::ChannelKey::Index(i))
        } else if let Ok(s) = k.extract::<String>() {
            Some(microgate::ChannelKey::Label(s))
        } else {
            None
        };
        let key = key.ok_or_else(|| {
            PyTypeError::new_err(format!(
                "channels: a key is a channel's index (int) or label (str), not {k}"
            ))
        })?;
        let Value::Object(fields) = py_to_json(&fields)? else {
            return Err(PyTypeError::new_err(format!(
                "channels[{k}]: a dict of fields is needed"
            )));
        };
        e.channels.push((key, fields));
    }
    py.detach(|| microgate::edit(&path, &e))
        .map(|done| done.into_iter().flat_map(|d| d.warnings).collect())
        .map_err(fail)
}

// -- the dataset ----------------------------------------------------------------------------

/// A dataset and its images as they are built, each built once: building a file's image
/// has micro-reader parse its metadata (7 ms for a CZI image), and a plate's fields are
/// asked for again and again.
struct Shared {
    ds: model::Dataset,
    images: Vec<OnceLock<Arc<model::Image>>>,
}

impl Shared {
    fn new(ds: model::Dataset) -> Self {
        let images = (0..ds.len()).map(|_| OnceLock::new()).collect();
        Self { ds, images }
    }

    /// Image `k`, built the first time it is asked for (a refusal is not kept).
    fn image(&self, k: usize) -> microgate::Result<Arc<model::Image>> {
        if let Some(im) = self.images[k].get() {
            return Ok(im.clone());
        }
        let im = Arc::new(self.ds.image(k)?);
        Ok(self.images[k].get_or_init(|| im).clone())
    }

    /// Whether image `k` is a file's label or overview picture.
    fn attachment(&self, k: usize) -> bool {
        match &self.ds {
            model::Dataset::File { file, .. } => file.images()[k].attachment,
            _ => false,
        }
    }
}

/// What a path holds: a sequence of images (``len``, ``[k]``, ``names``) and its
/// plates. ``kind`` is "image", "plate", "group" (a well or a collection) or "file".
#[pyclass(frozen, module = "microgate_rs", name = "Dataset", sequence)]
struct Dataset {
    shared: Arc<Shared>,
    path: String,
    threads: usize,
}

impl Dataset {
    fn ds(&self) -> &model::Dataset {
        &self.shared.ds
    }

    fn index(&self, k: isize) -> PyResult<usize> {
        let n = self.ds().len() as isize;
        let i = if k < 0 { k + n } else { k };
        if i < 0 || i >= n {
            return Err(PyIndexError::new_err(format!("image {k} of {n} images")));
        }
        Ok(i as usize)
    }
}

#[pymethods]
impl Dataset {
    #[getter]
    fn kind(&self) -> &'static str {
        match self.ds() {
            model::Dataset::Image(_) => "image",
            model::Dataset::Plate(_) => "plate",
            model::Dataset::Group(_) => "group",
            model::Dataset::File { .. } => "file",
        }
    }

    /// The path it was opened from.
    #[getter]
    fn path(&self) -> &str {
        &self.path
    }

    /// micro-reader's name of a file's format, "ome-zarr" for a store.
    #[getter]
    fn format(&self) -> String {
        match self.ds() {
            model::Dataset::File { file, .. } => file.format().to_string(),
            _ => "ome-zarr".to_string(),
        }
    }

    /// Every image's name, in order, without opening them.
    #[getter]
    fn names(&self) -> Vec<String> {
        (0..self.ds().len())
            .map(|k| self.ds().name(k).unwrap_or_default())
            .collect()
    }

    fn __len__(&self) -> usize {
        self.ds().len()
    }

    /// Image ``k``: one for an image, a group's members, a plate's fields well by well,
    /// a file's images. A file's image micro-reader cannot read yet is refused, with why.
    fn __getitem__(&self, py: Python<'_>, k: isize) -> PyResult<Image> {
        let k = self.index(k)?;
        let shared = &self.shared;
        let image = py.detach(|| shared.image(k)).map_err(fail)?;
        Ok(Image::new(image, shared.attachment(k), self.threads))
    }

    /// The plates it holds: an NGFF plate, or those a file describes.
    #[getter]
    fn plates(&self) -> Vec<Plate> {
        (0..self.ds().plates().len())
            .map(|p| Plate {
                shared: self.shared.clone(),
                p,
                threads: self.threads,
            })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "Dataset({}, kind={}, images={}, plates={})",
            q(&self.path),
            q(self.kind()),
            self.ds().len(),
            self.ds().plates().len()
        )
    }
}

// -- images ---------------------------------------------------------------------------------

/// One axis: its name, its NGFF kind ("space", "time", "channel" or None) and unit.
#[pyclass(frozen, module = "microgate_rs", name = "Axis", get_all)]
struct Axis {
    name: String,
    kind: Option<String>,
    unit: Option<String>,
}

#[pymethods]
impl Axis {
    fn __repr__(&self) -> String {
        format!(
            "Axis({}, kind={}, unit={})",
            q(&self.name),
            qo(&self.kind),
            qo(&self.unit)
        )
    }
}

/// One channel as the image gives it: ``label``, ``color`` (as stored), ``window``
/// (``start``, ``end``, ``min``, ``max`` as stored, or None) and ``active``.
#[pyclass(frozen, module = "microgate_rs", name = "Channel")]
struct Channel {
    label: Option<String>,
    color: Option<String>,
    window: Option<Window>,
    active: Option<bool>,
}

#[pymethods]
impl Channel {
    #[getter]
    fn label(&self) -> Option<String> {
        self.label.clone()
    }

    #[getter]
    fn color(&self) -> Option<String> {
        self.color.clone()
    }

    #[getter]
    fn active(&self) -> Option<bool> {
        self.active
    }

    #[getter]
    fn window<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(w) = &self.window else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("start", w.start)?;
        d.set_item("end", w.end)?;
        d.set_item("min", w.min)?;
        d.set_item("max", w.max)?;
        Ok(Some(d))
    }

    fn __repr__(&self) -> String {
        format!("Channel({}, color={})", qo(&self.label), qo(&self.color))
    }
}

/// One image (decision MG-3 = b): named axes, levels finest first, channels, a role
/// ("image" or "label"). ``image[key]`` reads level 0 as ``image.levels[0][key]`` does.
#[pyclass(frozen, module = "microgate_rs", name = "Image")]
struct Image {
    im: Arc<model::Image>,
    attachment: bool,
    threads: usize,
}

impl Image {
    fn new(im: Arc<model::Image>, attachment: bool, threads: usize) -> Self {
        Self {
            im,
            attachment,
            threads,
        }
    }

    fn level(&self, l: usize) -> PyResult<Level> {
        if l >= self.im.levels.len() {
            return Err(PyIndexError::new_err(format!(
                "level {l} of an image with {} levels",
                self.im.levels.len()
            )));
        }
        Ok(Level {
            im: self.im.clone(),
            l,
            threads: self.threads,
        })
    }
}

#[pymethods]
impl Image {
    #[getter]
    fn name(&self) -> String {
        self.im.name.clone()
    }

    /// Where it is below what was opened: a path below an OME-Zarr group ("0",
    /// "A/1/0"), or its index in a file.
    #[getter]
    fn rel(&self) -> String {
        self.im.rel.clone()
    }

    #[getter]
    fn role(&self) -> &'static str {
        match self.im.role {
            model::Role::Image => "image",
            model::Role::Label => "label",
        }
    }

    /// A file's label or overview picture, set apart from its images.
    #[getter]
    fn attachment(&self) -> bool {
        self.attachment
    }

    /// The NGFF version ("0.4", "0.5", "0.6"), or "<format> (micro-reader)" for a file.
    #[getter]
    fn version(&self) -> String {
        self.im.version.clone()
    }

    #[getter]
    fn axes(&self) -> Vec<Axis> {
        self.im
            .axes
            .iter()
            .map(|a| Axis {
                name: a.name.clone(),
                kind: a.kind.clone(),
                unit: a.unit.clone(),
            })
            .collect()
    }

    /// The axes' names, in order.
    #[getter]
    fn dims(&self) -> Vec<String> {
        self.im.axis_names()
    }

    /// The finest level's shape.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.im.shape())
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.im.axes.len()
    }

    /// NumPy's name of the element type.
    #[getter]
    fn dtype(&self) -> &'static str {
        self.im.levels[0].array.dtype().name()
    }

    #[getter]
    fn levels(&self) -> PyResult<Vec<Level>> {
        (0..self.im.levels.len()).map(|l| self.level(l)).collect()
    }

    #[getter]
    fn channels(&self) -> Vec<Channel> {
        self.im
            .omero
            .channels
            .iter()
            .map(|c| Channel {
                label: c.label.clone(),
                color: c.color.clone(),
                window: c.window,
                active: c.active,
            })
            .collect()
    }

    /// The channel axis's index, if the image has one.
    #[getter]
    fn channel_axis(&self) -> Option<usize> {
        self.im.channel_axis()
    }

    /// The rendering block's other settings: ``model`` ("color" / "greyscale"),
    /// ``default_z`` and ``default_t`` (the planes it opens on), each None when not given.
    #[getter]
    fn rendering<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let o = &self.im.omero;
        let d = PyDict::new(py);
        d.set_item("model", o.model.clone())?;
        d.set_item("default_z", o.default_z)?;
        d.set_item("default_t", o.default_t)?;
        Ok(d)
    }

    /// NGFF 0.6: the image's own coordinate system.
    #[getter]
    fn system(&self) -> Option<String> {
        self.im.system.clone()
    }

    /// NGFF 0.6: its transformations into other coordinate systems, as stored.
    #[getter]
    fn edges<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        self.im
            .edges
            .iter()
            .map(|t| json_to_py(py, &t.to_json()))
            .collect()
    }

    /// A file's index values ("plate", "well", "field", "series", ...).
    #[getter]
    fn index<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.im.index {
            d.set_item(k, v)?;
        }
        Ok(d)
    }

    /// Where an OME-Zarr image is (a folder, or a place in a zip); None for a file's.
    #[getter]
    fn location(&self) -> Option<String> {
        self.im.location.as_ref().map(Location::label)
    }

    /// Level ``level``'s region, by axis name: ``image.read(z=3, y=slice(0, 512))``;
    /// axes not named are read whole.
    #[pyo3(signature = (level=0, **selection))]
    fn read<'py>(
        &self,
        py: Python<'py>,
        level: usize,
        selection: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.level(level)?.read(py, selection)
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.level(0)?.__getitem__(py, key)
    }

    fn __repr__(&self) -> String {
        let dims: Vec<String> = self.im.axis_names().iter().map(|d| q(d)).collect();
        format!(
            "Image({}, dims={}, shape={}, dtype={}, levels={}, role={})",
            q(&self.im.name),
            qt(&dims),
            qt(self.im.shape()),
            q(self.dtype()),
            self.im.levels.len(),
            q(self.role())
        )
    }
}

/// One resolution level: its shape, its matrix from array index to world coordinates,
/// and its pixels by NumPy indexing (``level[0, :, 100:200, ::4]``).
#[pyclass(frozen, module = "microgate_rs", name = "Level")]
struct Level {
    im: Arc<model::Image>,
    l: usize,
    threads: usize,
}

impl Level {
    fn array(&self) -> &SourceRef {
        &self.im.levels[self.l].array
    }

    /// Read `start .. stop` by `step` into a new array of the region's shape, then drop
    /// the axes in `dropped` (indexed by an integer).
    fn read_region<'py>(
        &self,
        py: Python<'py>,
        start: Vec<u64>,
        stop: Vec<u64>,
        step: Vec<u64>,
        dropped: &[bool],
    ) -> PyResult<Bound<'py, PyAny>> {
        let src: SourceRef = if step.iter().all(|&s| s == 1) {
            self.array().clone()
        } else {
            arrays::sliced(self.array().clone(), &start, &stop, &step).map_err(read_fail)?
        };
        let (start, stop) = if step.iter().all(|&s| s == 1) {
            (start, stop)
        } else {
            (vec![0; src.shape().len()], src.shape().to_vec())
        };
        let shape: Vec<u64> = start.iter().zip(&stop).map(|(a, b)| b - a).collect();
        let dtype = src.dtype();
        let numpy = py.import("numpy")?;
        let out = numpy.getattr("empty")?.call1((
            PyTuple::new(py, shape.iter().map(|&n| n as usize))?,
            dtype.name(),
        ))?;
        if shape.iter().all(|&n| n > 0) {
            let flat = out
                .call_method1("reshape", (-1,))?
                .call_method1("view", (numpy.getattr("uint8")?,))?;
            let buf = PyBuffer::<u8>::get(&flat)?;
            let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
            let threads = self.threads;
            py.detach(|| {
                // SAFETY: the buffer of the array allocated above, C-contiguous, `len`
                // bytes, held by `buf` until the read returns, and written by it alone
                let bytes = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
                let o = Out::new(bytes, &shape, &vec![0; shape.len()], dtype)?;
                src.read_into(&start, &stop, &o, threads)
            })
            .map_err(read_fail)?;
            drop(buf);
        }
        if dropped.iter().any(|&d| d) {
            let kept: Vec<usize> = shape
                .iter()
                .zip(dropped)
                .filter(|(_, &d)| !d)
                .map(|(&n, _)| n as usize)
                .collect();
            return out.call_method1("reshape", (PyTuple::new(py, kept)?,));
        }
        Ok(out)
    }
}

/// Per axis (start, stop, step, dropped) for a NumPy key over `shape`: integers, slices
/// with a step of at least 1, and one Ellipsis.
type Region = (Vec<u64>, Vec<u64>, Vec<u64>, Vec<bool>);

fn region_of(key: &Bound<'_, PyAny>, shape: &[u64]) -> PyResult<Region> {
    let py = key.py();
    let items: Vec<Bound<'_, PyAny>> = match key.extract::<Bound<'_, PyTuple>>() {
        Ok(t) => t.iter().collect(),
        Err(_) => vec![key.clone()],
    };
    let n = shape.len();
    let ellipses = items.iter().filter(|k| k.is(py.Ellipsis())).count();
    if ellipses > 1 {
        return Err(PyIndexError::new_err("an index can only have one Ellipsis"));
    }
    let given = items.len() - ellipses;
    if given > n {
        return Err(PyIndexError::new_err(format!(
            "{given} indices for an array of {n} axes"
        )));
    }
    let mut expanded: Vec<Option<Bound<'_, PyAny>>> = Vec::with_capacity(n);
    for k in items {
        if k.is(py.Ellipsis()) {
            expanded.extend((0..n - given).map(|_| None));
        } else {
            expanded.push(Some(k));
        }
    }
    expanded.resize_with(n, || None);
    let (mut start, mut stop, mut step, mut dropped) = (vec![], vec![], vec![], vec![]);
    for (a, k) in expanded.into_iter().enumerate() {
        let len = shape[a];
        match k {
            None => {
                start.push(0);
                stop.push(len);
                step.push(1);
                dropped.push(false);
            }
            Some(k) => {
                if let Ok(s) = k.extract::<Bound<'_, PySlice>>() {
                    let ind = s.indices(len as isize)?;
                    if ind.step < 1 {
                        return Err(PyValueError::new_err(format!(
                            "axis {a}: a step of {} (only steps of 1 or more read)",
                            ind.step
                        )));
                    }
                    let (b, e) = (ind.start as u64, (ind.stop.max(ind.start)) as u64);
                    start.push(b);
                    stop.push(e);
                    step.push(ind.step as u64);
                    dropped.push(false);
                } else if let Ok(i) = k.extract::<i64>() {
                    let j = if i < 0 { i + len as i64 } else { i };
                    if j < 0 || j >= len as i64 {
                        return Err(PyIndexError::new_err(format!(
                            "index {i} is out of axis {a} of size {len}"
                        )));
                    }
                    start.push(j as u64);
                    stop.push(j as u64 + 1);
                    step.push(1);
                    dropped.push(true);
                } else {
                    return Err(PyTypeError::new_err(format!(
                        "axis {a}: an index must be an integer, a slice or ..., not {}",
                        k.get_type().name()?
                    )));
                }
            }
        }
    }
    Ok((start, stop, step, dropped))
}

#[pymethods]
impl Level {
    /// Its name: the array's path below the image, or its index in a file.
    #[getter]
    fn path(&self) -> String {
        self.im.levels[self.l].path.clone()
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.array().shape())
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.array().shape().len()
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.array().dtype().name()
    }

    /// What the store decodes at once (an OME-Zarr array's shard's inner chunk, else its
    /// chunk); None for a file's level.
    #[getter]
    fn unit(&self) -> Option<Vec<u64>> {
        self.im.levels[self.l].unit.clone()
    }

    /// How an OME-Zarr level is stored, read again from the store each time: a dict of
    /// zarr_format (2 or 3), chunks (what is decoded at once: a shard's inner chunk, else
    /// the chunk), shards (the shard's shape, or None without sharding) and metadata
    /// (the array's metadata as stored, as a dict). None for a file's level.
    #[getter]
    fn storage<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let im = &self.im;
        let l = self.l;
        let Some(st) = py.detach(|| im.storage(l)) else {
            return Ok(None);
        };
        let st = st.map_err(fail)?;
        let metadata: Value = serde_json::from_str(&st.metadata)
            .map_err(|e| MicrogateError::new_err(format!("the array's metadata: {e}")))?;
        let d = PyDict::new(py);
        d.set_item("zarr_format", st.zarr_format)?;
        match &st.inner {
            Some(inner) => {
                d.set_item("chunks", PyTuple::new(py, inner)?)?;
                d.set_item("shards", PyTuple::new(py, &st.chunks)?)?;
            }
            None => {
                d.set_item("chunks", PyTuple::new(py, &st.chunks)?)?;
                d.set_item("shards", py.None())?;
            }
        }
        d.set_item("metadata", json_to_py(py, &metadata)?)?;
        Ok(Some(d))
    }

    /// Array index to world coordinates as an affine: ``ndim`` rows of ``ndim + 1``, the
    /// last column the translation.
    #[getter]
    fn matrix(&self) -> Vec<Vec<f64>> {
        self.im.levels[self.l].matrix.rows()
    }

    /// The scale per axis when the matrix only scales and translates, else None.
    #[getter]
    fn scale(&self) -> Option<Vec<f64>> {
        let m = &self.im.levels[self.l].matrix;
        m.is_diagonal().then(|| m.diagonal())
    }

    /// Where index 0 lands, per axis.
    #[getter]
    fn translation(&self) -> Vec<f64> {
        self.im.levels[self.l].matrix.offset()
    }

    /// The region by axis name: ``level.read(z=3, y=slice(0, 512))``; axes not named are
    /// read whole.
    #[pyo3(signature = (**selection))]
    fn read<'py>(
        &self,
        py: Python<'py>,
        selection: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let names = self.im.axis_names();
        let mut key = Vec::with_capacity(names.len());
        if let Some(sel) = selection {
            for (k, _) in sel.iter() {
                let k: String = k.extract()?;
                if !names.contains(&k) {
                    let has: Vec<String> = names.iter().map(|n| q(n)).collect();
                    return Err(PyKeyError::new_err(format!(
                        "no axis {}; the image has {}",
                        q(&k),
                        qt(&has)
                    )));
                }
            }
        }
        for name in &names {
            let given = match selection {
                Some(sel) => sel.get_item(name)?,
                None => None,
            };
            key.push(given.unwrap_or_else(|| PySlice::full(py).into_any()));
        }
        self.__getitem__(py, PyTuple::new(py, key)?.as_any())
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (start, stop, step, dropped) = region_of(key, self.array().shape())?;
        self.read_region(py, start, stop, step, &dropped)
    }

    /// The whole level as a NumPy array (``numpy.asarray(level)``).
    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = copy;
        let n = self.ndim();
        let out = self.read_region(
            py,
            vec![0; n],
            self.array().shape().to_vec(),
            vec![1; n],
            &vec![false; n],
        )?;
        match dtype {
            Some(d) if !d.is_none() => out.call_method1("astype", (d,)),
            _ => Ok(out),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "Level({}, shape={}, dtype={})",
            q(&self.path()),
            qt(self.array().shape()),
            q(self.dtype())
        )
    }
}

// -- plates ---------------------------------------------------------------------------------

/// One field of a well: its path and, when the plate says, its acquisition.
#[pyclass(frozen, module = "microgate_rs", name = "Field", get_all)]
struct Field {
    path: String,
    acquisition: Option<i64>,
}

#[pymethods]
impl Field {
    fn __repr__(&self) -> String {
        let a = self
            .acquisition
            .map_or("None".to_string(), |a| a.to_string());
        format!("Field({}, acquisition={a})", q(&self.path))
    }
}

/// One well: its path in the plate ("A/1"; a file's well: its name), its name ("A1"),
/// its row and column indices, and its fields in order.
#[pyclass(frozen, module = "microgate_rs", name = "Well")]
struct Well {
    path: String,
    name: String,
    row: usize,
    column: usize,
    fields: Vec<(String, Option<i64>)>,
}

#[pymethods]
impl Well {
    #[getter]
    fn path(&self) -> String {
        self.path.clone()
    }

    #[getter]
    fn name(&self) -> String {
        self.name.clone()
    }

    #[getter]
    fn row(&self) -> usize {
        self.row
    }

    #[getter]
    fn column(&self) -> usize {
        self.column
    }

    #[getter]
    fn fields(&self) -> Vec<Field> {
        self.fields
            .iter()
            .map(|(path, acquisition)| Field {
                path: path.clone(),
                acquisition: *acquisition,
            })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!("Well({}, fields={})", q(&self.name), self.fields.len())
    }
}

/// A plate, from an NGFF store or from a file: rows, columns, wells with their fields,
/// acquisitions; ``field(well, k)`` opens a field as an image.
#[pyclass(frozen, module = "microgate_rs", name = "Plate")]
struct Plate {
    shared: Arc<Shared>,
    p: usize,
    threads: usize,
}

impl Plate {
    fn plate(&self) -> &model::Plate {
        self.shared.ds.plates()[self.p]
    }

    /// The dataset's index of field `k` of well `w`: an NGFF plate's fields well by well,
    /// a file's image.
    fn dataset_index(&self, w: usize, k: usize) -> PyResult<usize> {
        let p = self.plate();
        let well = &p.wells[w];
        if k >= well.fields.len() {
            return Err(PyValueError::new_err(format!(
                "field {k} of well {}, which has {}",
                well.name,
                well.fields.len()
            )));
        }
        Ok(match &self.shared.ds {
            model::Dataset::Plate(_) => {
                p.wells[..w].iter().map(|x| x.fields.len()).sum::<usize>() + k
            }
            _ => p
                .image_index(w, k)
                .ok_or_else(|| PyValueError::new_err(format!("field {k} of well {}", well.name)))?,
        })
    }

    /// A well given by its index, its name ("A1") or its path ("A/1").
    fn well_index(&self, well: &Bound<'_, PyAny>) -> PyResult<usize> {
        let p = self.plate();
        if let Ok(i) = well.extract::<usize>() {
            return if i < p.wells.len() {
                Ok(i)
            } else {
                Err(PyIndexError::new_err(format!(
                    "well {i} of a plate with {} wells",
                    p.wells.len()
                )))
            };
        }
        let s: String = well.extract()?;
        p.wells
            .iter()
            .position(|w| w.name == s || w.path == s)
            .ok_or_else(|| PyKeyError::new_err(format!("no well {s:?} on the plate")))
    }
}

#[pymethods]
impl Plate {
    #[getter]
    fn name(&self) -> Option<String> {
        self.plate().name.clone()
    }

    #[getter]
    fn rows(&self) -> Vec<String> {
        self.plate().rows.clone()
    }

    #[getter]
    fn columns(&self) -> Vec<String> {
        self.plate().columns.clone()
    }

    #[getter]
    fn wells(&self) -> Vec<Well> {
        self.plate()
            .wells
            .iter()
            .map(|w| Well {
                path: w.path.clone(),
                name: w.name.clone(),
                row: w.row,
                column: w.column,
                fields: w
                    .fields
                    .iter()
                    .map(|f| (f.path.clone(), f.acquisition))
                    .collect(),
            })
            .collect()
    }

    /// The plate's acquisitions as ``(id, name)``.
    #[getter]
    fn acquisitions(&self) -> Vec<(i64, Option<String>)> {
        self.plate()
            .acquisitions
            .iter()
            .map(|a| (a.id, a.name.clone()))
            .collect()
    }

    /// A file's plate split by acquisition: the acquisition this one holds.
    #[getter]
    fn acquisition(&self) -> Option<i64> {
        self.plate().acquisition
    }

    /// (rows, columns), at least as large as every well's indices.
    #[getter]
    fn grid(&self) -> (usize, usize) {
        self.plate().grid()
    }

    /// The most fields any well has.
    #[getter]
    fn field_count(&self) -> usize {
        self.plate().field_count()
    }

    /// Field ``k`` of ``well`` (its index, name "A1" or path "A/1"), as an image.
    #[pyo3(signature = (well, k=0))]
    fn field(&self, py: Python<'_>, well: &Bound<'_, PyAny>, k: usize) -> PyResult<Image> {
        let w = self.well_index(well)?;
        let i = self.dataset_index(w, k)?;
        let shared = &self.shared;
        let mut image = py.detach(|| shared.image(i)).map_err(fail)?;
        // a file's field is named by its path in the well, as model::Plate::field names it
        let path = &self.plate().wells[w].fields[k].path;
        if image.rel != *path {
            let mut im = (*image).clone();
            im.rel = path.clone();
            image = Arc::new(im);
        }
        Ok(Image::new(image, false, self.threads))
    }

    fn __repr__(&self) -> String {
        let p = self.plate();
        format!(
            "Plate({}, grid={:?}, wells={}, fields={})",
            qo(&p.name),
            p.grid(),
            p.wells.len(),
            p.field_count()
        )
    }
}

#[pymodule]
fn microgate_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("MicrogateError", m.py().get_type::<MicrogateError>())?;
    m.add_function(wrap_pyfunction!(open, m)?)?;
    m.add_function(wrap_pyfunction!(edit, m)?)?;
    m.add_class::<Gate>()?;
    m.add_class::<Dataset>()?;
    m.add_class::<Image>()?;
    m.add_class::<Level>()?;
    m.add_class::<Axis>()?;
    m.add_class::<Channel>()?;
    m.add_class::<Plate>()?;
    m.add_class::<Well>()?;
    m.add_class::<Field>()?;
    Ok(())
}
