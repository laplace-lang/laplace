//! NumPy's array files: `.npy`, and `.npz` (a zip of them).
//!
//! laplace reads them as data (`--data`, [`crate::stan_data`]) and writes
//! `.npz` draws (`laplace sample --output-format npz`). Both formats are
//! small: an `.npy` is a header and raw numbers, an `.npz` a zip whose
//! entries are `<name>.npy`. They are written here by hand, so the output
//! is the same bytes for the same run (no timestamps); only inflating an
//! `np.savez_compressed` file needs a crate.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum ArrayError {
    #[error("cannot read {path}: {source}")]
    Io { path: String, source: io::Error },

    #[error("{path}: {message}")]
    Format { path: String, message: String },
}

/// What kind of numbers an array holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Int,
    Uint,
    Float,
    Bool,
    /// Text, complex numbers, records, Python objects: never data here.
    Other,
}

/// An array's type and shape, from its header alone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrayInfo {
    pub name: String,
    /// NumPy's type string, e.g. `<f8`.
    pub descr: String,
    pub kind: Kind,
    /// Bytes per element.
    width: usize,
    big_endian: bool,
    fortran_order: bool,
    pub shape: Vec<usize>,
    /// Where the numbers start in the `.npy`.
    data_at: usize,
}

impl ArrayInfo {
    /// `(200, 4)`, as Python shows it.
    pub fn shape_text(&self) -> String {
        python_shape(&self.shape)
    }

    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// An array's numbers, in row-major order whatever the file's own order.
#[derive(Debug, Clone, PartialEq)]
pub enum Values {
    Int(Vec<i64>),
    Real(Vec<f64>),
}

/// Whether `path` is data as arrays: an `.npz`, or a directory (of `.npy`
/// files). Anything else is read as JSON.
pub fn is_array_data(path: &Path) -> bool {
    path.is_dir()
        || path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("npz"))
}

/// The named arrays of an `.npz` or of a directory of `.npy` files.
#[derive(Debug)]
pub struct Arrays {
    path: PathBuf,
    names: Vec<String>,
    /// `None`: a directory.
    zip: Option<Vec<ZipEntry>>,
}

#[derive(Debug, Clone)]
struct ZipEntry {
    name: String,
    deflated: bool,
    compressed: u64,
    size: u64,
    offset: u64,
}

/// How much of a stored entry is read to see its header.
const HEADER_READ: u64 = 1 << 16;

impl Arrays {
    pub fn open(path: &Path) -> Result<Self, ArrayError> {
        let io = |source| ArrayError::Io {
            path: path.display().to_string(),
            source,
        };
        if path.is_dir() {
            let mut names = vec![];
            for entry in std::fs::read_dir(path).map_err(io)? {
                let file = entry.map_err(io)?.path();
                if file.extension().is_some_and(|e| e == "npy") {
                    if let Some(stem) = file.file_stem().and_then(|s| s.to_str()) {
                        names.push(stem.to_string());
                    }
                }
            }
            names.sort();
            if names.is_empty() {
                return Err(ArrayError::Format {
                    path: path.display().to_string(),
                    message: "a directory of data needs one .npy file per variable, and it has \
                              none"
                        .to_string(),
                });
            }
            return Ok(Arrays {
                path: path.to_path_buf(),
                names,
                zip: None,
            });
        }
        let mut file = File::open(path).map_err(io)?;
        let mut entries = zip_entries(&mut file).map_err(|e| format_error(path, e))?;
        entries.retain(|e| e.name.ends_with(".npy"));
        let names = entries
            .iter()
            .map(|e| e.name.trim_end_matches(".npy").to_string())
            .collect();
        Ok(Arrays {
            path: path.to_path_buf(),
            names,
            zip: Some(entries),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// The file one array is in: the `.npz`, or its own `.npy`.
    pub fn file_of(&self, name: &str) -> PathBuf {
        match self.zip {
            Some(_) => self.path.clone(),
            None => self.path.join(format!("{name}.npy")),
        }
    }

    /// `name`'s type and shape; `None` if there is no such array.
    pub fn info(&self, name: &str) -> Result<Option<ArrayInfo>, ArrayError> {
        let Some(head) = self.bytes(name, Some(HEADER_READ))? else {
            return Ok(None);
        };
        parse_header(name, &head)
            .map(Some)
            .map_err(|message| self.error(name, message))
    }

    /// `name`'s numbers; `None` if there is no such array. An error for
    /// anything that is not plain numbers.
    pub fn read(&self, name: &str) -> Result<Option<(ArrayInfo, Values)>, ArrayError> {
        let Some(bytes) = self.bytes(name, None)? else {
            return Ok(None);
        };
        let info = parse_header(name, &bytes).map_err(|m| self.error(name, m))?;
        let values = numbers(&info, &bytes[info.data_at..]).map_err(|m| self.error(name, m))?;
        Ok(Some((info, values)))
    }

    fn error(&self, name: &str, message: String) -> ArrayError {
        ArrayError::Format {
            path: self.path.display().to_string(),
            message: format!("`{name}`: {message}"),
        }
    }

    /// An array's `.npy` bytes: all of them, or at least its header's when
    /// `limit` is given (a compressed entry is always read whole).
    fn bytes(&self, name: &str, limit: Option<u64>) -> Result<Option<Vec<u8>>, ArrayError> {
        let path = self.file_of(name);
        let io = |source| ArrayError::Io {
            path: path.display().to_string(),
            source,
        };
        let Some(i) = self.names.iter().position(|n| n == name) else {
            return Ok(None);
        };
        let mut file = File::open(&path).map_err(io)?;
        let mut out = vec![];
        let Some(entries) = &self.zip else {
            file.take(limit.unwrap_or(u64::MAX))
                .read_to_end(&mut out)
                .map_err(io)?;
            return Ok(Some(out));
        };
        let entry = &entries[i];
        // The local header repeats the name and has its own extra field.
        let mut local = [0u8; 30];
        file.seek(SeekFrom::Start(entry.offset)).map_err(io)?;
        file.read_exact(&mut local).map_err(io)?;
        if u32_at(&local, 0) != 0x0403_4b50 {
            return Err(self.error(name, "the zip is damaged".to_string()));
        }
        let skip = u16_at(&local, 26) as i64 + u16_at(&local, 28) as i64;
        file.seek(SeekFrom::Current(skip)).map_err(io)?;
        let wanted = match limit {
            Some(n) if !entry.deflated => n.min(entry.compressed),
            _ => entry.compressed,
        };
        file.take(wanted).read_to_end(&mut out).map_err(io)?;
        if (out.len() as u64) < wanted {
            return Err(self.error(name, "the file is cut short".to_string()));
        }
        if entry.deflated {
            out = miniz_oxide::inflate::decompress_to_vec_with_limit(&out, entry.size as usize)
                .map_err(|e| self.error(name, format!("cannot decompress it: {e}")))?;
        }
        Ok(Some(out))
    }
}

fn format_error(path: &Path, message: String) -> ArrayError {
    ArrayError::Format {
        path: path.display().to_string(),
        message,
    }
}

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().expect("four bytes"))
}

fn u64_at(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().expect("eight bytes"))
}

/// The zip's central directory.
fn zip_entries(file: &mut File) -> Result<Vec<ZipEntry>, String> {
    let not_zip = || "not an .npz (no zip directory)".to_string();
    let text = |e: io::Error| e.to_string();
    let len = file.seek(SeekFrom::End(0)).map_err(text)?;
    // The end record is the last 22 bytes plus a comment.
    let tail_len = len.min(22 + 65_535);
    file.seek(SeekFrom::Start(len - tail_len)).map_err(text)?;
    let mut tail = vec![];
    file.take(tail_len).read_to_end(&mut tail).map_err(text)?;
    let end = (0..=tail.len().checked_sub(22).ok_or_else(not_zip)?)
        .rev()
        .find(|&i| u32_at(&tail, i) == 0x0605_4b50)
        .ok_or_else(not_zip)?;
    let mut count = u16_at(&tail, end + 10) as u64;
    let mut size = u32_at(&tail, end + 12) as u64;
    let mut start = u32_at(&tail, end + 16) as u64;
    // Zip64: a locator just before the end record points at the real one.
    if end >= 20 && u32_at(&tail, end - 20) == 0x0706_4b50 {
        let mut record = [0u8; 56];
        file.seek(SeekFrom::Start(u64_at(&tail, end - 20 + 8)))
            .map_err(text)?;
        file.read_exact(&mut record).map_err(text)?;
        if u32_at(&record, 0) != 0x0606_4b50 {
            return Err(not_zip());
        }
        count = u64_at(&record, 32);
        size = u64_at(&record, 40);
        start = u64_at(&record, 48);
    }
    if start.checked_add(size).is_none_or(|e| e > len) {
        return Err(not_zip());
    }
    file.seek(SeekFrom::Start(start)).map_err(text)?;
    let mut dir = vec![];
    file.take(size).read_to_end(&mut dir).map_err(text)?;
    let damaged = || "the zip directory is damaged".to_string();
    let mut out = vec![];
    let mut at = 0usize;
    for _ in 0..count {
        if at + 46 > dir.len() || u32_at(&dir, at) != 0x0201_4b50 {
            return Err(damaged());
        }
        let method = u16_at(&dir, at + 10);
        let mut compressed = u32_at(&dir, at + 20) as u64;
        let mut size = u32_at(&dir, at + 24) as u64;
        let name_len = u16_at(&dir, at + 28) as usize;
        let extra_len = u16_at(&dir, at + 30) as usize;
        let comment_len = u16_at(&dir, at + 32) as usize;
        let mut offset = u32_at(&dir, at + 42) as u64;
        let name_at = at + 46;
        let extra_at = name_at + name_len;
        let next = extra_at + extra_len + comment_len;
        if next > dir.len() {
            return Err(damaged());
        }
        let name = String::from_utf8_lossy(&dir[name_at..extra_at]).into_owned();
        // The zip64 field holds, in this order, what did not fit.
        let extra = &dir[extra_at..extra_at + extra_len];
        let mut i = 0;
        while i + 4 <= extra.len() {
            let n = u16_at(extra, i + 2) as usize;
            let field = extra.get(i + 4..i + 4 + n).ok_or_else(damaged)?;
            if u16_at(extra, i) == 1 {
                let mut words = field
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|w| u64::from_le_bytes(*w));
                for value in [&mut size, &mut compressed, &mut offset] {
                    if *value == u32::MAX as u64 {
                        *value = words.next().ok_or_else(damaged)?;
                    }
                }
            }
            i += 4 + n;
        }
        let deflated = match method {
            0 => false,
            8 => true,
            m => {
                return Err(format!(
                    "`{name}` uses zip method {m}, which laplace cannot read"
                ))
            }
        };
        out.push(ZipEntry {
            name,
            deflated,
            compressed,
            size,
            offset,
        });
        at = next;
    }
    Ok(out)
}

/// An `.npy`'s header: `\x93NUMPY`, a version, a length, and a Python
/// dict literal with `descr`, `fortran_order` and `shape`.
fn parse_header(name: &str, bytes: &[u8]) -> Result<ArrayInfo, String> {
    let bad = || "not an .npy array".to_string();
    if bytes.len() < 12 || &bytes[..6] != b"\x93NUMPY" {
        return Err(bad());
    }
    let (len, at) = match bytes[6] {
        1 => (u16_at(bytes, 8) as usize, 10),
        2 | 3 => (u32_at(bytes, 8) as usize, 12),
        v => return Err(format!("its .npy version {v} is unknown")),
    };
    let data_at = at + len;
    let text = bytes
        .get(at..data_at)
        .and_then(|b| std::str::from_utf8(b).ok())
        .ok_or_else(bad)?;
    let value = |key: &str| -> Option<&str> {
        let i = text.find(&format!("'{key}'"))?;
        Some(
            text[i + key.len() + 2..]
                .trim_start()
                .strip_prefix(':')?
                .trim_start(),
        )
    };
    let descr = value("descr").ok_or_else(bad)?;
    let fortran_order = value("fortran_order").ok_or_else(bad)?.starts_with("True");
    let shape = value("shape")
        .and_then(|s| s.strip_prefix('(')?.split_once(')'))
        .ok_or_else(bad)?
        .0
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().map_err(|_| bad()))
        .collect::<Result<Vec<_>, _>>()?;
    // A record type is a list, `[('a', '<f8'), ...]`.
    let descr = match descr.strip_prefix('\'').and_then(|d| d.split_once('\'')) {
        Some((d, _)) => d.to_string(),
        None => "a record type".to_string(),
    };
    let (big_endian, rest) = match descr.as_bytes().first() {
        Some(b'>') => (true, &descr[1..]),
        Some(b'<' | b'|' | b'=') => (false, &descr[1..]),
        _ => (false, descr.as_str()),
    };
    let width: Option<usize> = rest.get(1..).and_then(|w| w.parse().ok());
    let (kind, width) = match (rest.as_bytes().first(), width) {
        (Some(b'i'), Some(w @ (1 | 2 | 4 | 8))) => (Kind::Int, w),
        (Some(b'u'), Some(w @ (1 | 2 | 4 | 8))) => (Kind::Uint, w),
        (Some(b'f'), Some(w @ (2 | 4 | 8))) => (Kind::Float, w),
        (Some(b'b'), Some(1)) => (Kind::Bool, 1),
        _ => (Kind::Other, 0),
    };
    Ok(ArrayInfo {
        name: name.to_string(),
        descr,
        kind,
        width,
        big_endian,
        fortran_order,
        shape,
        data_at,
    })
}

/// The array's numbers in row-major order.
fn numbers(info: &ArrayInfo, data: &[u8]) -> Result<Values, String> {
    if info.kind == Kind::Other {
        return Err(format!("its type is {}, not numbers", info.descr));
    }
    let n = info
        .shape
        .iter()
        .try_fold(1usize, |a, b| a.checked_mul(*b))
        .and_then(|n| n.checked_mul(info.width))
        .filter(|bytes| *bytes <= data.len())
        .ok_or("the file is cut short")?
        / info.width;
    let word = |i: usize| -> [u8; 8] {
        let mut w = [0u8; 8];
        let b = &data[i * info.width..(i + 1) * info.width];
        for (k, x) in b.iter().enumerate() {
            w[if info.big_endian {
                info.width - 1 - k
            } else {
                k
            }] = *x;
        }
        w
    };
    let order = row_major_positions(info);
    let at = |i: usize| order.as_ref().map_or(i, |o| o[i]);
    Ok(match info.kind {
        Kind::Float => Values::Real(
            (0..n)
                .map(|i| {
                    let w = word(at(i));
                    match info.width {
                        8 => f64::from_le_bytes(w),
                        4 => f32::from_le_bytes([w[0], w[1], w[2], w[3]]) as f64,
                        _ => half(u16::from_le_bytes([w[0], w[1]])),
                    }
                })
                .collect(),
        ),
        Kind::Uint | Kind::Bool => Values::Int(
            (0..n)
                .map(|i| {
                    let x = u64::from_le_bytes(word(at(i)));
                    i64::try_from(x).map_err(|_| format!("{x} is too large for an int"))
                })
                .collect::<Result<_, _>>()?,
        ),
        _ => {
            // Sign-extend from the element's own width.
            let shift = 64 - 8 * info.width as u32;
            Values::Int(
                (0..n)
                    .map(|i| (i64::from_le_bytes(word(at(i))) << shift) >> shift)
                    .collect(),
            )
        }
    })
}

/// For a column-major file: where each row-major element is. `None` when
/// the two orders agree.
fn row_major_positions(info: &ArrayInfo) -> Option<Vec<usize>> {
    if !info.fortran_order || info.shape.len() < 2 {
        return None;
    }
    let mut stride = vec![1usize; info.shape.len()];
    for d in 1..info.shape.len() {
        stride[d] = stride[d - 1] * info.shape[d - 1];
    }
    let mut index = vec![0usize; info.shape.len()];
    let mut out = Vec::with_capacity(info.len());
    for _ in 0..info.len() {
        out.push(index.iter().zip(&stride).map(|(i, s)| i * s).sum());
        for d in (0..index.len()).rev() {
            index[d] += 1;
            if index[d] < info.shape[d] {
                break;
            }
            index[d] = 0;
        }
    }
    Some(out)
}

/// An IEEE half-precision number.
fn half(bits: u16) -> f64 {
    let sign = if bits >> 15 == 1 { -1.0 } else { 1.0 };
    let exponent = ((bits >> 10) & 31) as i32;
    let fraction = (bits & 1023) as f64 / 1024.0;
    sign * match exponent {
        0 => fraction * 2f64.powi(-14),
        31 if fraction == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        e => (1.0 + fraction) * 2f64.powi(e - 15),
    }
}

/// `(4, 1000)`, `(4,)`, `()`.
pub fn python_shape(shape: &[usize]) -> String {
    match shape {
        [n] => format!("({n},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// A `float64` `.npy`'s header, padded to 64 bytes as NumPy pads it.
fn npy_header(shape: &[usize]) -> Vec<u8> {
    let mut dict = format!(
        "{{'descr': '<f8', 'fortran_order': False, 'shape': {}, }}",
        python_shape(shape)
    );
    while !(10 + dict.len() + 1).is_multiple_of(64) {
        dict.push(' ');
    }
    dict.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend((dict.len() as u16).to_le_bytes());
    out.extend(dict.as_bytes());
    out
}

/// Writes an `.npz`: stored (not compressed) entries in the order given,
/// dated 1980-01-01, so the same arrays are always the same bytes.
pub struct NpzWriter<W: Write + Seek> {
    out: W,
    at: u64,
    entries: Vec<Written>,
}

struct Written {
    name: String,
    crc: u32,
    size: u64,
    offset: u64,
}

/// A size or offset from here on needs zip64's wider fields.
const ZIP64: u64 = u32::MAX as u64;
/// 1980-01-01 in MS-DOS format, the earliest a zip can say.
const DATE: u16 = 0x21;

impl<W: Write + Seek> NpzWriter<W> {
    pub fn new(out: W) -> Self {
        NpzWriter {
            out,
            at: 0,
            entries: vec![],
        }
    }

    /// Add `<name>.npy`, `float64`, from its values in row-major order.
    pub fn array(
        &mut self,
        name: &str,
        shape: &[usize],
        values: impl Iterator<Item = f64>,
    ) -> io::Result<()> {
        let header = npy_header(shape);
        let count: usize = shape.iter().product();
        let size = (header.len() + 8 * count) as u64;
        self.entry(&format!("{name}.npy"), size, |sink| {
            sink(&header)?;
            let mut buffer = Vec::with_capacity(1 << 16);
            let mut written = 0;
            for v in values {
                buffer.extend(v.to_le_bytes());
                written += 1;
                if buffer.len() >= 1 << 16 {
                    sink(&buffer)?;
                    buffer.clear();
                }
            }
            if written != count {
                return Err(io::Error::other(format!(
                    "`{name}` has {written} values for shape {}",
                    python_shape(shape)
                )));
            }
            sink(&buffer)
        })
    }

    /// Add a file as it is (NumPy gives an entry that is not an `.npy`
    /// back as bytes).
    pub fn bytes(&mut self, name: &str, content: &[u8]) -> io::Result<()> {
        self.entry(name, content.len() as u64, |sink| sink(content))
    }

    fn entry(
        &mut self,
        name: &str,
        size: u64,
        content: impl FnOnce(&mut dyn FnMut(&[u8]) -> io::Result<()>) -> io::Result<()>,
    ) -> io::Result<()> {
        let offset = self.at;
        let wide = size >= ZIP64;
        let small = if wide { ZIP64 } else { size } as u32;
        let mut head = vec![];
        head.extend(0x0403_4b50u32.to_le_bytes());
        head.extend(if wide { 45u16 } else { 20 }.to_le_bytes());
        head.extend([0u8; 6]); // flags, method (stored), time
        head.extend(DATE.to_le_bytes());
        head.extend([0u8; 4]); // the checksum, patched below
        head.extend(small.to_le_bytes());
        head.extend(small.to_le_bytes());
        head.extend((name.len() as u16).to_le_bytes());
        head.extend(if wide { 20u16 } else { 0 }.to_le_bytes());
        head.extend(name.as_bytes());
        if wide {
            head.extend([1, 0, 16, 0]);
            head.extend(size.to_le_bytes());
            head.extend(size.to_le_bytes());
        }
        self.out.write_all(&head)?;
        let mut crc = Crc::new();
        let out = &mut self.out;
        content(&mut |bytes| {
            crc.update(bytes);
            out.write_all(bytes)
        })?;
        let crc = crc.value();
        self.at = offset + head.len() as u64 + size;
        self.out.seek(SeekFrom::Start(offset + 14))?;
        self.out.write_all(&crc.to_le_bytes())?;
        self.out.seek(SeekFrom::Start(self.at))?;
        self.entries.push(Written {
            name: name.to_string(),
            crc,
            size,
            offset,
        });
        Ok(())
    }

    /// Write the zip's directory.
    pub fn finish(mut self) -> io::Result<W> {
        let start = self.at;
        let mut dir = vec![];
        for e in &self.entries {
            let mut extra = vec![];
            for v in [e.size, e.size, e.offset] {
                if v >= ZIP64 {
                    extra.extend(v.to_le_bytes());
                }
            }
            let small = e.size.min(ZIP64) as u32;
            let version = if extra.is_empty() { 20u16 } else { 45 };
            dir.extend(0x0201_4b50u32.to_le_bytes());
            dir.extend(version.to_le_bytes());
            dir.extend(version.to_le_bytes());
            dir.extend([0u8; 6]);
            dir.extend(DATE.to_le_bytes());
            dir.extend(e.crc.to_le_bytes());
            dir.extend(small.to_le_bytes());
            dir.extend(small.to_le_bytes());
            dir.extend((e.name.len() as u16).to_le_bytes());
            let extra_len = if extra.is_empty() { 0 } else { extra.len() + 4 };
            dir.extend((extra_len as u16).to_le_bytes());
            dir.extend([0u8; 10]); // comment, disk, attributes
            dir.extend((e.offset.min(ZIP64) as u32).to_le_bytes());
            dir.extend(e.name.as_bytes());
            if !extra.is_empty() {
                dir.extend([1, 0]);
                dir.extend((extra.len() as u16).to_le_bytes());
                dir.extend(extra);
            }
        }
        let (count, size) = (self.entries.len() as u64, dir.len() as u64);
        if count >= u16::MAX as u64 || start >= ZIP64 {
            let record = start + size;
            dir.extend(0x0606_4b50u32.to_le_bytes());
            dir.extend(44u64.to_le_bytes());
            dir.extend([45, 0, 45, 0]);
            dir.extend([0u8; 8]);
            for v in [count, count, size, start] {
                dir.extend(v.to_le_bytes());
            }
            dir.extend(0x0706_4b50u32.to_le_bytes());
            dir.extend(0u32.to_le_bytes());
            dir.extend(record.to_le_bytes());
            dir.extend(1u32.to_le_bytes());
        }
        let count = count.min(u16::MAX as u64) as u16;
        dir.extend(0x0605_4b50u32.to_le_bytes());
        dir.extend([0u8; 4]);
        dir.extend(count.to_le_bytes());
        dir.extend(count.to_le_bytes());
        dir.extend((size as u32).to_le_bytes());
        dir.extend((start.min(ZIP64) as u32).to_le_bytes());
        dir.extend([0u8; 2]);
        self.out.write_all(&dir)?;
        self.out.flush()?;
        Ok(self.out)
    }
}

/// The zip's checksum (CRC-32).
struct Crc {
    table: [u32; 256],
    state: u32,
}

impl Crc {
    fn new() -> Self {
        let mut table = [0u32; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 == 1 {
                    0xedb8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
            }
            *slot = c;
        }
        Crc { table, state: !0 }
    }

    fn update(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.state = self.table[((self.state ^ *b as u32) & 255) as usize] ^ (self.state >> 8);
        }
    }

    fn value(&self) -> u32 {
        !self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn npy(dict: &str, data: &[u8]) -> Vec<u8> {
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend((dict.len() as u16).to_le_bytes());
        out.extend(dict.as_bytes());
        out.extend(data);
        out
    }

    fn values(dict: &str, data: &[u8]) -> Result<Values, String> {
        let bytes = npy(dict, data);
        let info = parse_header("x", &bytes)?;
        numbers(&info, &bytes[info.data_at..])
    }

    #[test]
    fn checksum_is_crc32() {
        let mut c = Crc::new();
        c.update(b"123456789");
        assert_eq!(c.value(), 0xcbf4_3926);
    }

    #[test]
    fn reads_every_number_type_in_row_major_order() {
        // [[1, 2, 3], [4, 5, 6]], stored column by column.
        let f: Vec<u8> = [1i16, 4, 2, 5, 3, 6]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        assert_eq!(
            values(
                "{'descr': '<i2', 'fortran_order': True, 'shape': (2, 3), }",
                &f
            ),
            Ok(Values::Int(vec![1, 2, 3, 4, 5, 6]))
        );
        let d = |descr: &str| {
            format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': (2,), }}")
        };
        assert_eq!(values(&d("|i1"), &[0xff, 2]), Ok(Values::Int(vec![-1, 2])));
        assert_eq!(values(&d("|u1"), &[0xff, 2]), Ok(Values::Int(vec![255, 2])));
        let be: Vec<u8> = [0.5f64, -2.0]
            .iter()
            .flat_map(|x| x.to_be_bytes())
            .collect();
        assert_eq!(values(&d(">f8"), &be), Ok(Values::Real(vec![0.5, -2.0])));
        // Half precision: 1.0 and the smallest subnormal.
        assert_eq!(
            values(&d("<f2"), &[0x00, 0x3c, 0x01, 0x00]),
            Ok(Values::Real(vec![1.0, 2f64.powi(-24)]))
        );
        assert_eq!(
            values(&d("<u8"), &[0xff; 16]).unwrap_err(),
            "18446744073709551615 is too large for an int"
        );
    }

    #[test]
    fn refuses_what_is_not_plain_numbers() {
        let d = "{'descr': '|O', 'fortran_order': False, 'shape': (1,), }";
        assert_eq!(
            values(d, &[0; 8]).unwrap_err(),
            "its type is |O, not numbers"
        );
        let d = "{'descr': '<f8', 'fortran_order': False, 'shape': (3,), }";
        assert_eq!(values(d, &[0; 16]).unwrap_err(), "the file is cut short");
        assert_eq!(
            parse_header("x", b"hello, world").unwrap_err(),
            "not an .npy array"
        );
    }

    #[test]
    fn an_npz_reads_back_and_is_the_same_bytes_every_time() {
        let dir = tempfile::tempdir().unwrap();
        let write = |file: &str| {
            let path = dir.path().join(file);
            let mut w = NpzWriter::new(File::create(&path).unwrap());
            w.array("m", &[2, 3], (0..6).map(|i| i as f64 / 2.0))
                .unwrap();
            w.array("s", &[], std::iter::once(f64::NAN)).unwrap();
            w.bytes("_provenance.json", b"{}").unwrap();
            w.finish().unwrap();
            path
        };
        let (a, b) = (write("a.npz"), write("b.npz"));
        assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(b).unwrap());
        let arrays = Arrays::open(&a).unwrap();
        assert_eq!(arrays.names(), ["m", "s"]);
        let (info, v) = arrays.read("m").unwrap().unwrap();
        assert_eq!(info.shape_text(), "(2, 3)");
        assert_eq!(v, Values::Real(vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5]));
        assert_eq!(arrays.info("s").unwrap().unwrap().shape_text(), "()");
        assert!(arrays.read("x").unwrap().is_none());
    }

    #[test]
    fn a_wrong_count_is_an_error_not_a_damaged_file() {
        let mut w = NpzWriter::new(io::Cursor::new(vec![]));
        let e = w.array("m", &[2], std::iter::once(1.0)).unwrap_err();
        assert_eq!(e.to_string(), "`m` has 1 values for shape (2,)");
    }

    #[test]
    fn other_files_are_not_npz() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.npz");
        std::fs::write(&path, "hello").unwrap();
        let e = Arrays::open(&path).unwrap_err().to_string();
        assert!(e.contains("not an .npz"), "{e}");
        let e = Arrays::open(dir.path()).unwrap_err().to_string();
        assert!(e.contains("one .npy file per variable"), "{e}");
    }
}
