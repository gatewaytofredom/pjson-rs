mod parser;
mod simd;
mod stream;

use std::borrow::Cow;

use pyo3::exceptions::{PyTypeError, PyUnicodeDecodeError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyString};

use crate::parser::{byte_to_char_pos, DirectParser, ParseError, ALLOW_ALL};
use crate::stream::{
    complete_one_shot, extract_intermediate_diff as rust_extract_diff,
    find_common_prefix as rust_find_prefix, IncrementalState,
};

/// Extracts UTF-8 text from Python `str`, `bytes`, or `bytearray`.
/// Zero-copy for `str` and valid UTF-8 `bytes`.
fn extract_utf8<'a, 'py>(obj: &'a Bound<'py, PyAny>) -> PyResult<Cow<'a, str>> {
    if let Ok(s) = obj.cast::<PyString>() {
        return s.to_cow();
    }
    if let Ok(b) = obj.cast::<PyBytes>() {
        let raw = b.as_bytes();
        let s = std::str::from_utf8(raw).map_err(|e| {
            PyUnicodeDecodeError::new_utf8(obj.py(), raw, e).map_or_else(|err| err, Into::into)
        })?;
        return Ok(Cow::Borrowed(s));
    }
    if let Ok(ba) = obj.cast::<PyByteArray>() {
        let raw = ba.to_vec();
        let s = String::from_utf8(raw).map_err(|e| {
            let err = e.utf8_error();
            let bytes = e.into_bytes();
            PyUnicodeDecodeError::new_utf8(obj.py(), &bytes, err)
                .map_or_else(|perr| perr, Into::into)
        })?;
        return Ok(Cow::Owned(s));
    }
    Err(PyTypeError::new_err("expected str, bytes, or bytearray"))
}

fn json_decode_err(py: Python<'_>, msg: &'static str, doc: &str, byte_pos: usize) -> PyErr {
    ParseError {
        msg,
        byte_pos,
        is_truncation: false,
    }
    .into_py_err(py, doc)
}

/// Parse potentially incomplete JSON (`str`, `bytes`, or `bytearray`) directly
/// into Python objects. Drop-in replacement for `partial_json_parser.loads`.
#[pyfunction]
#[pyo3(signature = (s, allow = ALLOW_ALL, max_depth = 512, *, markdown_fence = false, trailing_commas = false))]
fn loads(
    py: Python<'_>,
    s: &Bound<'_, PyAny>,
    allow: u32,
    max_depth: usize,
    markdown_fence: bool,
    trailing_commas: bool,
) -> PyResult<Py<PyAny>> {
    let text = extract_utf8(s)?;
    let mut p = DirectParser::new(py, &text, allow, max_depth, markdown_fence, trailing_commas);
    match p.parse_root(false) {
        Ok((val, _)) => Ok(val),
        Err(e) => Err(e.into_py_err(py, &text)),
    }
}

/// Parse potentially incomplete JSON (`str`, `bytes`, or `bytearray`) and return
/// `(obj, end_char_idx)`, tolerating trailing data after a complete JSON value
/// in a single pass. Direct replacement for vLLM/SGLang's `partial_json_loads`.
#[pyfunction]
#[pyo3(signature = (s, allow = ALLOW_ALL, max_depth = 512, *, markdown_fence = false, trailing_commas = false))]
fn raw_decode(
    py: Python<'_>,
    s: &Bound<'_, PyAny>,
    allow: u32,
    max_depth: usize,
    markdown_fence: bool,
    trailing_commas: bool,
) -> PyResult<(Py<PyAny>, usize)> {
    let text = extract_utf8(s)?;
    let mut p = DirectParser::new(py, &text, allow, max_depth, markdown_fence, trailing_commas);
    match p.parse_root(true) {
        Ok((val, end_byte)) => Ok((val, byte_to_char_pos(&text, end_byte))),
        Err(e) => Err(e.into_py_err(py, &text)),
    }
}

/// Heal truncated JSON (`str`, `bytes`, or `bytearray`) and return a valid JSON string.
#[pyfunction]
#[pyo3(signature = (s, allow = ALLOW_ALL, max_depth = 512, *, markdown_fence = false, trailing_commas = false))]
fn complete(
    py: Python<'_>,
    s: &Bound<'_, PyAny>,
    allow: u32,
    max_depth: usize,
    markdown_fence: bool,
    trailing_commas: bool,
) -> PyResult<String> {
    let text = extract_utf8(s)?;
    complete_one_shot(&text, allow, max_depth, markdown_fence, trailing_commas)
        .map_err(|msg| json_decode_err(py, msg, &text, 0))
}

/// Fast common prefix between two strings (O(N) SWAR).
#[pyfunction]
fn find_common_prefix<'a>(s1: &'a str, s2: &str) -> &'a str {
    rust_find_prefix(s1, s2)
}

/// Fast intermediate diff extraction (equivalent to vLLM `extract_intermediate_diff`).
#[pyfunction]
fn extract_intermediate_diff(curr: &str, old: &str) -> String {
    rust_extract_diff(curr, old)
}

/// Stateful O(N) incremental streaming partial JSON parser.
/// Accepts `str`, `bytes`, or `bytearray` chunks (including multi-byte UTF-8
/// characters split across chunk boundaries).
#[pyclass]
struct StreamParser {
    inner: IncrementalState,
    allow: u32,
    max_depth: usize,
    markdown_fence: bool,
    trailing_commas: bool,
    raw_text: String,
    utf8_pending: Vec<u8>,
}

impl StreamParser {
    fn feed_bytes(&mut self, py: Python<'_>, raw: &[u8]) -> PyResult<()> {
        if raw.is_empty() {
            return Ok(());
        }
        // Combine any trailing incomplete UTF-8 bytes from the previous chunk.
        let combined: Cow<'_, [u8]> = if self.utf8_pending.is_empty() {
            Cow::Borrowed(raw)
        } else {
            let mut v = std::mem::take(&mut self.utf8_pending);
            v.extend_from_slice(raw);
            Cow::Owned(v)
        };

        let valid_str = match std::str::from_utf8(&combined) {
            Ok(s) => s,
            Err(e) => {
                if e.error_len().is_none() {
                    // Valid UTF-8 prefix + incomplete multi-byte sequence at chunk end.
                    let valid_up_to = e.valid_up_to();
                    self.utf8_pending
                        .extend_from_slice(&combined[valid_up_to..]);
                    // SAFETY: `valid_up_to` is guaranteed valid UTF-8.
                    unsafe { std::str::from_utf8_unchecked(&combined[..valid_up_to]) }
                } else {
                    return Err(PyUnicodeDecodeError::new_utf8(py, &combined, e)
                        .map_or_else(|err| err, Into::into));
                }
            }
        };

        if valid_str.is_empty() {
            return Ok(());
        }
        let prev_len = self.raw_text.len();
        self.raw_text.push_str(valid_str);
        self.inner
            .feed(valid_str.as_bytes())
            .map_err(|msg| json_decode_err(py, msg, &self.raw_text, prev_len))
    }
}

#[pymethods]
impl StreamParser {
    #[new]
    #[pyo3(signature = (allow = ALLOW_ALL, max_depth = 512, initial_capacity = 512, *, markdown_fence = false, trailing_commas = false))]
    fn new(
        allow: u32,
        max_depth: usize,
        initial_capacity: usize,
        markdown_fence: bool,
        trailing_commas: bool,
    ) -> Self {
        Self {
            inner: IncrementalState::new(
                allow,
                max_depth,
                initial_capacity,
                markdown_fence,
                trailing_commas,
            ),
            allow,
            max_depth,
            markdown_fence,
            trailing_commas,
            raw_text: String::with_capacity(initial_capacity),
            utf8_pending: Vec::with_capacity(4),
        }
    }

    /// Incrementally feed a new token/chunk (`str`, `bytes`, or `bytearray`) in O(|delta|) time.
    fn feed(&mut self, py: Python<'_>, delta: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = delta.cast::<PyString>() {
            let text = s.to_cow()?;
            if !self.utf8_pending.is_empty() {
                return self.feed_bytes(py, text.as_bytes());
            }
            let prev_len = self.raw_text.len();
            self.raw_text.push_str(&text);
            return self
                .inner
                .feed(text.as_bytes())
                .map_err(|msg| json_decode_err(py, msg, &self.raw_text, prev_len));
        }
        if let Ok(b) = delta.cast::<PyBytes>() {
            return self.feed_bytes(py, b.as_bytes());
        }
        if let Ok(ba) = delta.cast::<PyByteArray>() {
            let raw = ba.to_vec();
            return self.feed_bytes(py, &raw);
        }
        Err(PyTypeError::new_err("expected str, bytes, or bytearray"))
    }

    /// Return a healed, valid JSON string for the current partial state in O(1) closing time.
    fn complete(&self) -> String {
        self.inner.complete_json()
    }

    /// Parse the current healed partial state directly into Python objects.
    /// Returns `None` if no JSON root has started yet.
    fn loads(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let snap = self.inner.complete_json();
        if snap.is_empty() {
            return Ok(py.None());
        }
        let mut p = DirectParser::new(
            py,
            &snap,
            self.allow,
            self.max_depth,
            self.markdown_fence,
            self.trailing_commas,
        );
        match p.parse_root(true) {
            Ok((val, _)) => Ok(val),
            Err(e) => Err(e.into_py_err(py, &snap)),
        }
    }

    /// Whether a complete top-level JSON value has been parsed.
    fn done(&self) -> bool {
        self.inner.is_done()
    }

    /// Exact Python character index consumed by the top-level JSON value.
    fn consumed(&self) -> usize {
        byte_to_char_pos(&self.raw_text, self.inner.consumed_bytes())
    }

    /// Reset parser state while retaining allocated buffers for reuse.
    fn reset(&mut self) {
        self.inner.reset();
        self.raw_text.clear();
        self.utf8_pending.clear();
    }

    fn __repr__(&self) -> String {
        format!(
            "StreamParser(done={}, consumed={})",
            self.inner.is_done(),
            self.consumed()
        )
    }
}

#[pymodule(gil_used = false)]
fn _pjson_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(loads, m)?)?;
    m.add_function(wrap_pyfunction!(raw_decode, m)?)?;
    m.add_function(wrap_pyfunction!(complete, m)?)?;
    m.add_function(wrap_pyfunction!(find_common_prefix, m)?)?;
    m.add_function(wrap_pyfunction!(extract_intermediate_diff, m)?)?;
    m.add_class::<StreamParser>()?;
    Ok(())
}
