//! Direct-to-Python single-pass SIMD partial JSON parser with `Allow` bitflags.
//!
//! Parses valid or truncated JSON directly into Python objects (`dict`, `list`,
//! `str`, `int`, `float`, `bool`, `None`) without an intermediate JSON string
//! repair + `json.loads` round-trip.

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString};

use crate::simd::{scan_string_fast, skip_ws_fast};

pub const ALLOW_STR: u32 = 1;
pub const ALLOW_NUM: u32 = 2;
pub const ALLOW_ARR: u32 = 4;
pub const ALLOW_OBJ: u32 = 8;
pub const ALLOW_NULL: u32 = 16;
pub const ALLOW_BOOL: u32 = 32;
pub const ALLOW_NAN: u32 = 64;
pub const ALLOW_INFINITY: u32 = 128;
pub const ALLOW_NEG_INFINITY: u32 = 256;
pub const ALLOW_ALL: u32 = 511;

pub struct ParseError {
    pub msg: &'static str,
    pub byte_pos: usize,
    pub is_truncation: bool,
}

impl ParseError {
    #[inline]
    fn new(msg: &'static str, byte_pos: usize) -> Self {
        Self {
            msg,
            byte_pos,
            is_truncation: false,
        }
    }

    #[inline]
    fn truncated(msg: &'static str, byte_pos: usize) -> Self {
        Self {
            msg,
            byte_pos,
            is_truncation: true,
        }
    }

    pub fn into_py_err(self, py: Python<'_>, doc: &str) -> PyErr {
        let char_pos = byte_to_char_pos(doc, self.byte_pos);
        match py
            .import("json")
            .and_then(|m| m.getattr("JSONDecodeError"))
            .and_then(|cls| cls.call1((self.msg, doc, char_pos)))
        {
            Ok(exc) => PyErr::from_value(exc),
            Err(e) => e,
        }
    }
}

#[inline]
pub fn byte_to_char_pos(doc: &str, byte_pos: usize) -> usize {
    let clamped = byte_pos.min(doc.len());
    if doc.is_ascii() {
        clamped
    } else {
        // Ensure we slice on a UTF-8 char boundary.
        let mut p = clamped;
        while p > 0 && !doc.is_char_boundary(p) {
            p -= 1;
        }
        doc[..p].chars().count()
    }
}

pub struct DirectParser<'a, 'py> {
    py: Python<'py>,
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    allow: u32,
    max_depth: usize,
    markdown_fence: bool,
    trailing_commas: bool,
    depth: usize,
    scratch: Vec<u8>,
}

impl<'a, 'py> DirectParser<'a, 'py> {
    pub fn new(
        py: Python<'py>,
        src: &'a str,
        allow: u32,
        max_depth: usize,
        markdown_fence: bool,
        trailing_commas: bool,
    ) -> Self {
        Self {
            py,
            src,
            bytes: src.as_bytes(),
            pos: 0,
            allow,
            max_depth,
            markdown_fence,
            trailing_commas,
            depth: 0,
            scratch: Vec::new(),
        }
    }

    #[inline]
    fn skip_ws(&mut self) {
        self.pos += skip_ws_fast(&self.bytes[self.pos..]);
    }

    pub fn parse_root(&mut self, allow_trailing: bool) -> Result<(Py<PyAny>, usize), ParseError> {
        self.skip_ws();
        if self.markdown_fence {
            if let Some(start) = find_json_start_in_fence(&self.bytes[self.pos..]) {
                self.pos += start;
            } else {
                return Err(ParseError::new("Expecting value", self.pos));
            }
        }
        if self.pos >= self.bytes.len() {
            return Err(ParseError::new("Expecting value", self.pos));
        }
        let val = self.parse_value()?;
        let end_byte = self.pos;
        if !allow_trailing && !self.markdown_fence {
            self.skip_ws();
            if self.pos < self.bytes.len() {
                return Err(ParseError::new("Extra data", self.pos));
            }
        }
        Ok((val, end_byte))
    }

    fn parse_value(&mut self) -> Result<Py<PyAny>, ParseError> {
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return Err(ParseError::new("Expecting value", self.pos));
        }
        match self.bytes[self.pos] {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(|s| s.into_any().unbind()),
            b't' => self.parse_literal(b"true", ALLOW_BOOL, |py| {
                PyBool::new(py, true).to_owned().into_any().unbind()
            }),
            b'f' => self.parse_literal(b"false", ALLOW_BOOL, |py| {
                PyBool::new(py, false).to_owned().into_any().unbind()
            }),
            b'n' => self.parse_literal(b"null", ALLOW_NULL, |py| py.None()),
            b'N' => self.parse_literal(b"NaN", ALLOW_NAN, |py| {
                PyFloat::new(py, f64::NAN).into_any().unbind()
            }),
            b'I' => self.parse_literal(b"Infinity", ALLOW_INFINITY, |py| {
                PyFloat::new(py, f64::INFINITY).into_any().unbind()
            }),
            b'-' => {
                if self.pos + 1 < self.bytes.len() && self.bytes[self.pos + 1] == b'I' {
                    self.parse_literal(b"-Infinity", ALLOW_NEG_INFINITY, |py| {
                        PyFloat::new(py, f64::NEG_INFINITY).into_any().unbind()
                    })
                } else {
                    self.parse_number()
                }
            }
            b'0'..=b'9' => self.parse_number(),
            _ => Err(ParseError::new("Expecting value", self.pos)),
        }
    }

    fn parse_literal<F>(
        &mut self,
        expected: &[u8],
        allow_bit: u32,
        make: F,
    ) -> Result<Py<PyAny>, ParseError>
    where
        F: FnOnce(Python<'py>) -> Py<PyAny>,
    {
        let rem = &self.bytes[self.pos..];
        if rem.len() >= expected.len() {
            if &rem[..expected.len()] == expected {
                self.pos += expected.len();
                return Ok(make(self.py));
            }
            return Err(ParseError::new("Invalid literal", self.pos));
        }
        // Truncated at EOF: check prefix match.
        if expected.starts_with(rem) {
            if (self.allow & allow_bit) != 0 {
                self.pos = self.bytes.len();
                return Ok(make(self.py));
            }
            return Err(ParseError::truncated("Truncated literal", self.pos));
        }
        Err(ParseError::new("Invalid literal", self.pos))
    }

    fn parse_object(&mut self) -> Result<Py<PyAny>, ParseError> {
        self.depth += 1;
        if self.depth > self.max_depth {
            return Err(ParseError::new("Maximum nesting depth exceeded", self.pos));
        }
        self.pos += 1; // skip '{'
        let dict = PyDict::new(self.py);
        let mut after_comma = false;

        loop {
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                self.depth -= 1;
                if (self.allow & ALLOW_OBJ) != 0 {
                    return Ok(dict.into_any().unbind());
                }
                return Err(ParseError::new("Unterminated object", self.pos));
            }
            if self.bytes[self.pos] == b'}' {
                if after_comma && !self.trailing_commas {
                    self.depth -= 1;
                    return Err(ParseError::new(
                        "Expecting property name enclosed in double quotes",
                        self.pos,
                    ));
                }
                self.pos += 1;
                self.depth -= 1;
                return Ok(dict.into_any().unbind());
            }
            if self.bytes[self.pos] != b'"' {
                self.depth -= 1;
                return Err(ParseError::new(
                    "Expecting property name enclosed in double quotes",
                    self.pos,
                ));
            }

            // Parse key. If truncated mid-key at EOF and OBJ allowed, drop incomplete key.
            let key_start = self.pos;
            let key = match self.parse_string_key() {
                Ok(Some(k)) => k,
                Ok(None) => {
                    // Truncated key at EOF
                    self.depth -= 1;
                    if (self.allow & ALLOW_OBJ) != 0 {
                        return Ok(dict.into_any().unbind());
                    }
                    return Err(ParseError::new("Unterminated string", key_start));
                }
                Err(e) => {
                    self.depth -= 1;
                    return Err(e);
                }
            };

            self.skip_ws();
            if self.pos >= self.bytes.len() {
                self.depth -= 1;
                if (self.allow & ALLOW_OBJ) != 0 {
                    return Ok(dict.into_any().unbind());
                }
                return Err(ParseError::new("Expecting ':' delimiter", self.pos));
            }
            if self.bytes[self.pos] != b':' {
                self.depth -= 1;
                return Err(ParseError::new("Expecting ':' delimiter", self.pos));
            }
            self.pos += 1; // skip ':'

            self.skip_ws();
            if self.pos >= self.bytes.len() {
                self.depth -= 1;
                if (self.allow & ALLOW_OBJ) != 0 {
                    return Ok(dict.into_any().unbind());
                }
                return Err(ParseError::new("Expecting value", self.pos));
            }

            match self.parse_value() {
                Ok(val) => {
                    let _ = dict.set_item(key, val);
                }
                Err(e) => {
                    // Only drop an incomplete key/value pair on genuine EOF truncation
                    // (e.g. `{"a": -` or `{"a": "abc` with !ALLOW_STR), never on syntax errors.
                    if e.is_truncation && (self.allow & ALLOW_OBJ) != 0 {
                        self.pos = self.bytes.len();
                        self.depth -= 1;
                        return Ok(dict.into_any().unbind());
                    }
                    self.depth -= 1;
                    return Err(e);
                }
            }

            self.skip_ws();
            if self.pos >= self.bytes.len() {
                self.depth -= 1;
                if (self.allow & ALLOW_OBJ) != 0 {
                    return Ok(dict.into_any().unbind());
                }
                return Err(ParseError::new("Expecting ',' delimiter", self.pos));
            }
            match self.bytes[self.pos] {
                b',' => {
                    self.pos += 1;
                    after_comma = true;
                }
                b'}' => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(dict.into_any().unbind());
                }
                _ => {
                    self.depth -= 1;
                    return Err(ParseError::new("Expecting ',' delimiter", self.pos));
                }
            }
        }
    }

    fn parse_array(&mut self) -> Result<Py<PyAny>, ParseError> {
        self.depth += 1;
        if self.depth > self.max_depth {
            return Err(ParseError::new("Maximum nesting depth exceeded", self.pos));
        }
        self.pos += 1; // skip '['
        let list = PyList::empty(self.py);
        let mut after_comma = false;

        loop {
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                self.depth -= 1;
                if (self.allow & ALLOW_ARR) != 0 {
                    return Ok(list.into_any().unbind());
                }
                return Err(ParseError::new("Unterminated array", self.pos));
            }
            if self.bytes[self.pos] == b']' {
                if after_comma && !self.trailing_commas {
                    self.depth -= 1;
                    return Err(ParseError::new("Expecting value", self.pos));
                }
                self.pos += 1;
                self.depth -= 1;
                return Ok(list.into_any().unbind());
            }

            match self.parse_value() {
                Ok(val) => {
                    let _ = list.append(val);
                }
                Err(e) => {
                    if e.is_truncation && (self.allow & ALLOW_ARR) != 0 {
                        self.pos = self.bytes.len();
                        self.depth -= 1;
                        return Ok(list.into_any().unbind());
                    }
                    self.depth -= 1;
                    return Err(e);
                }
            }

            self.skip_ws();
            if self.pos >= self.bytes.len() {
                self.depth -= 1;
                if (self.allow & ALLOW_ARR) != 0 {
                    return Ok(list.into_any().unbind());
                }
                return Err(ParseError::new("Expecting ',' delimiter", self.pos));
            }
            match self.bytes[self.pos] {
                b',' => {
                    self.pos += 1;
                    after_comma = true;
                }
                b']' => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(list.into_any().unbind());
                }
                _ => {
                    self.depth -= 1;
                    return Err(ParseError::new("Expecting ',' delimiter", self.pos));
                }
            }
        }
    }

    /// Parses a JSON object key. Returns `Ok(None)` if the key string was truncated at EOF.
    fn parse_string_key(&mut self) -> Result<Option<Bound<'py, PyString>>, ParseError> {
        let start = self.pos;
        self.pos += 1; // skip '"'
        let n = scan_string_fast(&self.bytes[self.pos..]);
        let after = self.pos + n;
        if after < self.bytes.len() && self.bytes[after] == b'"' {
            let s = &self.src[self.pos..after];
            self.pos = after + 1;
            return Ok(Some(PyString::new(self.py, s)));
        }
        // Slow path: escapes or EOF.
        self.pos = start;
        match self.parse_string_slow(false)? {
            Some(s) => Ok(Some(s)),
            None => Ok(None),
        }
    }

    fn parse_string(&mut self) -> Result<Bound<'py, PyString>, ParseError> {
        let start = self.pos;
        self.pos += 1; // skip '"'
        let n = scan_string_fast(&self.bytes[self.pos..]);
        let after = self.pos + n;
        if after < self.bytes.len() && self.bytes[after] == b'"' {
            // Fast path: zero-copy slice directly into PyString!
            let s = &self.src[self.pos..after];
            self.pos = after + 1;
            return Ok(PyString::new(self.py, s));
        }
        if after >= self.bytes.len() {
            // Unescaped string truncated at EOF.
            if (self.allow & ALLOW_STR) != 0 {
                let s = &self.src[self.pos..after];
                self.pos = after;
                return Ok(PyString::new(self.py, s));
            }
            return Err(ParseError::truncated("Unterminated string", start));
        }
        // Slow path: contains escapes or control chars.
        self.pos = start;
        match self.parse_string_slow((self.allow & ALLOW_STR) != 0)? {
            Some(s) => Ok(s),
            None => Err(ParseError::truncated("Unterminated string", start)),
        }
    }

    fn parse_string_slow(
        &mut self,
        allow_truncated: bool,
    ) -> Result<Option<Bound<'py, PyString>>, ParseError> {
        self.pos += 1; // skip '"'
        self.scratch.clear();
        let len = self.bytes.len();

        while self.pos < len {
            let n = scan_string_fast(&self.bytes[self.pos..]);
            if n > 0 {
                self.scratch
                    .extend_from_slice(&self.bytes[self.pos..self.pos + n]);
                self.pos += n;
                if self.pos >= len {
                    break;
                }
            }
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                // SAFETY: `self.scratch` only receives valid UTF-8 slices from `self.src`
                // and UTF-8 encoded chars from escape sequences.
                let s = unsafe { std::str::from_utf8_unchecked(&self.scratch) };
                return Ok(Some(PyString::new(self.py, s)));
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= len {
                    // Trailing dangling backslash at EOF.
                    break;
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => self.scratch.push(b'"'),
                    b'\\' => self.scratch.push(b'\\'),
                    b'/' => self.scratch.push(b'/'),
                    b'b' => self.scratch.push(0x08),
                    b'f' => self.scratch.push(0x0C),
                    b'n' => self.scratch.push(b'\n'),
                    b'r' => self.scratch.push(b'\r'),
                    b't' => self.scratch.push(b'\t'),
                    b'u' => {
                        if self.pos + 4 > len {
                            // Verify any partial hex digits present before EOF.
                            for &hx in &self.bytes[self.pos..] {
                                if hex_val(hx).is_none() {
                                    return Err(ParseError::new(
                                        "Invalid \\uXXXX escape",
                                        self.pos,
                                    ));
                                }
                            }
                            self.pos = len;
                            break;
                        }
                        let code = parse_hex4(&self.bytes[self.pos..self.pos + 4])
                            .ok_or_else(|| ParseError::new("Invalid \\uXXXX escape", self.pos))?;
                        self.pos += 4;
                        if (0xD800..=0xDBFF).contains(&code) {
                            // High surrogate: look for \uDC00-\uDFFF
                            if self.pos + 6 <= len
                                && self.bytes[self.pos] == b'\\'
                                && self.bytes[self.pos + 1] == b'u'
                            {
                                if let Some(low) =
                                    parse_hex4(&self.bytes[self.pos + 2..self.pos + 6])
                                {
                                    if (0xDC00..=0xDFFF).contains(&low) {
                                        self.pos += 6;
                                        let cp = 0x10000
                                            + (((code as u32 - 0xD800) << 10)
                                                | (low as u32 - 0xDC00));
                                        if let Some(ch) = char::from_u32(cp) {
                                            let mut tmp = [0u8; 4];
                                            self.scratch.extend_from_slice(
                                                ch.encode_utf8(&mut tmp).as_bytes(),
                                            );
                                            continue;
                                        }
                                    }
                                }
                            } else if self.pos >= len
                                || (self.bytes[self.pos] == b'\\' && self.pos + 6 > len)
                            {
                                // Truncated surrogate pair at EOF: drop dangling high surrogate.
                                self.pos = len;
                                break;
                            }
                            let mut tmp = [0u8; 4];
                            self.scratch
                                .extend_from_slice('\u{FFFD}'.encode_utf8(&mut tmp).as_bytes());
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            let mut tmp = [0u8; 4];
                            self.scratch
                                .extend_from_slice('\u{FFFD}'.encode_utf8(&mut tmp).as_bytes());
                        } else if let Some(ch) = char::from_u32(code as u32) {
                            let mut tmp = [0u8; 4];
                            self.scratch
                                .extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                        }
                    }
                    _ => return Err(ParseError::new("Invalid \\escape", self.pos - 1)),
                }
                continue;
            }
            // Control byte < 0x20 inside string.
            return Err(ParseError::new("Invalid control character", self.pos));
        }

        if allow_truncated {
            let s = unsafe { std::str::from_utf8_unchecked(&self.scratch) };
            Ok(Some(PyString::new(self.py, s)))
        } else {
            Ok(None)
        }
    }

    fn parse_number(&mut self) -> Result<Py<PyAny>, ParseError> {
        let start = self.pos;
        let len = self.bytes.len();
        let mut i = start;

        if i < len && self.bytes[i] == b'-' {
            i += 1;
        }
        if i >= len {
            return Err(ParseError::truncated("Incomplete number", start));
        }

        let int_start = i;
        if self.bytes[i] == b'0' {
            i += 1;
        } else if self.bytes[i].is_ascii_digit() {
            i += 1;
            while i < len && self.bytes[i].is_ascii_digit() {
                i += 1;
            }
        } else {
            return Err(ParseError::new("Invalid number", start));
        }

        let mut last_valid = i;
        let mut is_float = false;

        if i < len && self.bytes[i] == b'.' {
            i += 1;
            if i < len && self.bytes[i].is_ascii_digit() {
                is_float = true;
                while i < len && self.bytes[i].is_ascii_digit() {
                    i += 1;
                }
                last_valid = i;
            } else if i >= len {
                // Truncated after '.' (e.g. `12.`)
                if (self.allow & ALLOW_NUM) == 0 {
                    return Err(ParseError::truncated("Incomplete number", start));
                }
                self.pos = len;
                return self.make_int(&self.src[start..last_valid], int_start - start, start);
            } else {
                return Err(ParseError::new("Invalid number", i));
            }
        }

        if i < len && (self.bytes[i] == b'e' || self.bytes[i] == b'E') {
            i += 1;
            if i < len && (self.bytes[i] == b'+' || self.bytes[i] == b'-') {
                i += 1;
            }
            if i < len && self.bytes[i].is_ascii_digit() {
                is_float = true;
                while i < len && self.bytes[i].is_ascii_digit() {
                    i += 1;
                }
                last_valid = i;
            } else if i >= len {
                // Truncated in exponent (e.g. `1e`, `1e+`)
                if (self.allow & ALLOW_NUM) == 0 {
                    return Err(ParseError::truncated("Incomplete number", start));
                }
                self.pos = len;
                let slice = &self.src[start..last_valid];
                if is_float {
                    let f: f64 = slice
                        .parse()
                        .map_err(|_| ParseError::new("Invalid number", start))?;
                    return Ok(PyFloat::new(self.py, f).into_any().unbind());
                }
                return self.make_int(slice, int_start - start, start);
            } else {
                return Err(ParseError::new("Invalid number", i));
            }
        }

        // If number reaches EOF and ALLOW_NUM is not set, a number could still be receiving digits.
        if i >= len && (self.allow & ALLOW_NUM) == 0 {
            return Err(ParseError::truncated("Incomplete number", start));
        }

        self.pos = last_valid;
        let slice = &self.src[start..last_valid];
        if is_float {
            let f: f64 = slice
                .parse()
                .map_err(|_| ParseError::new("Invalid number", start))?;
            Ok(PyFloat::new(self.py, f).into_any().unbind())
        } else {
            self.make_int(slice, int_start - start, start)
        }
    }

    #[inline]
    fn make_int(
        &self,
        slice: &str,
        digits_offset: usize,
        err_pos: usize,
    ) -> Result<Py<PyAny>, ParseError> {
        // Fast path for <= 18 digits (guaranteed to fit in i64).
        if slice.len() - digits_offset <= 18 {
            if let Ok(v) = slice.parse::<i64>() {
                return Ok(PyInt::new(self.py, v).into_any().unbind());
            }
        }
        // Arbitrary precision Python int fallback.
        let builtins = self
            .py
            .import("builtins")
            .map_err(|_| ParseError::new("Invalid integer", err_pos))?;
        let int_cls = builtins
            .getattr("int")
            .map_err(|_| ParseError::new("Invalid integer", err_pos))?;
        int_cls
            .call1((slice,))
            .map(|o| o.unbind())
            .map_err(|_| ParseError::new("Invalid integer", err_pos))
    }
}

/// Finds the byte offset of the first JSON root (`{` or `[`) after optional
/// leading prose and/or a markdown ```` ```json ```` code fence.
pub fn find_json_start_in_fence(bytes: &[u8]) -> Option<usize> {
    let mut i = skip_ws_fast(bytes);
    if i >= bytes.len() {
        return None;
    }
    if bytes[i] == b'{' || bytes[i] == b'[' {
        return Some(i);
    }
    // Look for a ``` fence first; if present, skip past its header line.
    let mut j = i;
    while j + 2 < bytes.len() {
        if bytes[j] == b'`' && bytes[j + 1] == b'`' && bytes[j + 2] == b'`' {
            j += 3;
            while j < bytes.len() && bytes[j] != b'\n' {
                j += 1;
            }
            if j < bytes.len() {
                j += 1; // skip '\n'
            }
            j += skip_ws_fast(&bytes[j..]);
            if j < bytes.len() && (bytes[j] == b'{' || bytes[j] == b'[') {
                return Some(j);
            }
            return None;
        }
        if bytes[j] == b'{' || bytes[j] == b'[' {
            return Some(j);
        }
        j += 1;
    }
    while i < bytes.len() {
        if bytes[i] == b'{' || bytes[i] == b'[' {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
pub fn hex_val(b: u8) -> Option<u16> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u16),
        b'a'..=b'f' => Some((b - b'a' + 10) as u16),
        b'A'..=b'F' => Some((b - b'A' + 10) as u16),
        _ => None,
    }
}

#[inline]
pub fn parse_hex4(b: &[u8]) -> Option<u16> {
    let a = hex_val(b[0])?;
    let c = hex_val(b[1])?;
    let d = hex_val(b[2])?;
    let e = hex_val(b[3])?;
    Some((a << 12) | (c << 8) | (d << 4) | e)
}
