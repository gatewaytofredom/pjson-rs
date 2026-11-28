//! O(N) stateful incremental streaming partial JSON parser (`StreamParser`)
//! and SIMD-accelerated string diff utilities for LLM tool-call streaming.

use crate::parser::{
    find_json_start_in_fence, ALLOW_ARR, ALLOW_BOOL, ALLOW_NULL, ALLOW_OBJ, ALLOW_STR,
};
use crate::simd::{scan_string_fast, skip_ws_fast};

#[derive(Clone, Copy, PartialEq, Eq)]
enum ContainerKind {
    Object,
    Array,
}

#[derive(Clone, Copy)]
struct Frame {
    kind: ContainerKind,
    expect_key: bool,
    expect_colon: bool,
    expect_val: bool,
    after_val: bool,
    has_any_item: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LexState {
    Value,
    String,
    StringEsc,
    StringUni,
    Number,
    Literal,
    Done,
}

pub struct IncrementalState {
    max_depth: usize,
    allow: u32,
    markdown_fence: bool,
    trailing_commas: bool,
    started: bool,
    fence_buf: Vec<u8>,
    state: LexState,
    stack: Vec<Frame>,
    in_key: bool,
    uni_len: usize,
    lit_buf: [u8; 16],
    lit_len: usize,
    raw_buf: Vec<u8>,
    safe_raw_len: usize,
    pending_key_pos: isize,
    consumed_bytes: usize,
    total_bytes: usize,
    error: bool,
}

impl IncrementalState {
    pub fn new(
        allow: u32,
        max_depth: usize,
        initial_cap: usize,
        markdown_fence: bool,
        trailing_commas: bool,
    ) -> Self {
        Self {
            max_depth: max_depth.max(1),
            allow,
            markdown_fence,
            trailing_commas,
            started: false,
            fence_buf: Vec::new(),
            state: LexState::Value,
            stack: Vec::with_capacity(16),
            in_key: false,
            uni_len: 0,
            lit_buf: [0; 16],
            lit_len: 0,
            raw_buf: Vec::with_capacity(initial_cap.max(256)),
            safe_raw_len: 0,
            pending_key_pos: -1,
            consumed_bytes: 0,
            total_bytes: 0,
            error: false,
        }
    }

    pub fn reset(&mut self) {
        self.started = false;
        self.fence_buf.clear();
        self.state = LexState::Value;
        self.stack.clear();
        self.in_key = false;
        self.uni_len = 0;
        self.lit_len = 0;
        self.raw_buf.clear();
        self.safe_raw_len = 0;
        self.pending_key_pos = -1;
        self.consumed_bytes = 0;
        self.total_bytes = 0;
        self.error = false;
    }

    #[inline]
    pub fn is_done(&self) -> bool {
        self.state == LexState::Done
    }

    #[inline]
    pub fn consumed_bytes(&self) -> usize {
        if self.state == LexState::Done {
            self.consumed_bytes
        } else {
            self.total_bytes
        }
    }

    pub fn feed(&mut self, chunk: &[u8]) -> Result<(), &'static str> {
        if self.error {
            return Err("invalid JSON syntax");
        }
        let mut base_offset = self.total_bytes;
        self.total_bytes += chunk.len();
        if chunk.is_empty() || self.state == LexState::Done {
            return Ok(());
        }

        let owned_chunk: Vec<u8>;
        let chunk: &[u8] = if self.markdown_fence && !self.started {
            if !self.fence_buf.is_empty() {
                self.fence_buf.extend_from_slice(chunk);
                if let Some(start) = find_json_start_in_fence(&self.fence_buf) {
                    owned_chunk = self.fence_buf[start..].to_vec();
                    base_offset = self.total_bytes - owned_chunk.len();
                    self.fence_buf.clear();
                    &owned_chunk
                } else {
                    return Ok(());
                }
            } else if let Some(start) = find_json_start_in_fence(chunk) {
                base_offset += start;
                &chunk[start..]
            } else {
                self.fence_buf.extend_from_slice(chunk);
                return Ok(());
            }
        } else {
            chunk
        };

        let mut i = 0;
        let len = chunk.len();

        while i < len {
            match self.state {
                LexState::Done => {
                    return Ok(());
                }
                LexState::Value => {
                    i += skip_ws_fast(&chunk[i..]);
                    if i >= len {
                        break;
                    }
                    let b = chunk[i];
                    if !self.started {
                        self.started = true;
                    }
                    if let Some(top) = self.stack.last_mut() {
                        match top.kind {
                            ContainerKind::Object => {
                                if top.expect_key {
                                    if b == b'}' {
                                        if top.has_any_item {
                                            if !self.trailing_commas {
                                                self.error = true;
                                                return Err("trailing comma in object");
                                            }
                                            if self.raw_buf.last() == Some(&b',') {
                                                self.raw_buf.pop();
                                            }
                                        }
                                        self.raw_buf.push(b'}');
                                        self.pop_frame(base_offset + i + 1);
                                        i += 1;
                                        continue;
                                    }
                                    if b != b'"' {
                                        self.error = true;
                                        return Err("expected object key");
                                    }
                                    if self.pending_key_pos < 0 {
                                        self.pending_key_pos = self.raw_buf.len() as isize;
                                    }
                                    self.raw_buf.push(b'"');
                                    self.in_key = true;
                                    self.state = LexState::String;
                                    i += 1;
                                    continue;
                                }
                                if top.expect_colon {
                                    if b != b':' {
                                        self.error = true;
                                        return Err("expected ':'");
                                    }
                                    self.raw_buf.push(b':');
                                    top.expect_colon = false;
                                    top.expect_val = true;
                                    i += 1;
                                    continue;
                                }
                                if top.after_val {
                                    if b == b',' {
                                        self.pending_key_pos = self.raw_buf.len() as isize;
                                        self.raw_buf.push(b',');
                                        top.after_val = false;
                                        top.expect_key = true;
                                        i += 1;
                                        continue;
                                    }
                                    if b == b'}' {
                                        self.raw_buf.push(b'}');
                                        self.pop_frame(base_offset + i + 1);
                                        i += 1;
                                        continue;
                                    }
                                    self.error = true;
                                    return Err("expected ',' or '}'");
                                }
                            }
                            ContainerKind::Array => {
                                if top.after_val {
                                    if b == b',' {
                                        self.raw_buf.push(b',');
                                        top.after_val = false;
                                        top.expect_val = true;
                                        i += 1;
                                        continue;
                                    }
                                    if b == b']' {
                                        self.raw_buf.push(b']');
                                        self.pop_frame(base_offset + i + 1);
                                        i += 1;
                                        continue;
                                    }
                                    self.error = true;
                                    return Err("expected ',' or ']'");
                                }
                                if b == b']' {
                                    if top.has_any_item {
                                        if !self.trailing_commas {
                                            self.error = true;
                                            return Err("trailing comma in array");
                                        }
                                        if self.raw_buf.last() == Some(&b',') {
                                            self.raw_buf.pop();
                                        }
                                    }
                                    self.raw_buf.push(b']');
                                    self.pop_frame(base_offset + i + 1);
                                    i += 1;
                                    continue;
                                }
                            }
                        }
                    }

                    // Parse a value start byte.
                    match b {
                        b'{' => {
                            if self.stack.len() >= self.max_depth {
                                self.error = true;
                                return Err("maximum nesting depth exceeded");
                            }
                            self.pending_key_pos = -1;
                            self.raw_buf.push(b'{');
                            self.safe_raw_len = self.raw_buf.len();
                            self.stack.push(Frame {
                                kind: ContainerKind::Object,
                                expect_key: true,
                                expect_colon: false,
                                expect_val: false,
                                after_val: false,
                                has_any_item: false,
                            });
                            i += 1;
                        }
                        b'[' => {
                            if self.stack.len() >= self.max_depth {
                                self.error = true;
                                return Err("maximum nesting depth exceeded");
                            }
                            self.pending_key_pos = -1;
                            self.raw_buf.push(b'[');
                            self.safe_raw_len = self.raw_buf.len();
                            self.stack.push(Frame {
                                kind: ContainerKind::Array,
                                expect_key: false,
                                expect_colon: false,
                                expect_val: true,
                                after_val: false,
                                has_any_item: false,
                            });
                            i += 1;
                        }
                        b'"' => {
                            self.pending_key_pos = -1;
                            self.raw_buf.push(b'"');
                            self.safe_raw_len = self.raw_buf.len();
                            self.in_key = false;
                            self.state = LexState::String;
                            i += 1;
                        }
                        b'-' | b'0'..=b'9' => {
                            self.pending_key_pos = -1;
                            self.lit_buf[0] = b;
                            self.lit_len = 1;
                            self.raw_buf.push(b);
                            if b != b'-' {
                                self.safe_raw_len = self.raw_buf.len();
                            }
                            self.state = LexState::Number;
                            i += 1;
                        }
                        b't' | b'f' | b'n' => {
                            self.pending_key_pos = -1;
                            self.lit_buf[0] = b;
                            self.lit_len = 1;
                            self.raw_buf.push(b);
                            self.state = LexState::Literal;
                            i += 1;
                        }
                        _ => {
                            self.error = true;
                            return Err("invalid JSON syntax");
                        }
                    }
                }
                LexState::String => {
                    let n = scan_string_fast(&chunk[i..]);
                    if n > 0 {
                        self.raw_buf.extend_from_slice(&chunk[i..i + n]);
                        if !self.in_key {
                            self.safe_raw_len = self.raw_buf.len();
                        }
                        i += n;
                        if i >= len {
                            break;
                        }
                    }
                    let b = chunk[i];
                    if b == b'"' {
                        self.raw_buf.push(b'"');
                        if self.in_key {
                            if let Some(top) = self.stack.last_mut() {
                                top.expect_key = false;
                                top.expect_colon = true;
                            }
                            self.in_key = false;
                            self.state = LexState::Value;
                        } else {
                            self.safe_raw_len = self.raw_buf.len();
                            self.finish_value(base_offset + i + 1);
                        }
                        i += 1;
                    } else if b == b'\\' {
                        self.raw_buf.push(b'\\');
                        self.state = LexState::StringEsc;
                        i += 1;
                    } else {
                        self.error = true;
                        return Err("invalid control character in string");
                    }
                }
                LexState::StringEsc => {
                    let b = chunk[i];
                    match b {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                            self.raw_buf.push(b);
                            if !self.in_key {
                                self.safe_raw_len = self.raw_buf.len();
                            }
                            self.state = LexState::String;
                            i += 1;
                        }
                        b'u' => {
                            self.raw_buf.push(b'u');
                            self.uni_len = 0;
                            self.state = LexState::StringUni;
                            i += 1;
                        }
                        _ => {
                            self.error = true;
                            return Err("invalid escape sequence");
                        }
                    }
                }
                LexState::StringUni => {
                    let b = chunk[i];
                    if !b.is_ascii_hexdigit() {
                        self.error = true;
                        return Err("invalid unicode escape");
                    }
                    self.raw_buf.push(b);
                    self.uni_len += 1;
                    if self.uni_len == 4 {
                        if !self.in_key {
                            self.safe_raw_len = self.raw_buf.len();
                        }
                        self.state = LexState::String;
                    }
                    i += 1;
                }
                LexState::Number => {
                    let b = chunk[i];
                    if matches!(b, b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-') {
                        self.raw_buf.push(b);
                        if b.is_ascii_digit() {
                            self.safe_raw_len = self.raw_buf.len();
                        }
                        i += 1;
                    } else {
                        self.finish_value(base_offset + i);
                        // Re-process `b` in Value state.
                    }
                }
                LexState::Literal => {
                    let expected: &[u8] = match self.lit_buf[0] {
                        b't' => b"true",
                        b'f' => b"false",
                        b'n' => b"null",
                        _ => unreachable!(),
                    };
                    let b = chunk[i];
                    if self.lit_len < expected.len() && b == expected[self.lit_len] {
                        self.lit_buf[self.lit_len] = b;
                        self.lit_len += 1;
                        self.raw_buf.push(b);
                        i += 1;
                        if self.lit_len == expected.len() {
                            self.safe_raw_len = self.raw_buf.len();
                            self.finish_value(base_offset + i);
                        }
                    } else {
                        self.error = true;
                        return Err("invalid literal");
                    }
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn finish_value(&mut self, end_byte: usize) {
        if let Some(top) = self.stack.last_mut() {
            top.expect_val = false;
            top.after_val = true;
            top.has_any_item = true;
            self.state = LexState::Value;
        } else {
            self.consumed_bytes = end_byte;
            self.state = LexState::Done;
        }
    }

    #[inline]
    fn pop_frame(&mut self, end_byte: usize) {
        self.stack.pop();
        self.pending_key_pos = -1;
        self.safe_raw_len = self.raw_buf.len();
        self.finish_value(end_byte);
    }

    /// Produces a valid, healed JSON string in O(1) closing time from the
    /// incrementally maintained `raw_buf`.
    pub fn complete_json(&self) -> String {
        if !self.started || self.raw_buf.is_empty() {
            return String::new();
        }
        if self.state == LexState::Done {
            return unsafe { std::str::from_utf8_unchecked(&self.raw_buf) }.to_string();
        }

        let mut out = Vec::with_capacity(self.raw_buf.len() + self.stack.len() + 8);
        let mut cut = self.safe_raw_len;

        // If inside a partial literal and allowed, complete it.
        if self.state == LexState::Literal && self.lit_len > 0 {
            let (expected, bit): (&[u8], u32) = match self.lit_buf[0] {
                b't' => (b"true", ALLOW_BOOL),
                b'f' => (b"false", ALLOW_BOOL),
                b'n' => (b"null", ALLOW_NULL),
                _ => (b"", 0),
            };
            if (self.allow & bit) != 0 && !expected.is_empty() {
                out.extend_from_slice(&self.raw_buf);
                out.extend_from_slice(&expected[self.lit_len..]);
                self.append_closers(&mut out);
                return unsafe { String::from_utf8_unchecked(out) };
            }
        }

        // Trim incomplete object key / colon / trailing comma.
        if self.pending_key_pos >= 0 && (self.pending_key_pos as usize) <= cut {
            cut = self.pending_key_pos as usize;
        }

        // If inside a string value (not key), close the string quote if ALLOW_STR.
        let in_str_val = !self.in_key
            && matches!(
                self.state,
                LexState::String | LexState::StringEsc | LexState::StringUni
            );
        if in_str_val && (self.allow & ALLOW_STR) != 0 {
            out.extend_from_slice(&self.raw_buf[..cut]);
            out.push(b'"');
            self.append_closers(&mut out);
            return unsafe { String::from_utf8_unchecked(out) };
        }

        // General case: take safe prefix, strip trailing comma if present, close containers.
        let mut slice = &self.raw_buf[..cut];
        while let Some(&last) = slice.last() {
            if matches!(last, b' ' | b'\t' | b'\n' | b'\r') {
                slice = &slice[..slice.len() - 1];
            } else {
                break;
            }
        }
        if slice.last() == Some(&b',') {
            slice = &slice[..slice.len() - 1];
        }
        if slice.is_empty() {
            return String::new();
        }
        out.extend_from_slice(slice);
        self.append_closers(&mut out);
        unsafe { String::from_utf8_unchecked(out) }
    }

    fn append_closers(&self, out: &mut Vec<u8>) {
        for frame in self.stack.iter().rev() {
            match frame.kind {
                ContainerKind::Object => {
                    if (self.allow & ALLOW_OBJ) != 0 {
                        out.push(b'}');
                    }
                }
                ContainerKind::Array => {
                    if (self.allow & ALLOW_ARR) != 0 {
                        out.push(b']');
                    }
                }
            }
        }
    }
}

/// Fast common prefix between two UTF-8 strings (replaces O(N^2) Python `prefix += s[i]`).
pub fn find_common_prefix<'a>(s1: &'a str, s2: &str) -> &'a str {
    let b1 = s1.as_bytes();
    let b2 = s2.as_bytes();
    let n = b1.len().min(b2.len());
    let mut i = 0;
    // Compare 8 bytes at a time (SWAR).
    while i + 8 <= n {
        let w1 = u64::from_ne_bytes(b1[i..i + 8].try_into().unwrap());
        let w2 = u64::from_ne_bytes(b2[i..i + 8].try_into().unwrap());
        if w1 != w2 {
            break;
        }
        i += 8;
    }
    while i < n && b1[i] == b2[i] {
        i += 1;
    }
    // Step back to valid UTF-8 char boundary.
    while i > 0 && !s1.is_char_boundary(i) {
        i -= 1;
    }
    &s1[..i]
}

/// Fast common suffix between two UTF-8 strings.
pub fn find_common_suffix<'a>(s1: &'a str, s2: &str) -> &'a str {
    let b1 = s1.as_bytes();
    let b2 = s2.as_bytes();
    let n = b1.len().min(b2.len());
    let mut i = 0;
    while i < n && b1[b1.len() - 1 - i] == b2[b2.len() - 1 - i] {
        i += 1;
    }
    let mut start = b1.len() - i;
    while start < b1.len() && !s1.is_char_boundary(start) {
        start += 1;
    }
    &s1[start..]
}

/// Equivalent to vLLM's `extract_intermediate_diff(curr, old)` in O(N) time.
pub fn extract_intermediate_diff(curr: &str, old: &str) -> String {
    let suffix = find_common_suffix(curr, old);
    let curr_no_suf = &curr[..curr.len() - suffix.len()];
    let old_no_suf = &old[..old.len() - suffix.len()];
    let prefix = find_common_prefix(curr_no_suf, old_no_suf);
    curr_no_suf[prefix.len()..].to_string()
}

pub fn complete_one_shot(
    s: &str,
    allow: u32,
    max_depth: usize,
    markdown_fence: bool,
    trailing_commas: bool,
) -> Result<String, &'static str> {
    let mut st = IncrementalState::new(
        allow,
        max_depth,
        s.len() + 16,
        markdown_fence,
        trailing_commas,
    );
    st.feed(s.as_bytes())?;
    Ok(st.complete_json())
}
