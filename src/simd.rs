//! Multi-architecture SIMD string & whitespace scanners (AVX2, SSE2, ARM64 NEON, scalar).
//!
//! `scan_string_fast` scans contiguous JSON string bytes that need no escaping
//! or special handling: stops at `"`, `\`, or any ASCII control byte `< 0x20`.

/// Returns the number of leading bytes in `bytes` that are valid unescaped
/// JSON string payload bytes (neither `"`, `\`, nor `< 0x20`).
#[inline]
pub fn scan_string_fast(bytes: &[u8]) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 32 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked at runtime.
            return unsafe { scan_string_avx2(bytes) };
        }
        if bytes.len() >= 16 {
            // SAFETY: SSE2 is baseline on all x86_64 targets.
            return unsafe { scan_string_sse2(bytes) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if bytes.len() >= 16 {
            // SAFETY: NEON is baseline on all aarch64 targets.
            return unsafe { scan_string_neon(bytes) };
        }
    }
    scan_string_scalar(bytes)
}

#[inline]
pub fn scan_string_scalar(bytes: &[u8]) -> usize {
    let mut i = 0;
    let len = bytes.len();
    while i < len {
        let b = bytes[i];
        if b == b'"' || b == b'\\' || b < 0x20 {
            return i;
        }
        i += 1;
    }
    len
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_string_avx2(bytes: &[u8]) -> usize {
    use std::arch::x86_64::*;

    let quote = _mm256_set1_epi8(b'"' as i8);
    let slash = _mm256_set1_epi8(b'\\' as i8);
    let ctrl_max = _mm256_set1_epi8(0x1F);

    let mut i = 0;
    let len = bytes.len();
    let ptr = bytes.as_ptr();

    while i + 32 <= len {
        let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        let eq_quote = _mm256_cmpeq_epi8(v, quote);
        let eq_slash = _mm256_cmpeq_epi8(v, slash);
        // Unsigned b <= 0x1F  <=>  max_epu8(v, 0x1F) == 0x1F
        let is_ctrl = _mm256_cmpeq_epi8(_mm256_max_epu8(v, ctrl_max), ctrl_max);
        let hit = _mm256_or_si256(_mm256_or_si256(eq_quote, eq_slash), is_ctrl);
        let mask = _mm256_movemask_epi8(hit) as u32;
        if mask != 0 {
            return i + mask.trailing_zeros() as usize;
        }
        i += 32;
    }

    if i + 16 <= len {
        return i + scan_string_sse2(&bytes[i..]);
    }
    i + scan_string_scalar(&bytes[i..])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn scan_string_sse2(bytes: &[u8]) -> usize {
    use std::arch::x86_64::*;

    let quote = _mm_set1_epi8(b'"' as i8);
    let slash = _mm_set1_epi8(b'\\' as i8);
    let ctrl_max = _mm_set1_epi8(0x1F);

    let mut i = 0;
    let len = bytes.len();
    let ptr = bytes.as_ptr();

    while i + 16 <= len {
        let v = _mm_loadu_si128(ptr.add(i) as *const __m128i);
        let eq_quote = _mm_cmpeq_epi8(v, quote);
        let eq_slash = _mm_cmpeq_epi8(v, slash);
        let is_ctrl = _mm_cmpeq_epi8(_mm_max_epu8(v, ctrl_max), ctrl_max);
        let hit = _mm_or_si128(_mm_or_si128(eq_quote, eq_slash), is_ctrl);
        let mask = _mm_movemask_epi8(hit) as u32;
        if mask != 0 {
            return i + mask.trailing_zeros() as usize;
        }
        i += 16;
    }

    i + scan_string_scalar(&bytes[i..])
}

#[cfg(target_arch = "aarch64")]
unsafe fn scan_string_neon(bytes: &[u8]) -> usize {
    use std::arch::aarch64::*;

    let quote = vdupq_n_u8(b'"');
    let slash = vdupq_n_u8(b'\\');
    let ctrl = vdupq_n_u8(0x20);

    let mut i = 0;
    let len = bytes.len();
    let ptr = bytes.as_ptr();

    while i + 16 <= len {
        let v = vld1q_u8(ptr.add(i));
        let eq_quote = vceqq_u8(v, quote);
        let eq_slash = vceqq_u8(v, slash);
        let is_ctrl = vcltq_u8(v, ctrl);
        let hit = vorrq_u8(vorrq_u8(eq_quote, eq_slash), is_ctrl);
        if vmaxvq_u8(hit) != 0 {
            return i + scan_string_scalar(&bytes[i..i + 16]);
        }
        i += 16;
    }

    i + scan_string_scalar(&bytes[i..])
}

/// Skips leading JSON whitespace (`' '`, `'\t'`, `'\n'`, `'\r'`).
#[inline]
pub fn skip_ws_fast(bytes: &[u8]) -> usize {
    let mut i = 0;
    let len = bytes.len();
    while i < len {
        match bytes[i] {
            b' ' | b'\t' | b'\n' | b'\r' => i += 1,
            _ => return i,
        }
    }
    len
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_matches_scalar_all_alignments_and_lengths() {
        let specials: &[u8] = &[b'"', b'\\', 0x00, 0x01, 0x0A, 0x0D, 0x1F];
        let mut buf = [b'a'; 192];

        for align in 0..32 {
            for len in 0..=128 {
                let slice = &buf[align..align + len];
                assert_eq!(scan_string_fast(slice), scan_string_scalar(slice));
                assert_eq!(scan_string_fast(slice), len);
            }
        }

        // Place every special byte at every position across SIMD boundaries.
        for &sp in specials {
            for pos in 0..96 {
                buf.fill(b'x');
                buf[pos] = sp;
                for align in 0..=pos.min(32) {
                    let slice = &buf[align..align + 96];
                    assert_eq!(
                        scan_string_fast(slice),
                        scan_string_scalar(slice),
                        "mismatch for special=0x{sp:02x} pos={pos} align={align}"
                    );
                }
            }
        }
    }

    #[test]
    fn simd_passes_valid_utf8_high_bytes() {
        let s = "hello 🚀 world 日本語 café ".repeat(8);
        let b = s.as_bytes();
        assert_eq!(scan_string_fast(b), b.len());
        assert_eq!(scan_string_fast(b), scan_string_scalar(b));
    }
}
