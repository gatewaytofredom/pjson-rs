"""SIMD-accelerated streaming partial JSON parser for Python."""

from enum import IntFlag

from ._pjson_rs import (
    StreamParser,
    complete,
    extract_intermediate_diff,
    find_common_prefix,
    loads,
    raw_decode,
)


class Allow(IntFlag):
    """Bitflags controlling which truncated JSON types are allowed (1:1 with partial-json-parser)."""

    STR = 1
    NUM = 2
    ARR = 4
    OBJ = 8
    NULL = 16
    BOOL = 32
    NAN = 64
    INFINITY = 128
    _INFINITY = 256
    INF = INFINITY | _INFINITY
    SPECIAL = NAN | INF
    ATOM = STR | NUM | NULL | BOOL
    COLLECTION = ARR | OBJ
    ALL = ATOM | COLLECTION | SPECIAL


__all__ = [
    "Allow",
    "StreamParser",
    "complete",
    "extract_intermediate_diff",
    "find_common_prefix",
    "loads",
    "raw_decode",
]
