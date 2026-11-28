from enum import IntFlag
from typing import Any, TypeAlias, final

_InputData: TypeAlias = str | bytes | bytearray

__all__ = [
    "Allow",
    "StreamParser",
    "complete",
    "extract_intermediate_diff",
    "find_common_prefix",
    "loads",
    "raw_decode",
]

class Allow(IntFlag):
    STR = 1
    NUM = 2
    ARR = 4
    OBJ = 8
    NULL = 16
    BOOL = 32
    NAN = 64
    INFINITY = 128
    _INFINITY = 256
    INF = 384
    SPECIAL = 448
    ATOM = 51
    COLLECTION = 12
    ALL = 511

def loads(
    s: _InputData,
    allow: int = ...,
    max_depth: int = ...,
    *,
    markdown_fence: bool = ...,
    trailing_commas: bool = ...,
) -> Any: ...
def raw_decode(
    s: _InputData,
    allow: int = ...,
    max_depth: int = ...,
    *,
    markdown_fence: bool = ...,
    trailing_commas: bool = ...,
) -> tuple[Any, int]: ...
def complete(
    s: _InputData,
    allow: int = ...,
    max_depth: int = ...,
    *,
    markdown_fence: bool = ...,
    trailing_commas: bool = ...,
) -> str: ...
def find_common_prefix(s1: str, s2: str) -> str: ...
def extract_intermediate_diff(curr: str, old: str) -> str: ...

@final
class StreamParser:
    def __new__(
        cls,
        allow: int = ...,
        max_depth: int = ...,
        initial_capacity: int = ...,
        *,
        markdown_fence: bool = ...,
        trailing_commas: bool = ...,
    ) -> StreamParser: ...
    def feed(self, delta: _InputData) -> None: ...
    def complete(self) -> str: ...
    def loads(self) -> Any: ...
    def done(self) -> bool: ...
    def consumed(self) -> int: ...
    def reset(self) -> None: ...
