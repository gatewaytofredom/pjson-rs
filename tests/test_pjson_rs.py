import json
import math
import random
import tracemalloc
from concurrent.futures import ThreadPoolExecutor

import partial_json_parser
import pjson_rs
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from partial_json_parser.core.options import Allow as RefAllow
from pjson_rs import Allow

# ---------------------------------------------------------------------------
# Layer 1: Parity & Differential Property-Based Fuzzing (Hypothesis)
# ---------------------------------------------------------------------------

json_primitives = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-(10**18), max_value=10**18),
    st.floats(allow_nan=False, allow_infinity=False, width=64),
    st.text(
        alphabet=st.characters(blacklist_categories=("Cs",)),
        max_size=40,
    ),
)

json_values = st.recursive(
    json_primitives,
    lambda children: st.one_of(
        st.lists(children, max_size=6),
        st.dictionaries(
            st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=16),
            children,
            max_size=6,
        ),
    ),
    max_leaves=25,
)


@given(val=json_values, seed=st.integers(min_value=0, max_value=10000))
@settings(max_examples=200, deadline=None)
def test_hypothesis_differential_streaming_and_raw_decode(val, seed):
    encoded = json.dumps(val, ensure_ascii=False)
    # 1. Exact round-trip on complete JSON (both str and bytes).
    assert pjson_rs.loads(encoded) == val
    assert pjson_rs.loads(encoded.encode("utf-8")) == val

    # 2. raw_decode with trailing data returns exact char offset.
    trailing = "   <<<TRAILING>>> 🚀"
    obj, end_idx = pjson_rs.raw_decode(encoded + trailing)
    assert obj == val
    assert (encoded + trailing)[end_idx:] == trailing

    # 3. Random truncation slices produce valid Python objects & valid JSON.
    rng = random.Random(seed)
    sp = pjson_rs.StreamParser()
    pos = 0
    raw_bytes = encoded.encode("utf-8")
    while pos < len(raw_bytes):
        step = rng.randint(1, 9)
        sp.feed(raw_bytes[pos : pos + step])
        snap = sp.complete()
        if snap:
            assert json.loads(snap) == pjson_rs.loads(snap)
        pos += step
    if isinstance(val, (dict, list, str, bool)) or val is None:
        assert sp.done()
    assert sp.consumed() == len(encoded)
    assert sp.loads() == val


@pytest.mark.parametrize(
    "text",
    [
        "{}",
        "[]",
        '{"a": 1, "b": "hello", "c": true, "d": false, "e": null}',
        '{"name": "Ali',
        '{"name": "Alice", "age": 30',
        '{"items": [1, 2, 3',
        '{"items": [1, 2,',
        '{"nested": {"a": [1, {"b": "x',
        '{"a": 1, "b":',
        '{"a": 1, "b',
        '{"a": 1,',
        '{"s": "escaped \\"quote\\" and \\n newline',
        '{"s": "trailing backslash \\',
        '{"s": "unicode \\u0041 and partial \\u00',
        '{"s": "emoji \\uD83D\\uDE00 ok"}',
        '{"n": 123.45',
        '{"n": 12.',
        '{"n": 1e',
        '{"ok": tr',
        '{"ok": fal',
        '{"val": nu',
        '{"arr": [1, "a", true, null, {"k": "v"}',
    ],
)
def test_loads_parity_with_partial_json_parser(text: str):
    got = pjson_rs.loads(text, Allow.ALL)
    assert pjson_rs.loads(text.encode("utf-8"), Allow.ALL) == got
    assert pjson_rs.loads(bytearray(text.encode("utf-8")), Allow.ALL) == got
    try:
        ref = partial_json_parser.loads(text, RefAllow.ALL)
    except (json.JSONDecodeError, AssertionError, IndexError, ValueError):
        assert isinstance(got, (dict, list, str, int, float, bool, type(None)))
    else:
        assert got == ref, f"mismatch on {text!r}: got={got!r} ref={ref!r}"


# ---------------------------------------------------------------------------
# Layer 2: Adversarial Inputs, UTF-8 Splitting, and Exception ABI
# ---------------------------------------------------------------------------


def test_truncated_surrogate_stays_valid_utf8():
    got = pjson_rs.loads('{"s": "partial surrogate \\uD83D', Allow.ALL)
    assert got == {"s": "partial surrogate "}
    got["s"].encode("utf-8")


def test_split_multibyte_utf8_across_bytes_chunks():
    # Split 4-byte emoji 🚀 (\xf0\x9f\x9a\x80) byte-by-byte across feed() calls.
    payload = '{"msg": "hi 🚀 日本語"}'.encode()
    sp = pjson_rs.StreamParser()
    for i in range(len(payload)):
        sp.feed(payload[i : i + 1])
        snap = sp.complete()
        if snap:
            json.loads(snap)
    assert sp.done()
    assert sp.loads() == {"msg": "hi 🚀 日本語"}


def test_invalid_utf8_raises_unicode_decode_error():
    with pytest.raises(UnicodeDecodeError):
        pjson_rs.loads(b'{"a": "\xff\xfe"}')
    sp = pjson_rs.StreamParser()
    with pytest.raises(UnicodeDecodeError):
        sp.feed(b'{"a": "\xff\xfe"}')


def test_invalid_type_raises_type_error():
    with pytest.raises(TypeError):
        pjson_rs.loads(123)  # type: ignore[arg-type]
    sp = pjson_rs.StreamParser()
    with pytest.raises(TypeError):
        sp.feed(123)  # type: ignore[arg-type]


def test_uniform_json_decode_error_abi():
    for bad in [
        "",
        "   ",
        '{"a": 1} extra',
        '{"a": "\\z"}',
        '{"a": "\\uZZZZ"}',
        '{"a": "raw\x00nul"}',
        '{"a": "raw\nnewline"}',
        "[" * 600,  # exceeds default max_depth=512
    ]:
        with pytest.raises(json.JSONDecodeError) as exc_info:
            pjson_rs.loads(bad, Allow.ALL)
        err = exc_info.value
        assert isinstance(err.msg, str) and len(err.msg) > 0
        assert isinstance(err.pos, int) and err.pos >= 0
        assert err.lineno >= 1 and err.colno >= 1

    # StreamParser.feed also raises json.JSONDecodeError on syntax error.
    sp = pjson_rs.StreamParser()
    with pytest.raises(json.JSONDecodeError):
        sp.feed('{"a": "\\z"}')


def test_allow_flags_strictness():
    with pytest.raises(json.JSONDecodeError):
        pjson_rs.loads('"unclosed', Allow.OBJ | Allow.ARR)
    assert pjson_rs.loads('"unclosed', Allow.STR) == "unclosed"
    assert math.isnan(pjson_rs.loads("Na", Allow.NAN))
    assert math.isinf(pjson_rs.loads("Inf", Allow.INFINITY))
    assert pjson_rs.loads("-Inf", Allow._INFINITY) == float("-inf")


def test_raw_decode_extra_data_and_unicode_offset():
    s = '  {"emoji": "🚀🔥", "x": 42}  trailing text here'
    obj, end_idx = pjson_rs.raw_decode(s, Allow.ALL)
    assert obj == {"emoji": "🚀🔥", "x": 42}
    assert s[end_idx:] == "  trailing text here"


def test_vllm_diff_helpers_and_repr():
    assert (
        pjson_rs.find_common_prefix("hello world 🚀!", "hello world 🚀?")
        == "hello world 🚀"
    )
    assert (
        pjson_rs.extract_intermediate_diff('{"a": "hello world"}', '{"a": "hello"}')
        == " world"
    )
    sp = pjson_rs.StreamParser()
    assert "StreamParser(" in repr(sp)


# ---------------------------------------------------------------------------
# Layer 4: Concurrency & Refcount Leak Stress Tests
# ---------------------------------------------------------------------------


def test_multithreaded_concurrency():
    payload = '{"tool":"edit","lines":["a","b","c"],"ok":true,"n":42}'

    def worker(idx: int) -> None:
        sp = pjson_rs.StreamParser()
        for _ in range(300):
            assert pjson_rs.loads(payload[:18]) == {"tool": "edit"}
            obj, end = pjson_rs.raw_decode(payload + " trailing")
            assert obj["n"] == 42 and end == len(payload)
            sp.reset()
            sp.feed(payload[:20])
            sp.feed(payload[20:])
            assert sp.done() and sp.loads()["ok"] is True

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(worker, range(8)))


def test_no_memory_leak_over_iterations():
    payload = '{"a": "hello world", "b": [1, 2, 3], "c": {"k": true}}'
    # Warm up
    for _ in range(500):
        pjson_rs.loads(payload[:30])
    tracemalloc.start()
    snap1 = tracemalloc.take_snapshot()
    for _ in range(20_000):
        pjson_rs.loads(payload[:30])
        pjson_rs.raw_decode(payload + " tail")
    snap2 = tracemalloc.take_snapshot()
    tracemalloc.stop()
    total_diff = sum(stat.size_diff for stat in snap2.compare_to(snap1, "lineno"))
    # Allow small interpreter/cache noise, fail on real leaks (>512 KB).
    assert total_diff < 512 * 1024, f"possible memory leak: +{total_diff} bytes"


def test_markdown_fence_and_trailing_commas():
    fenced = 'Sure! Here is the JSON:\n```json\n{"a": 1, "b": [2, 3,],}\n```\nDone!'
    assert pjson_rs.loads(fenced, markdown_fence=True, trailing_commas=True) == {
        "a": 1,
        "b": [2, 3],
    }
    assert (
        pjson_rs.complete(fenced, markdown_fence=True, trailing_commas=True)
        == '{"a":1,"b":[2,3]}'
    )

    # Strict by default: trailing comma raises JSONDecodeError when trailing_commas=False.
    with pytest.raises(json.JSONDecodeError):
        pjson_rs.loads('{"a": 1,}')
    with pytest.raises(json.JSONDecodeError):
        pjson_rs.loads("[1, 2,]")

    # Streaming markdown fence + trailing commas across split chunks.
    sp = pjson_rs.StreamParser(markdown_fence=True, trailing_commas=True)
    for ch in ["Here you go:\n``", '`json\n{"x": [1, 2,], "ok": tr', "ue,}\n```"]:
        sp.feed(ch)
        snap = sp.complete()
        if snap:
            json.loads(snap)
    assert sp.done()
    assert sp.loads() == {"x": [1, 2], "ok": True}
