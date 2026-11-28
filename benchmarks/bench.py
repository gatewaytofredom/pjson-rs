import json
import time

import jiter
import partial_json_parser
from partial_json_parser.core.options import Allow as RefAllow

import pjson_rs
from pjson_rs import Allow


def build_payload(target_bytes: int) -> str:
    items = []
    i = 0
    while len(json.dumps({"tool": "batch_edit", "items": items})) < target_bytes:
        items.append(
            {
                "id": i,
                "path": f"src/module_{i}/handler.py",
                "active": True,
                "score": i + 0.5,
                "content": "def process(x):\n    return x * 2  # realistic tool call text\n",
            }
        )
        i += 1
    return json.dumps({"tool": "batch_edit", "items": items})


def bench(fn, iters: int) -> float:
    fn()  # warmup
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters


def main():
    print("=== Single-shot partial JSON loads (truncated at 75%) ===")
    for label, sz, iters in [
        ("1KB", 1024, 2000),
        ("8KB", 8192, 500),
        ("32KB", 32768, 150),
    ]:
        full = build_payload(sz)
        part = full[: len(full) * 3 // 4]
        part_bytes = part.encode()

        t_ref = bench(lambda: partial_json_parser.loads(part, RefAllow.ALL), iters)
        t_jiter = bench(
            lambda: jiter.from_json(part_bytes, partial_mode="trailing-strings"), iters
        )
        t_pjson = bench(lambda: pjson_rs.loads(part, Allow.ALL), iters)
        t_raw = bench(lambda: pjson_rs.raw_decode(part, Allow.ALL), iters)

        print(
            f"{label:4s} | partial-json-parser: {t_ref * 1e6:8.1f} µs | "
            f"jiter: {t_jiter * 1e6:7.1f} µs | "
            f"pjson_rs.loads: {t_pjson * 1e6:7.1f} µs ({t_ref / t_pjson:5.1f}x vs ref) | "
            f"raw_decode: {t_raw * 1e6:7.1f} µs"
        )

    print("\n=== Streaming 8-byte chunks (vLLM / SGLang tool-call loop) ===")
    for label, sz, iters in [("1KB", 1024, 30), ("8KB", 8192, 5)]:
        full = build_payload(sz)
        chunks = [full[i : i + 8] for i in range(0, len(full), 8)]

        def run_ref():
            acc = ""
            for ch in chunks:
                acc += ch
                try:
                    partial_json_parser.loads(acc, RefAllow.ALL)
                except Exception:
                    pass

        def run_pjson_loads():
            acc = ""
            for ch in chunks:
                acc += ch
                try:
                    pjson_rs.raw_decode(acc, Allow.ALL)
                except Exception:
                    pass

        def run_pjson_stream_complete():
            sp = pjson_rs.StreamParser()
            for ch in chunks:
                sp.feed(ch)
                sp.complete()

        def run_pjson_stream_loads():
            sp = pjson_rs.StreamParser()
            for ch in chunks:
                sp.feed(ch)
                sp.loads()

        t_ref = bench(run_ref, iters)
        t_raw = bench(run_pjson_loads, iters)
        t_sc = bench(run_pjson_stream_complete, iters)
        t_sl = bench(run_pjson_stream_loads, iters)
        print(
            f"{label:4s} ({len(chunks)} chunks) | "
            f"partial-json-parser: {t_ref * 1e3:7.2f} ms | "
            f"pjson_rs.raw_decode: {t_raw * 1e3:6.2f} ms ({t_ref / t_raw:5.1f}x) | "
            f"StreamParser.complete: {t_sc * 1e3:5.2f} ms ({t_ref / t_sc:6.1f}x) | "
            f"StreamParser.loads: {t_sl * 1e3:6.2f} ms ({t_ref / t_sl:5.1f}x)"
        )


if __name__ == "__main__":
    main()
