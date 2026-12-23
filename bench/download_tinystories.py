"""Parallel range downloader for the TinyStoriesV2 train split (2.23 GB) via hf-mirror.

Writes to data/tinystories_train.txt.  Resumable: skips chunks already on disk.
Usage: python bench/_dl_train.py [--size 2227753162] [--workers 8]
"""
import argparse
import os
import sys
import threading
import time
import urllib.request

URL = "https://hf-mirror.com/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"
CHUNK = 8 * 1024 * 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "data", "tinystories_train.txt"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-bytes", type=int, default=0, help="only download this many bytes (0=all)")
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    # discover total size
    req = urllib.request.Request(URL, headers={"Range": "bytes=0-0"})
    r = urllib.request.urlopen(req, timeout=30)
    total = int(r.headers["Content-Range"].split("/")[-1])
    r.read()
    print("total", total, flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if args.max_bytes:
        total = min(total, args.max_bytes)
    n_chunks = (total + CHUNK - 1) // CHUNK
    part_dir = out + ".parts"
    os.makedirs(part_dir, exist_ok=True)
    lock = threading.Lock()
    done = [0]
    t0 = time.time()

    def fetch(i):
        p = os.path.join(part_dir, f"{i:05d}")
        want = min(CHUNK, total - i * CHUNK)
        if os.path.exists(p) and os.path.getsize(p) == want:
            with lock:
                done[0] += 1
            return
        for attempt in range(12):
            try:
                req = urllib.request.Request(URL, headers={"Range": f"bytes={i*CHUNK}-{i*CHUNK+want-1}",
                                                           "User-Agent": "Mozilla/5.0"})
                data = urllib.request.urlopen(req, timeout=60).read()
                if len(data) != want:
                    raise IOError(f"short read {len(data)} != {want}")
                with open(p + ".tmp", "wb") as f:
                    f.write(data)
                os.replace(p + ".tmp", p)
                with lock:
                    done[0] += 1
                    if done[0] % 8 == 0 or done[0] == n_chunks:
                        dt = time.time() - t0
                        mb = done[0] * CHUNK / 1e6
                        print(f"{done[0]}/{n_chunks} chunks {mb:.0f}MB {dt:.0f}s {mb/max(dt,1):.2f}MB/s", flush=True)
                return
            except Exception as e:
                print(f"chunk {i} attempt {attempt} fail {e!r}", flush=True)
                time.sleep(min(60, 4 * (2 ** attempt)))
        raise RuntimeError(f"chunk {i} failed")

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(fetch, range(n_chunks)))
    # assemble
    with open(out, "wb") as fo:
        for i in range(n_chunks):
            with open(os.path.join(part_dir, f"{i:05d}"), "rb") as fi:
                fo.write(fi.read())
    print("assembled", out, os.path.getsize(out), flush=True)


if __name__ == "__main__":
    main()
