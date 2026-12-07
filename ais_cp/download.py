"""Downloader for the daily AIS archives of the Danish Maritime Authority (http://aisdata.ais.dk/).

    python -m ais_cp.download --start 2025-06-01 --end 2025-07-26 --out data/raw
"""
import argparse
import datetime as dt
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = "http://aisdata.ais.dk/"


def session():
    s = requests.Session()
    retry = Retry(total=6, connect=6, read=6, backoff_factor=2.0, status_forcelist=(500, 502, 503, 504),
                  allowed_methods=("HEAD", "GET"))
    s.mount("http://", HTTPAdapter(max_retries=retry))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def file_names(start: str, end: str):
    d0, d1 = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    return [f"aisdk-{(d0 + dt.timedelta(days=i)).isoformat()}.zip" for i in range((d1 - d0).days + 1)]


def remote_size(name: str, s=None):
    s = s or session()
    r = s.head(BASE + name, timeout=30)
    r.raise_for_status()
    return int(r.headers.get("Content-Length", -1))


def download(name: str, out: Path, chunk=1 << 20, attempts=5):
    out.mkdir(parents=True, exist_ok=True)
    dest, part = out / name, out / (name + ".part")
    s = session()
    size = remote_size(name, s)
    if dest.exists() and dest.stat().st_size == size:
        return dest, "exists"
    for k in range(attempts):
        have = part.stat().st_size if part.exists() else 0
        if have >= size:
            break
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with s.get(BASE + name, stream=True, timeout=60, headers=headers) as r:
                r.raise_for_status()
                mode = "ab" if (have and r.status_code == 206) else "wb"
                with open(part, mode) as fh:
                    for block in r.iter_content(chunk):
                        fh.write(block)
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
            print(f"attempt {k + 1} interrupted: {e}; resuming")
            time.sleep(5 * (k + 1))
    if not part.exists() or part.stat().st_size != size:
        raise IOError(f"size mismatch for {name}: {part.stat().st_size if part.exists() else 0} != {size}")
    part.rename(dest)
    return dest, "downloaded"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    names = file_names(a.start, a.end)
    if a.dry_run:
        total = 0
        for n in names:
            s = remote_size(n)
            total += max(s, 0)
            print(f"{n}\t{s / 1e6:.1f} MB")
        print(f"{len(names)} files, {total / 1e9:.2f} GB")
        return
    failed = []
    for rnd in range(3):
        todo = names if rnd == 0 else failed
        failed = []
        for n in todo:
            try:
                path, status = download(n, Path(a.out))
                print(time.strftime("%H:%M:%S"), status, path, flush=True)
            except Exception as e:
                print(time.strftime("%H:%M:%S"), "FAILED", n, repr(e), flush=True)
                failed.append(n)
        if not failed:
            break
        time.sleep(60)
    if failed:
        print("STILL_FAILED", " ".join(failed), flush=True)
        raise SystemExit(2)
    print("ALL_DOWNLOADED", len(names), flush=True)


if __name__ == "__main__":
    main()
