#!/usr/bin/env python3
"""Fetches a public test set by its fixture manifest and checks its hashes
(plans/fv/evaluation.md §8.4). The data goes outside the repository.

    python3 xtask/datasets.py fetch NAME          # every file of the set's checksum list
    python3 xtask/datasets.py pin NAME PREFIX...  # print checksum lines for new files

The folder is $PARALLAXCRAFT_DATASETS, else ~/.cache/parallaxcraft/datasets; the evaluator
reads the same one. A manifest's [download] has either `base` (a file's address is base +
its path) or `parts` (the parts of one split zip, in order; only the listed members are
fetched, by byte range) with an optional `member_prefix`.
"""

import hashlib
import os
import shutil
import struct
import sys
import tomllib
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

MANIFESTS = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
CHUNK = 1 << 20
# Free space that a download leaves on the disk.
RESERVE = 20 << 30


def datasets_dir():
    named = os.environ.get("PARALLAXCRAFT_DATASETS")
    return Path(named) if named else Path.home() / ".cache" / "parallaxcraft" / "datasets"


def request(url, first=None, length=None):
    headers = {"User-Agent": "parallaxcraft-datasets"}
    if first is not None:
        headers["Range"] = f"bytes={first}-{first + length - 1}"
    response = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=300)
    if first is not None and response.status != 206:
        raise SystemExit(f"{url}: the server ignored the byte range")
    return response


class SplitZip:
    """One zip split into parts, read by byte ranges."""

    def __init__(self, urls):
        self.urls = urls
        self.sizes = {}
        for i, url in enumerate(urls):
            with request(url, 0, 1) as r:
                self.sizes[i] = int(r.headers["Content-Range"].rsplit("/", 1)[1])
        self.members = self._directory()

    def read(self, disk, offset, length):
        out = bytearray()
        while len(out) < length:
            while offset >= self.sizes[disk]:
                offset -= self.sizes[disk]
                disk += 1
            take = min(length - len(out), self.sizes[disk] - offset)
            with request(self.urls[disk], offset, take) as r:
                got = r.read()
            if len(got) != take:
                raise SystemExit(f"{self.urls[disk]}: a short read")
            out += got
            offset += take
        return bytes(out)

    def _directory(self):
        last = len(self.urls) - 1
        tail_at = max(0, self.sizes[last] - 70000)
        tail = self.read(last, tail_at, self.sizes[last] - tail_at)
        end = tail.rfind(b"PK\x05\x06")
        if end < 0:
            raise SystemExit("no zip directory in the last part")
        disk, count, size, offset = struct.unpack("<2xH2xHII", tail[end + 4 : end + 20])
        if count == 0xFFFF or size == 0xFFFFFFFF or offset == 0xFFFFFFFF or disk == 0xFFFF:
            locator = tail.rfind(b"PK\x06\x07", 0, end)
            at_disk, at = struct.unpack("<IQ", tail[locator + 4 : locator + 16])
            record = self.read(at_disk, at, 56)
            disk = struct.unpack("<I", record[20:24])[0]
            count, size, offset = struct.unpack("<QQQ", record[32:56])
        data = self.read(disk, offset, size)
        members, at = {}, 0
        while at + 46 <= len(data) and data[at : at + 4] == b"PK\x01\x02":
            method = struct.unpack("<H", data[at + 10 : at + 12])[0]
            crc, csize, usize, nlen, elen, clen, start = struct.unpack(
                "<IIIHHHH", data[at + 16 : at + 36]
            )
            header = struct.unpack("<I", data[at + 42 : at + 46])[0]
            name = data[at + 46 : at + 46 + nlen].decode("utf-8")
            extra = data[at + 46 + nlen : at + 46 + nlen + elen]
            e = 0
            while e + 4 <= len(extra):
                tag, n = struct.unpack("<HH", extra[e : e + 4])
                if tag == 1:
                    field = extra[e + 4 : e + 4 + n]
                    if usize == 0xFFFFFFFF:
                        usize, field = struct.unpack("<Q", field[:8])[0], field[8:]
                    if csize == 0xFFFFFFFF:
                        csize, field = struct.unpack("<Q", field[:8])[0], field[8:]
                    if header == 0xFFFFFFFF:
                        header, field = struct.unpack("<Q", field[:8])[0], field[8:]
                    if start == 0xFFFF:
                        start = struct.unpack("<I", field[:4])[0]
                e += 4 + n
            if not name.endswith("/"):
                members[name] = (method, crc, csize, usize, start, header)
            at += 46 + nlen + elen + clen
        return members

    def member(self, name):
        if name not in self.members:
            raise SystemExit(f"{name}: not in the archive")
        method, crc, csize, usize, disk, header = self.members[name]
        nlen, elen = struct.unpack("<HH", self.read(disk, header, 30)[26:30])
        data = self.read(disk, header + 30 + nlen + elen, csize)
        if method == 8:
            data = zlib.decompress(data, -15)
        elif method != 0:
            raise SystemExit(f"{name}: compression method {method}")
        if len(data) != usize or zlib.crc32(data) != crc:
            raise SystemExit(f"{name}: damaged in transfer")
        return data


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def get(download, archive, path, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if archive:
        part.write_bytes(archive.member(download.get("member_prefix", "") + path))
    else:
        with request(download["base"] + urllib.parse.quote(path)) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, CHUNK)
    return part


def main(argv):
    if len(argv) < 2 or argv[0] not in ("fetch", "pin"):
        raise SystemExit(__doc__)
    manifest = tomllib.loads((MANIFESTS / f"{argv[1]}.toml").read_text(encoding="utf-8"))
    download = manifest.get("download")
    if not download:
        raise SystemExit(f"{argv[1]}: the manifest has no [download]")
    root = datasets_dir() / manifest["root"]
    root.mkdir(parents=True, exist_ok=True)
    archive = SplitZip(download["parts"]) if "parts" in download else None

    if argv[0] == "pin":
        prefix = download.get("member_prefix", "")
        skip = tuple(download.get("skip_suffixes", []))
        paths = []
        for wanted in argv[2:]:
            if archive:
                found = [
                    n[len(prefix) :]
                    for n in archive.members
                    if n.startswith(prefix + wanted) and not (skip and n.endswith(skip))
                ]
                paths += sorted(found)
            else:
                paths.append(wanted)
        for path in paths:
            dest = root / path
            if not dest.exists():
                get(download, archive, path, dest).replace(dest)
            print(f"{file_hash(dest)}  {path}", flush=True)
        return

    pins = (MANIFESTS / manifest["checksums"]["file"]).read_text(encoding="utf-8").splitlines()
    if download["bytes"] + RESERVE > shutil.disk_usage(root).free:
        raise SystemExit(f"{argv[1]}: {download['bytes']} bytes do not fit with the reserve")
    bad = []
    for line in filter(str.strip, pins):
        expected, path = line.split("  ", 1)
        dest = root / path
        if dest.exists() and file_hash(dest) == expected:
            continue
        part = get(download, archive, path, dest)
        found = file_hash(part)
        if found == expected:
            part.replace(dest)
        else:
            bad.append(f"{path}: hash {found}, pinned {expected} (kept as {part.name})")
    if bad:
        raise SystemExit("\n".join(bad))
    print(f"{argv[1]}: {len(pins)} files in {root} match their hashes")


if __name__ == "__main__":
    main(sys.argv[1:])
