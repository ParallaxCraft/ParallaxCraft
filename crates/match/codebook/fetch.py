"""Fetch the training images of the VLAD codebook (plans/fv/sparse.md 5.3 "By similarity").

Usage: fetch.py LIST DIR

Reads LIST (training-images.tsv: its header says what each column is) and writes each image to
DIR/<set>/<n>.<ext>, where n is the image's row number in the list (from 0), after checking it
against its row: the CRC-32 of a zip member, or the git blob id of a repository file, and its size.
Any difference stops the script with an error; nothing unchecked is kept. A file already in DIR
that passes its check is not fetched again.

BlendedMVS members are read from the split zip of its GitHub release with an HTTP range from the
member's local header (absolute ranges only), inflated as raw deflate; a member that runs past
the end of its part continues at the start of the next part. OpenDroneMap files are read from
raw.githubusercontent.com at the commit pinned in the list.

Standard library only. The images are not committed (ATTRIBUTION.md).
"""

import hashlib
import os
import struct
import sys
import time
import urllib.request
import zlib

RELEASE = "https://github.com/YoYo000/BlendedMVS/releases/download/"
RAW = "https://raw.githubusercontent.com/"
# The size of each part of the split zip but the last (the release's parts are equal).
PART_BYTES = 1_950_000_000
LOCAL_HEADER = 30


def get(url, first=None, last=None, tries=4):
    """The bytes of url, or of its range first..=last."""
    for attempt in range(tries):
        req = urllib.request.Request(url, headers={"User-Agent": "codebook-fetch"})
        if first is not None:
            req.add_header("Range", f"bytes={first}-{last}")
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if first is not None and len(data) != last - first + 1:
                raise OSError(f"{url}: asked {last - first + 1} bytes, got {len(data)}")
            return data
        except OSError as e:
            if attempt + 1 == tries:
                raise
            print(f"retry {url}: {e}", file=sys.stderr)
            time.sleep(2 * (attempt + 1))
    raise OSError(url)


def next_part(source):
    """The part after source (`v1.0.0/BlendedMVS.z07` gives `.z08`; after `.z15` the `.zip`)."""
    tag, name = source.rsplit("/", 1)
    stem, ext = name.rsplit(".", 1)
    n = int(ext[1:]) + 1
    return f"{tag}/{stem}.z{n:02d}" if n <= 15 else f"{tag}/{stem}.zip"


def spanned(source, first, count):
    """count bytes from offset first of part source, running on into the next parts."""
    out = b""
    while count > 0:
        take = min(count, PART_BYTES - first)
        out += get(RELEASE + source, first, first + take - 1)
        count -= take
        if count > 0:
            source, first = next_part(source), 0
    return out


def blended(source, path, fields):
    offset, deflated, size = int(fields["offset"]), int(fields["deflated"]), int(fields["size"])
    head = spanned(source, offset, LOCAL_HEADER)
    sig, _, _, method, _, _, _, _, _, name_len, extra_len = struct.unpack("<IHHHHHIIIHH", head)
    if sig != 0x04034B50 or method != 8:
        raise ValueError(f"{path}: not a deflated local header at {source}:{offset}")
    start = offset + LOCAL_HEADER + name_len + extra_len
    name = spanned(source, offset + LOCAL_HEADER, name_len).decode()
    if name != path:
        raise ValueError(f"{path}: the member at {source}:{offset} is {name}")
    # The data may begin in the next part.
    part, at = source, start
    while at >= PART_BYTES:
        part, at = next_part(part), at - PART_BYTES
    data = zlib.decompressobj(-15).decompress(spanned(part, at, deflated))
    want = int(fields["crc32"], 16)
    if len(data) != size or zlib.crc32(data) != want:
        raise ValueError(f"{path}: crc32 or size differs")
    return data


def blob_id(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def odm(source, path, fields):
    repo, commit = source.split("@")
    data = get(f"{RAW}{repo}/{commit}/{path}")
    if len(data) != int(fields["size"]) or blob_id(data) != fields["git-blob"]:
        raise ValueError(f"{source}/{path}: git blob id or size differs")
    return data


def check(kind, data, fields):
    if len(data) != int(fields["size"]):
        return False
    if kind == "blendedmvs":
        return zlib.crc32(data) == int(fields["crc32"], 16)
    return blob_id(data) == fields["git-blob"]


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(sys.argv[1], encoding="utf-8") as listed:
        rows = [line.rstrip("\n").split("\t") for line in listed if line.strip() and not line.startswith("#")]
    out = sys.argv[2]
    for n, row in enumerate(rows):
        kind, source, path = row[0], row[1], row[2]
        fields = dict(c.split("=", 1) for c in row[3:] if "=" in c)
        ext = path.rsplit(".", 1)[1].lower()
        folder = os.path.join(out, kind)
        os.makedirs(folder, exist_ok=True)
        target = os.path.join(folder, f"{n:04d}.{ext}")
        if os.path.exists(target):
            with open(target, "rb") as f:
                if check("blendedmvs" if kind == "blendedmvs" else "odm", f.read(), fields):
                    continue
        data = blended(source, path, fields) if kind == "blendedmvs" else odm(source, path, fields)
        with open(target + ".part", "wb") as f:
            f.write(data)
        os.replace(target + ".part", target)
        print(f"{n + 1}/{len(rows)} {kind} {path}", flush=True)


if __name__ == "__main__":
    main()
