# Artifact format

This document fixes the bytes of ParallaxCraft artifacts (`plans/fv/platform.md` §3.4). The code is
`parallaxcraft-artifact`. A change of any value here is a new container version or a new schema
version, never a silent change.

## Two kinds of names

Every artifact is named by a 256-bit BLAKE3 hash, written as 64 lower-case hex digits.

| Kind | Name | Use |
| --- | --- | --- |
| Plain file | `BLAKE3(bytes)` (the plain hash mode) | Source copies, revision manifests, files that are not containers |
| Container | `BLAKE3-derive-key("ParallaxCraft 2026-12-06 artifact container v1 name", header ‖ table)` | All typed data |

The two hash modes keep the two kinds of names apart. The chunk table holds the plain BLAKE3 hash
of each chunk's stored bytes, so the container name covers every byte, and a chunk can be checked
alone before it is used.

## Container version 1

All numbers are little-endian.

### Header (96 bytes)

| Offset | Size | Field | Value |
| --- | --- | --- | --- |
| 0 | 8 | magic | `50 58 43 41 52 54 31 0A` (`"PXCART1\n"`) |
| 8 | 4 | container version (u32) | 1 |
| 12 | 4 | schema version (u32) | the version of the kind |
| 16 | 4 | header length (u32) | 96 |
| 20 | 4 | chunk count (u32) | at most 2^20 |
| 24 | 8 | table length (u64) | chunk count × 80 |
| 32 | 8 | container length (u64) | the length of the whole file |
| 40 | 32 | kind | ASCII `[a-z0-9._]`, 1 to 32 bytes, zero padded |
| 72 | 4 | flags (u32) | 0 |
| 76 | 20 | reserved | zero |

### Chunk table (80 bytes for each chunk)

Entries are in ascending chunk id order; ids are unique.

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 4 | chunk id (u32) |
| 4 | 2 | codec (u16): see [Chunk codecs](#chunk-codecs) |
| 6 | 2 | reserved, zero |
| 8 | 8 | element count (u64) |
| 16 | 8 | offset of the stored bytes from the start of the container (u64) |
| 24 | 8 | stored length (u64) |
| 32 | 8 | unpacked length (u64); equal to the stored length for codec 0 |
| 40 | 32 | BLAKE3 hash of the stored bytes |
| 72 | 8 | reserved, zero |

### Chunks

The first chunk starts at the first multiple of 8 after the table. Each later chunk starts at the
first multiple of 8 after the end of the chunk before it. The gaps are zero bytes. The container
ends at the end of its last chunk. There are no other bytes.

### Chunk codecs

Each chunk is coded on its own (`parallaxcraft_artifact::codec`), so a reader of one tile or band
decodes only its chunk. The hash in the table is the hash of the stored bytes: a chunk is checked
before it is decoded.

| Code | Codec | Stored bytes |
| --- | --- | --- |
| 0 | none | the unpacked bytes |
| 1 | LZ4 | one LZ4 block (the block format of LZ4, `lz4_flex::block`), no size prefix |
| 3 | record filter, then LZ4 | the layout, then one LZ4 block of the filtered bytes |

Codes 2 and 4 are reserved for Zstandard, unfiltered and filtered; this version has no encoder
or decoder for them (an unknown code is an unsupported version).

**The layout** of a filtered chunk: a `u32` segment count (1 to 64), then 16 bytes a segment: `u64`
length, `u8` lane bytes (1, 2, 4 or 8), `u8` lanes (1 to 32), `u8` mode, five zero bytes. The
segments cover the unpacked bytes in order, each a whole number of records of `lanes` values of
`lane bytes` each. The filtered bytes are as long as the unpacked bytes.

**The modes** (a segment's bytes, `r` = lane bytes × lanes, `m` records):

| Mode | Filtered bytes of the segment |
| --- | --- |
| 0 copy | the bytes as they are |
| 1 planes, byte difference | `r` planes of `m` bytes, plane `p` holding byte `p` of every record in record order; then in each plane each byte less the byte before it (wrapping; the first stays) |

The difference acts on the stored bits, never on floating-point values, so the decoded bytes are
the unpacked bytes bit for bit (NaN payloads and invalid markers included). It starts again at
each segment of each chunk. This filter is ParallaxCraft's own; it is not the floating-point
predictor of TIFF.

**Which codec.** The writer codes the chunks of a kind with the coder of the kind
(`codec::coder_of`: none or LZ4), filtered when the writer describes the chunk as records of
numbers. A chunk under 64 bytes or over `0x7e00_0000` bytes (the input limit of one LZ4 block), a
reference list, a raw chunk (`ContainerWriter::raw_chunk`: a packed item, a pack index), and a
chunk whose coded bytes are not shorter than its unpacked bytes are stored with codec 0. The coder and the filter of a kind are part of the kernel version of every task kind
that writes it.

**Decoder checks.** The layout is checked before it is used: the count, lengths that are whole
records and add up to the unpacked length, known lane sizes and modes, zero bytes. A decoder writes
at most the unpacked length, a different length is damage, and it uses all the stored bytes. A
read holds the stored bytes, the unpacked bytes and, for a filtered chunk, one more buffer of the
unpacked length: the reader's budget counts all three (`ChunkEntry::read_bytes`).

### Chunk 0: the reference list

Every container has chunk 0: its outgoing references, readable with no knowledge of the kind.
Each reference is 40 bytes; the element count is the number of references.

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 1 | kind: 1 = the bytes of the target are needed (clean-up keeps the target); 2 = provenance only |
| 1 | 7 | zero |
| 8 | 32 | the name of the target |

References are sorted by (kind, name) and unique.

### Packed items (pack files)

A container may carry small artifacts whole, each under its own name (plans/fv/platform.md §3.4
"Pack files"; `parallaxcraft_artifact::pack`): the batch tasks of C2 publish their item outputs in
their item manifest (pxc-q6v8), and the read tasks of C1 their thumbnails (pxc-nqob), one
publication for the batch. Each item is one chunk of codec 0
holding its bytes verbatim, at an id from `0x4000_0001` up; the index is chunk `0x4000_0000`, codec
0, of 72-byte entries in ascending name order:

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 32 | the item's name |
| 32 | 32 | the item's kind, zero-padded; all zero for a plain artifact |
| 64 | 4 | the chunk id of its bytes (u32) |
| 68 | 4 | zero |

An item's name and bytes do not depend on its pack, and a pack name or offset is never a computation
input. The reader checks the index (its structure, each chunk in the table at an item id and of
codec 0, no chunk shared), then the item against its own name; a container item's header kind must
be the indexed kind. The store checks every item before it publishes the pack, reads an item from its
range, and quarantines a damaged item as a location ([project format](project-format.md)). A packed
item with no file of its own needs its pack: the clean-up keeps the pack of a live item.

## Reader checks

A reader checks in this order, and uses no byte before its check:

1. The magic. Another magic is not a container of a version this build knows.
2. The chunk count, the table length, and the container length against the file length.
3. The name: header and table hash to the expected name. A mismatch is damage. This check comes
   before the version checks, so damage is never taken for an unknown version.
4. The container version, the codec of each chunk, and the schema version of the kind. A value
   this build does not know is **unsupported**, not damage.
5. The header length, the flags, the reserved bytes, the kind name.
6. Each entry: ascending unique ids, the aligned start, the range inside the file, equal lengths
   for codec 0. A whole read also checks that the padding is zero.
7. Each chunk, when it is read: its stored bytes against its length and hash, then its decoding
   (the decoder checks of [Chunk codecs](#chunk-codecs)). A chunk that does not decode is damage.

A valid size above the reader's memory budget is a resource error, not damage. For data that grows
with the photo set the schema has no limit of its own and the budget follows the machine's memory:
three quarters of it (`parallaxcraft_store::READ_BUDGET`). A ranged read checks
the header, the table, and each chunk that it reads; it never makes the whole artifact "checked".

## Integrity outcomes

| Outcome | When | What may follow |
| --- | --- | --- |
| Present and checked | A whole read passed every check | Use |
| Absent | The backend confirms that the name has no file | Repair |
| Not known | A read or access error, or a check that did not finish | Retry; never repair or quarantine |
| Damaged | A complete read that disagrees with the name | Quarantine of that location (host only) |
| Unsupported version | Step 4 above | A typed error; never quarantine, repair, or removal |

## Schemas

Each kind has a schema (`parallaxcraft_artifact::schema::Schema`): its kind name, its schema
version, its chunks with their limits (element count, bytes, fixed element size), the largest number
of references, and its record order. The record order never depends on hash-table iteration,
threads, or the order in which tasks end (D24): the same content always gives the same bytes and the
same name.

## Product header (kind `pxc.product.header`, schema version 1)

The product header holds the **canonical content** of a product only: payload hashes, input hashes,
the frame, the components and frames that the content defines (by content-local ids), the solution
status, usable content, item counts, and limits. It has no job id, attempt id, commit id, time, or
project revision, so the same content has the same name. The run identities and the map from local
to persistent ids are in the publication record of the project (`docs/project-format.md`).

| Chunk | Content |
| --- | --- |
| 0 | References: each payload (bytes needed), each input (provenance only) |
| 1 | The RFC 8785 canonical JSON of the content, one element |

The lists of the content are sorted and unique. A reader refuses content that is not in canonical
form. Fields:

| Field | Type |
| --- | --- |
| `product` | the product kind id (`stub.` kinds are the stubs of MVP-00) |
| `product_version` | u32 |
| `payloads`, `inputs` | lists of `{ role, hash }` |
| `frame` | `{ payload, local }` or null |
| `defines` | list of `{ entity: "component" | "frame", local }` |
| `solution_status` | `complete`, `partial`, `failed` |
| `usable` | map of name to decimal string |
| `items` | `{ planned, with_result, missing: { reason: count } }`, counts as decimal strings |
| `limits` | list of `{ code, detail }` |

## Dense cloud (product `dense_cloud`; MVP-C7 reads it, MVP-C6 writes it)

A `dense_cloud` product header names these payloads by role (`parallaxcraft_pointcloud::cloud`):

| Role | Payload |
| --- | --- |
| `points:000000`, `points:000001`, ... | Blocks of points (kind `pxc.cloud.block`), from 0 with no gap; the order of the roles is the order of the points |
| `support_histogram` | The support histogram, a plain artifact; absent when it is not known |

and `usable.points`, the number of points as a decimal string; the histogram total must equal it.

### Cloud block (kind `pxc.cloud.block`, schema version 2)

Columns by chunk, chunks 1 to 4 with the same element count, at most 1 048 576 points
(`pointcloud::block::MAX_POINTS`). The points are in the order that fusion gave them (D24). A
support count is the number of physical images that support the point, 1 to 255; 0 is invalid. A
query of the support counts reads chunk 4 only.

| Chunk | Content | Element |
| --- | --- | --- |
| 1 | Position in the internal frame of the component, less the block origin | 3 × f32, little endian (12 bytes) |
| 2 | Unit normal, octahedral code (as a depth map's normal) | 2 × i16, little endian (4 bytes) |
| 3 | Colour, sRGB | 3 × u8 (3 bytes) |
| 4 | Support count | u8 (1 byte) |
| 5 | Block origin: a whole number of steps at or below the block's points on each axis | 3 × f64, little endian (24 bytes), one element |

A position is a local coordinate (`plans/fv/platform.md` §3.10) on a step: a power of two, the
smallest of which the cloud's work volume is under 2²³ steps across (a block whose points span more
takes the finest step they fit). The origin is a whole number of steps and each offset a whole number
of steps below 2²⁴, exact in `f32`; a reader adds the origin back in `f64` and has the position
rounded to the step, the same in whichever block the point is. The error is at most half a step.

### Support histogram (plain artifact)

255 counts of 8 bytes, little endian (2040 bytes): the number of points with support count 1, then
2, up to 255. It is of the full-resolution cloud, before any threshold. Any other length is damage,
and the counts add up to the number of points of the cloud header.
