# Attribution

The origin and the licence of every asset and fixture of this repository (Craft rule, `craft.md`
§3 "Clean room"). Each tracked file under `fixtures/`, `brand/`, `assets/`, `examples/` and
`tests/fixtures/`, and each media file anywhere (image, font, point cloud), has its row here, in
the same change that adds the file. `cargo xtask assets` checks this. The first cell of a row is
the path in backticks: a file, or a folder that ends with `/` and covers everything below it.

Own work is under MIT OR Apache-2.0, as the code is (`LICENSE-MIT`, `LICENSE-APACHE`).

## Fixtures

| Path | Origin | Licence |
| --- | --- | --- |
| `fixtures/synthetic-ring24/` | Rendered by `tools/render_scene.py` of the reference repository of commercial photogrammetry software (`../parallaxcraftrev`, D10), frozen at its commit `2c360ac`; script, versions and parameters are in `generator.txt`; hashes in `SHA256SUMS`. Own synthetic images, no third-party content. | MIT OR Apache-2.0 (own work) |
| `fixtures/synthetic-aerial/` | Rendered by `examples/make_scene.py aerial` of the same repository and commit (`generator.txt`, `SHA256SUMS`). Own synthetic images and tables. | MIT OR Apache-2.0 (own work) |
| `fixtures/synthetic-object/` | Rendered by `examples/make_scene.py object` of the same repository and commit (`generator.txt`, `SHA256SUMS`). Own synthetic images, masks and tables. | MIT OR Apache-2.0 (own work) |
| `fixtures/synthetic-reference/` | Rendered by `examples/make_scene.py reference` of the same repository and commit (`generator.txt`, `SHA256SUMS`). Own synthetic images; the files `photos/.hidden/skip_me.jpg`, `photos/nadir/._N_0001.jpg` and `photos/nadir/thumbs.db` are made on purpose, to test that ingest skips junk. | MIT OR Apache-2.0 (own work) |
| `fixtures/phone-28/photos/` | 28 photographs of the project operator: iPhone 16, handheld, taken on 2026-12-05 (`fixtures/phone-28/README.md`). The photos belong to the owner. | CC-BY-4.0 (owner decision 2026-12-07, D29; reference text <https://creativecommons.org/licenses/by/4.0/legalcode>) |
| `fixtures/phone-28/README.md` | Own text. | MIT OR Apache-2.0 (own work) |
| `fixtures/phone-28/files.sha256` | Hashes of the committed files of `phone-28`, made by us. | MIT OR Apache-2.0 (own work) |
| `fixtures/phone-42-checker/photos/` | 42 photographs of the project operator: iPhone 16, handheld, taken on 2026-12-07 (`fixtures/phone-42-checker/README.md`). The photos belong to the owner. | CC-BY-4.0 (owner decision 2026-12-16, as phone-28 in D29; reference text <https://creativecommons.org/licenses/by/4.0/legalcode>) |
| `fixtures/phone-42-checker/README.md` | Own text. | MIT OR Apache-2.0 (own work) |
| `fixtures/phone-42-checker/truth/` | Board corners and a lens calibration measured in the photos with OpenCV 5.1.0 (Apache-2.0) by us (bead pxc-5vuf; method in `fixtures/phone-42-checker/README.md`). | MIT OR Apache-2.0 (own work) |
| `fixtures/phone-42-checker/files.sha256` | Hashes of the committed files of `phone-42-checker`, made by us. | MIT OR Apache-2.0 (own work) |
| `fixtures/reference-settings/` | The step settings of each test set's reference run, as our step parameters, written by us from the run logs (bead pxc-kq0w). Own text. | MIT OR Apache-2.0 (own work) |

## Public test sets (not committed)

Fetched by `python3 xtask/datasets.py fetch <name>` into a folder outside the repository; only
their manifests and checksum lists (`tests/fixtures/`) are committed. Licences checked at the
source on 2026-12-07.

| Set | Origin | Licence |
| --- | --- | --- |
| `blendedmvs-dev`, `blendedmvs-eval` | BlendedMVS (Yao, Luo, Li, Zhang, Ren, Zhou, Fang and Quan, CVPR 2020), release `v1.0.0` of <https://github.com/YoYo000/BlendedMVS>, scenes `58c4bb4f4a69c55606122be4` and `58cf4771d0f5fb221defe6da`. Licence stated in the project's README. | CC-BY-4.0 (<https://creativecommons.org/licenses/by/4.0/legalcode>); this row is the attribution |
| `subsurfacegeorobo-20m` | Li, Benndorf, Köhler and Loskot (2025), SubSurfaceGeoRobo, PANGAEA, <https://doi.org/10.1594/PANGAEA.975532>. Licence stated in the PANGAEA record. | CC-BY-4.0; this row is the attribution |

## Brand and examples

| Path | Origin | Licence |
| --- | --- | --- |
| `brand/parallaxcraft-mark.svg` | The ParallaxCraft mark, drawn for this project; no third-party artwork. | MIT OR Apache-2.0 (own work) |
| `brand/parallaxcraft-mark-light-bg.svg` | The same mark for light backgrounds. | MIT OR Apache-2.0 (own work) |
| `examples/stub-run.toml` | Own pipeline file. | MIT OR Apache-2.0 (own work) |
| `tests/fixtures/` | Own fixture manifests, read by `parallaxcraft-eval`, and the checksum lists of the public sets (hashes made by us). | MIT OR Apache-2.0 (own work) |
| `brand/parallaxcraft-mark-256.png` | The mark `brand/parallaxcraft-mark.svg` rasterized at 256 px with resvg (`resvg -w 256 -h 256`), for the window icon and the web favicon fallback. | MIT OR Apache-2.0 (own work) |
| `brand/icons/` | The ParallaxCraft icon set (`brand/icons/README.md`): the drawings of `svg/`, drawn for this project, no third-party artwork; `sheet.png`, the drawings rasterized at 16, 20 and 24 px by `sheet.py` with resvg 0.48.1. | MIT OR Apache-2.0 (own work) |

## Third-party dependencies under MPL-2.0

Used unmodified (`deny.toml`). A package that ships one says where its source is and keeps its
licence and notice files.

| Crate | Source | Licence |
| --- | --- | --- |
| `option-ext` 0.2.0 (through `craft-settings`, `dirs`) | <https://github.com/soc/option-ext>, also on crates.io | MPL-2.0 (`LICENSE.txt` in the crate) |

## Training data of the pair-selection codebook

The VLAD codebook of pair selection by similarity (`plans/fv/sparse.md` §5.3) is trained by a
committed script on images under an allowlisted licence; the images themselves are not committed.
`crates/match/codebook/training-images.tsv` lists each one with its source, a check value and its
size. Chosen in pxc-adu; the script, its seed and the codebook (pxc-1dj) are in the rows below. Not used for training: `fixtures/phone-28/` (`used_for_tuning =
false`: it is the test set of C2 and C3) and the synthetic fixtures (test fixtures with procedural
textures).

| Path | Origin | Licence |
| --- | --- | --- |
| `crates/match/codebook/training-images.tsv` | Own list of the training images and the rule that chose them (in its header). | MIT OR Apache-2.0 (own work) |
| `crates/match/codebook/fetch.py` | Own script: fetches each listed image and checks it against its row. | MIT OR Apache-2.0 (own work) |
| `crates/match/codebook/vlad-k64.bin` | The codebook: 64 centres of 128 components in 1/256 units, trained by `crates/match/examples/train_codebook.rs` (k-means with k-means++ seeds, seed 20261207) on the C2 features of the 502 listed images (480,751 descriptors, at most 1,000 per image); BLAKE3 `14ed4a97b479f1d465c244daeacd08e779f58eb30adbe9a8bc533b60314a09e6`, the same on a second run. A model derived from the images below; no image or part of one is in it. | MIT OR Apache-2.0 (own work, trained on the CC-BY-4.0 and CC0-1.0 images below, credited in their rows) |
| BlendedMVS (452 images, not committed) | BlendedMVS, Yao, Luo, Li, Zhang, Ren, Zhou, Fang and Quan, "BlendedMVS: A Large-scale Dataset for Generalized Multi-view Stereo Networks", CVPR 2020; release `v1.0.0` of <https://github.com/YoYo000/BlendedMVS>, 4 blended images of each of its 113 scenes. Licence checked on 2026-12-07 in the project's README ("BlendedMVS and BlendedMVG are licensed under a Creative Commons Attribution 4.0 International License"). | CC-BY-4.0 (<https://creativecommons.org/licenses/by/4.0/legalcode>); this row is the attribution |
| OpenDroneMap aerial sets (50 images, not committed) | `odm_data_aukerman`, `odm_data_bellus`, `odm_data_lewis`, `odm_data_seneca` and `odm_data_zoo` of <https://github.com/OpenDroneMap>, 10 images each, at the commits named in the list. Licence checked on 2026-12-07 (GitHub licence of each repository: CC0-1.0; `plans/fv/evaluation.md` tier A). | CC0-1.0 |
