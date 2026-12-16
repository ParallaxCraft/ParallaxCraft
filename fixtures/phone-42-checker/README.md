# phone-42-checker: a real handheld photo set with a checkerboard

A second real photo set, for tests and checks that phone-28 doesn't cover.

## Scene

A desk globe on a stand stands on a tiled floor. Next to it is a printed black-and-white checkerboard on a wooden board, a loose flat stone tile, and a USB cable. The camera circles the objects.

The checkerboard has known, regular geometry and a lot of texture. The globe is a smooth curved surface, and the floor tiles repeat.

## photos/

- **Files:** 42 JPEGs, `IMG_5377.jpeg` to `IMG_5419.jpeg`. There is no `IMG_5406`.
- **Size:** 5712 × 4284 pixels (24 MP) as stored. The EXIF orientation is 6 (turn 90° clockwise to display), as on phone-28; the pipeline and the truth files work in the stored grid.
- **Camera:** iPhone 16, back camera at 5.96 mm, f/1.6.
- **When:** taken handheld on 2026-12-07, 20:22 to 20:32 UTC.
- **GPS:** none in the EXIF.

Use the photos read-only. When a container uses the folder, mount it with `:ro`.

There is no reference run yet.

## The board

A plain OpenCV chessboard (no ArUco codes): **9 × 6 inner corners, 25.0 mm squares** in both
directions (10 × 7 squares), printed at 100 % (no fit-to-page) and glued to a wooden board, so it
is flat. It is the owner's board from an earlier stereo project, its squares caliper-checked on
2026-11-18. The globe's size was measured with a tape (below).

## truth/

Board corners measured in the photos, and an independent lens calibration from them (bead
pxc-5vuf). They were made outside the repository with OpenCV 5.1.0 (Apache-2.0, Python
`opencv-python-headless`); the script is not committed.

- **`corners.json`:** the 54 inner corners of every photo where the whole board is found (18 of
  42), in the stored pixel grid with the centre of the first pixel at (0, 0)
  (`docs/conventions.md`). Method: `findChessboardCornersSB` with `CALIB_CB_EXHAUSTIVE |
  CALIB_CB_ACCURACY` on the image at 1/4 (`INTER_AREA`, Exif orientation ignored), the corners
  scaled back by `(x + 0.5) · 4 − 0.5`, then `cornerSubPix` on the full image (half window 0.3 of
  the smallest corner spacing, 100 iterations, eps 1e-3). The order is the same physical corner
  in every photo: row-major, 9 per row, corner `(i, j)` at `(25 i, 25 j)` mm on the board, the
  order turned so the board is seen from its printed side and so the square between corners 0, 1,
  9 and 10 is black. Photos without the whole board are listed with `"found": false`.
- **`opencv-calibration.json`:** `calibrateCameraExtended` on those corners: one focal length
  (`CALIB_FIX_ASPECT_RATIO`, start 4800 px at the image centre), `k1 k2 p1 p2 k3`, RMS 0.93 px
  over 18 views, with the standard deviation of each term. OpenCV's terms: `cx`, `cy` are pixel
  positions, and its `p1`, `p2` are our `p2`, `p1` (`docs/conventions.md`). The board fills a
  small part of most photos, so the distortion past the board's image region is an
  extrapolation: compare it inside that region.

- **`sizes.json`:** sizes measured on the objects (more may follow). The globe: circumference
  950 mm with a tape around its widest part (2026-12-08, ±5 mm), run beside the raised equator
  ring, so radius 151.2 mm. Slack or a tilted tape reads long far more easily than short, so a
  fitted radius counts as right from 149.6 to 151.5 mm. The ring is left out of the judged fit.

The checks that read them are in `crates/eval/src/board.rs`.

Every committed file is listed with its SHA-256 in [`files.sha256`](files.sha256). The photos are stored in Git LFS, under the `fixtures/**/*.jpeg` rule in `.gitattributes`.
