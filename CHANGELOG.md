# Changelog

What changed for users, by version. The `nightly` development build always holds the latest
update; until 1.0 any version may change formats, settings and commands, and older projects may
not open (make a new one).

## v0.2.6

### Added

- **PNG and TIFF photos** beside JPEG: 8 and 16 bit, grey and RGB.
- **Colours on tie points**: in the 3D view, in the command line's views and in the COLMAP camera
  exports.
- **Orthomosaics of fisheye photos** are made; they were refused before.

### Better results

- **Alignment**: photos of an ordinary lens without lens data are no longer taken for fisheye
  photos; a camera that its own photo pairs contradict is no longer published; an object on a flat
  ground gets its start focal length more often; fisheye photos match closer to their edge.
- **Mesh**: fewer false closures, and large aerial blocks stay in one piece.
- **Orthomosaic**: the light of single photos is evened out before the blend, and oblique photos no
  longer shift the place of a detail.

### Faster and leaner

- Matching without a GPU takes about a quarter of the processor time.
- The orthomosaic's blend is about twice as fast, and a run leaves much less in the project folder.
- Projects with interrupted jobs open with far less memory.

### Fixed

By WillPastor: the section cut and display modes on Windows 10's software renderer, text files saved
by Windows PowerShell 5.1, view coordinates that start with a minus sign, exported glTF surfaces that
looked like metal, and NaN or infinite numbers in the COLMAP export check.

## v0.1.2

The first version with release binaries (Linux x86_64, Windows x86_64, macOS on Apple silicon) and
package-manager installs: Homebrew, Scoop and a Nix flake.

### Added

- **Orthomosaic, full method**: per-photo windows, seams chosen by a score of each photo's
  resolution and sharpness, a multi-band blend, and blending across the edges of a
  photo's frame. New settings: colour enhancement (levels, contrast, brightness, lifted shadows,
  saturation), the blend, the view and the projection, and an optional ghosting filter that keeps
  moving objects out of the seams and the blend (off by default).
- **Mesh**: a height-field surface type for vertical aerial blocks, a choice of cell rule and cell
  size, a detail tolerance that sets the face count, and surfaces at cells that only free-space
  evidence closes.
- **Alignment**: the affected pairs are verified again after the calibration changes; partitioned
  alignment of large sets with a final global adjustment.
- **Several GPUs in one run**: `--gpu` takes a list of devices (one slot each), and the CPU works
  beside the busy GPUs (`PARALLAXCRAFT_CPU_IN_GPU_STEPS`).
- **Time estimates**: `estimate` and the time left during a run come from one model of the
  machine, and hold on larger sets and other GPUs.

### Faster and leaner

- Matching: features decoded at the detection size, fewer verification refits, a faster guided
  search; the photo cache no longer slows the feature step.
- Mesh and decimation: vertex colours sampled on the GPU, the surface solved in parts with a
  smaller memory peak, faster JPEG decoding for colour.
- Dense cloud: fusion starts before the last depth filtering ends; on machines with little memory
  the work is prepared in parts with far fewer reads.
- Orthomosaic: each photo is decoded once per part instead of many times, and the surface is
  loaded far fewer times.
- Runs on 16 GB machines finish without pausing; the program returns freed memory sooner.

### Fixed

- The desktop program no longer panics when a project lists one product twice.
- The orthomosaic of small sets is no longer stitched misaligned, and its automatic pixel size is
  closer to the photos' ground resolution.
- The test suite builds and passes on Windows.
