<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/parallaxcraft-mark.svg">
    <source media="(prefers-color-scheme: light)" srcset="brand/parallaxcraft-mark-light-bg.svg">
    <img src="brand/parallaxcraft-mark-light-bg.svg" width="120" alt="ParallaxCraft">
  </picture>
</p>

# ParallaxCraft

ParallaxCraft turns overlapping photos into measured 3D: camera positions and lens calibration,
depth maps, a dense point cloud, a textured-by-vertex mesh and a plan-view orthomosaic, with exports
to the usual formats. It is written in Rust, runs the heavy steps on the GPU (and on the CPU when
there is none) and runs the same way on Linux, Windows and macOS, from a desktop program, a
command line or a pipeline file.

> **Work in progress.** This repository is updated once a day from a project in active development.
> Every format, setting and command may change between updates, and nothing is compatible before 1.0.
> Results are already real; speed and the user interface are moving fast.

## What it does

| Step | What you get |
|---|---|
| Photos | Folders of JPEG photos; images grouped into sensors from their metadata; blurred images can be excluded by sharpness |
| Matching | Features per photo, all pairs matched and verified, tie points |
| Alignment | Camera poses and one calibration per sensor (focal length, principal point, radial and tangential distortion), in one or several components |
| Depth maps | One depth map per oriented photo at a chosen size (full to 1/16), filtered |
| Dense cloud | Fused points with colour, normal and confidence; a confidence threshold to keep the strong ones |
| Mesh | A surface with vertex colours from the depth maps, and a decimated copy at a face budget |
| Orthomosaic | A plan-view mosaic coloured from the photos, with a fill mask for small gaps |
| Exports | Points as PLY or text; cameras as JSON and a COLMAP model (text or binary), or undistorted images; the mesh as PLY, OBJ, glTF or GLB; the orthomosaic as PNG, JPEG or TIFF (with world files) |

Everything is a step of a job: steps run in parallel where they can, keep their results in the
project, and run again only when their inputs change. `parallaxcraft-cli estimate` tells you the
time, memory and disk space of a run before it starts.

**Platforms and GPUs.** Linux (x86_64), Windows (x86_64) and macOS (Apple silicon). The GPU work
goes through wgpu: Vulkan, DirectX 12 or Metal; `--gpu off` runs everything on the CPU, and several
GPUs can share one run. `parallaxcraft-cli doctor` checks a machine.

## Install

**Development build** (untested, rebuilt on every update): the
[`nightly` pre-release](https://github.com/ParallaxCraft/ParallaxCraft/releases/tag/nightly).

**Versions** (tested on all three systems): the [releases](https://github.com/ParallaxCraft/ParallaxCraft/releases)
tagged `vX.Y.Z`, or a package manager:

```sh
# macOS (Apple silicon) and Linux (x86_64): Homebrew
brew install parallaxcraft/tap/parallaxcraft

# Windows: Scoop
scoop bucket add parallaxcraft https://github.com/ParallaxCraft/scoop-bucket
scoop install parallaxcraft/parallaxcraft

# Nix (builds from source; Linux and macOS)
nix run github:ParallaxCraft/ParallaxCraft             # the desktop program
nix run github:ParallaxCraft/ParallaxCraft#cli -- --help
```

Each release lists its archives in `SHA256SUMS`. The binaries are **not signed** yet: macOS may ask
you to allow the program in System Settings, and Windows SmartScreen may warn before the first start.
`parallaxcraft` is the desktop program, `parallaxcraft-cli` the command line.

## Quick start

Run the whole chain on the 28 phone photos in this repository, from a clone:

```sh
mkdir run
cp examples/stub-run.toml run/
cp -r fixtures/phone-28/photos run/photos
parallaxcraft-cli estimate run/stub-run.toml       # what the run will take, changes nothing
parallaxcraft-cli pipeline run run/stub-run.toml
```

The project is `run/stub-run.pxc`; the exports (points, cameras, mesh, orthomosaic) are in
`run/exports/`. Open the project in the desktop program to look at it. `examples/stub-run.toml`
explains every step and setting in its comments; `parallaxcraft-cli commands` lists all commands and
step kinds.

## Build

You need the Rust toolchain named in `rust-toolchain.toml` (rustup installs it by itself).

```sh
cargo build --release -p parallaxcraft-cli   # the command line
cargo build --release -p parallaxcraft       # the desktop program
cargo test --workspace
```

On Linux the desktop program needs the development files of xkbcommon, Wayland and udev
(`libxkbcommon-dev libwayland-dev libudev-dev` on Debian and Ubuntu).

## How this repository is updated

This repository is updated one way from the development tree, once a day: each update is one
commit that lists what changed since the one before. Versions (`vX.Y.Z`) are tagged when the tests
pass on Linux, Windows and macOS. Issues are welcome; pull requests are applied in the development
tree and come back in a later update: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

The code is dual-licensed under MIT OR Apache-2.0, at your choice (`LICENSE-MIT`, `LICENSE-APACHE`).
The photo fixtures are CC-BY-4.0; every asset is listed with its origin and licence in
`ATTRIBUTION.md`.
