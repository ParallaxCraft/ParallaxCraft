<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/parallaxcraft-mark.svg">
    <source media="(prefers-color-scheme: light)" srcset="brand/parallaxcraft-mark-light-bg.svg">
    <img src="brand/parallaxcraft-mark-light-bg.svg" width="120" alt="ParallaxCraft">
  </picture>
</p>

# ParallaxCraft

ParallaxCraft is a photogrammetry program in Rust: from photos to camera poses, depth maps, a dense
cloud, a mesh, an orthomosaic and the usual exports, on the CPU and the GPU, on Linux, Windows and
macOS.

**Work in progress.** This repository holds snapshots of the code as it is developed; it is not a
release. Expect changes in every format and command, and no compatibility between snapshots.

## Install

Prebuilt, unsigned binaries of each version (`parallaxcraft` the desktop program,
`parallaxcraft-cli` the command line):

```sh
# macOS (Apple silicon) and Linux (x86_64), Homebrew
brew install parallaxcraft/tap/parallaxcraft

# Windows, Scoop
scoop bucket add parallaxcraft https://github.com/ParallaxCraft/scoop-bucket
scoop install parallaxcraft/parallaxcraft

# Nix (builds from source; Linux and macOS)
nix run github:ParallaxCraft/ParallaxCraft          # the desktop program
nix run github:ParallaxCraft/ParallaxCraft#cli -- --help
```

Or download an archive from the [releases](https://github.com/ParallaxCraft/ParallaxCraft/releases)
(`SHA256SUMS` lists their checksums). The binaries are not signed yet: macOS may ask you to allow
the program in System Settings, and Windows SmartScreen may warn before the first start.

## Build

```sh
cargo build --release -p parallaxcraft-cli   # the command-line program
cargo build --release -p parallaxcraft       # the desktop program
cargo test --workspace
```

## Snapshots

Each commit here is one snapshot of the development tree, named by its date and source commit.
Branch `dev` gets frequent snapshots; versions are tagged on `main`. Pull requests are welcome, but
they are applied to the development tree and come back in a later snapshot rather than being
merged here.

## Licence

MIT OR Apache-2.0 (`LICENSE-MIT`, `LICENSE-APACHE`); the photo fixtures and other assets are listed
with their licences in `ATTRIBUTION.md`.
