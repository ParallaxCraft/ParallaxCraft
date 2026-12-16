# ParallaxCraft

ParallaxCraft is a photogrammetry program in Rust: from photos to camera poses, depth maps, a dense
cloud, a mesh, an orthomosaic and the usual exports, on the CPU and the GPU, on Linux, Windows and
macOS.

**Work in progress.** This repository holds snapshots of the code as it is developed; it is not a
release. Expect changes in every format and command, and no compatibility between snapshots.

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
