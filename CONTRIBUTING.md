# Contributing

Thank you for looking at ParallaxCraft.

## How this repository works

This repository is a **one-way mirror**: it receives snapshots of the development tree, each one a
single commit on `dev` and `main`. Nothing is merged here directly.

- **Issues are welcome**: bugs, results that look wrong, missing formats, platforms or GPUs that do
  not work. Please use the issue templates; for a bug, the output of `parallaxcraft-cli doctor`
  saves a round trip.
- **Pull requests** are read, and a change we take is applied to the development tree and comes back
  in a later snapshot (with credit in the changelog). The pull request is then closed, not merged.
  For anything larger than a small fix, open an issue first: the code moves fast between snapshots.
- By contributing you agree that your contribution is licensed under MIT OR Apache-2.0, like the
  rest of the code.

## Running the tests

You need the toolchain named in `rust-toolchain.toml`; rustup installs it by itself.

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
```

The regular tests are small and fast, on tiny synthetic scenes. The long runs on real photos
(`fixtures/phone-28` end to end, accuracy suites, GPU kernels on a real device) are `#[ignore]`d;
run one by name with `cargo test -p <crate> <name> -- --ignored`. On Linux the tests that render
need a Vulkan driver (`mesa-vulkan-drivers` gives a software one).

New tests should guard something that can really break: a documented contract, an invariant of a
method, a bug that happened, or an accuracy target.
