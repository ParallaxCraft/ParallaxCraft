# Native storage check on Windows and macOS

The store and the project use a native form of each file operation on each system
(`docs/project-format.md`, "Native operations"). The landing gate tests only the Linux forms.
This runbook runs the same cases on a Windows (NTFS) machine and a macOS (APFS) machine. It also
checks that a project made on one system opens on the other. One command does the whole run and
writes one log to send back. FreeBSD comes after the MVP (owner, 2026-12-07); the same steps work
there.

About 20 minutes per machine, most of it the first build.

## 1. Once per machine

**macOS**

```sh
xcode-select --install                 # the C toolchain and git (skip if already there)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
. "$HOME/.cargo/env"
```

**Windows** (PowerShell)

```powershell
winget install --id Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
winget install --id Rustlang.Rustup
winget install --id Git.Git
# open a new PowerShell so that cargo and git are on the PATH
```

Rust 1.95 or later (`rustc -V`; `rustup update` if older). `tar` is part of Windows 10 and later
and of macOS. Work in a folder on the system's own disk: `C:\` on Windows, your home folder on
macOS. A network drive, a cloud-synced folder (OneDrive, iCloud) or an external FAT or exFAT disk
is not a local file system, and the project refuses to write there by design.

## 2. Get the code

```sh
git clone git@github.com:arosl/parallaxcraft.git
cd parallaxcraft
```

The build fetches `craft-libs`, `egui` and `winit` from `github.com/storytold` over HTTPS, so the
machine needs read access to them. If you already have a clone, `git pull` on `main`.

## 3. Run

On the **first** machine:

```sh
cargo xtask native-check
```

The command prints each step and ends with one line: `native-check PASS: ...` or
`native-check FAIL: ...: <steps>`. It writes to `target/native-check/` (in Windows paths,
`target\native-check\`):

- `native-check-<os>-<arch>.log`: the whole run;
- `made-on-<os>.tar`: a small project made on this machine (about 16 MB).

Copy `made-on-<os>.tar` to the **second** machine, for example into the clone's folder, and run
there:

```sh
cargo xtask native-check --open made-on-macos.tar      # on Windows, the tar from the Mac
```

Then copy the second machine's `made-on-windows.tar` back to the first machine and run once more
with `--open`, so that each system opens the other's project. Copy the `.tar` file as it is:
`tar` keeps the empty folders of a project, and a zip made by Explorer or Finder may not.
To check a project made on Linux too, make one on a Linux machine with the same command and
`--open` its tar.

## 4. Send back

Send the logs, one from each run (`native-check-windows-x86_64.log`,
`native-check-macos-aarch64.log`, and so on), as attachments or as a comment on the question bead
that asked for this run. Nothing else is needed: each log holds the system, the Rust version, the
commit, the file system and all test output.

## What it runs

| Step | What it checks |
| --- | --- |
| system | OS, architecture, `rustc -vV`, the commit, `git status`, the file system of the temp folder (where the tests make their folders) and of `target/native-check` |
| `store-tests` | `cargo test --locked -p craft-atomic-publish -p parallaxcraft-store -p parallaxcraft-project`: publication with no replacement of a file and a folder, the lock across paths and processes, the reserve as allocated storage, the store and creation crash points, the source reader's special-file case |
| `runner-test` | `cargo test --locked -p parallaxcraft-cli --test it worker_stop_at_each_crash_point_is_safe_runner -- --exact`: real runner processes stopped at each crash point; the job still ends `ok` |
| `exchange-make` | `parallaxcraft-cli project create`, a saved threshold (a write), `project open`, then `tar` of the project folder |
| `exchange-open-<n>` | for each `--open`: unpack, `project open` read-only, a saved threshold (a writer start on a project made elsewhere takes the next epoch), `project open` again: the epoch count rose by one |

Every step runs, also after a failure, so one log shows everything. The command needs no
administrator rights.

When the logs show a pass on a system, its file system goes into `docs/project-format.md`,
"Native operations", "Tested".
