# Paper library

This folder has one note per paper that ParallaxCraft cites or watches. Each note gives the
paper's identity and links, where the plan uses it, and the method as we take it from the paper,
written in our own words. The citation list stays `../../plans/sources.md`, and the subplans cite from
that list; these notes add the detail an implementer needs.

The papers themselves are **not** in the repository. `cargo xtask papers` downloads the
open-access copies into `pdf/` in this folder. That folder is gitignored and is for local
reading only.

| File | What it is |
| --- | --- |
| `papers.json` | The manifest: one entry per paper (fields below). `cargo xtask papers` reads it. |
| `notes/<id>.md` | One note per paper. |
| `newer.md` | Watch list of newer work (2018 and later) that the plan does not use yet. Something from it moves into the plan only by a decision. |

## Commands

```sh
cargo xtask papers            # download every open-access PDF not yet in pdf/
cargo xtask papers --check    # check the manifest and the notes; no network
cargo xtask papers --only fischler1981-ransac   # one paper
```

The download uses `curl`. A file is kept only if it starts with `%PDF`; anything else (a login
page, a paywall) is dropped and reported. Papers with no open copy are listed with their DOI to
get by hand. Put such a copy in `pdf/<id>.pdf` yourself.

## Copyright rules for the notes

The notes are public, so they hold only what may be taken from a paper without its permission:

- **Ideas, methods, algorithms, equations and parameter values.** These are facts and methods,
  not expression. Restate equations in our notation (the plan's symbols where it has them).
- **Our own words.** No sentences copied from the paper. A short quote (one sentence at most)
  only where the exact wording matters, in quotation marks, with its section.
- **No figures, tables or pseudocode copied from the paper.** Steps are written fresh as a
  numbered list, in the order an implementer needs them.
- **The abstract is not copied.** The summary is ours.
- **Licence of reference code.** If the authors' code has a copyleft or unclear licence, the
  note says "Paper only" (as `../../plans/sources.md` does), and nobody reads that code (D7, craft.md).

## Manifest fields (`papers.json`)

```json
{
  "id": "fischler1981-ransac",
  "cite": "Fischler, Bolles. \"Random sample consensus.\" Communications of the ACM 1981.",
  "year": 1981,
  "doi": "10.1145/358669.358692",
  "url": "https://doi.org/10.1145/358669.358692",
  "pdf": "https://... or null",
  "areas": ["sparse"],
  "list": "sources",
  "paper_only": false,
  "verified": true
}
```

- `id`: first author's surname in lower case, ASCII only, then the year, then one to three words
  of topic joined by `-`. It is the note's file name and the PDF's name.
- `doi`: the DOI if the paper has one, else `null`. `url`: the publisher's or the venue's page.
- `pdf`: a link to an open-access copy that the authors or the publisher made available (arXiv,
  the CVF open-access site, the author's page, the publisher's open access). `null` if there is
  none. Never a shadow library.
- `areas`: any of `sparse`, `dense`, `mesh`, `texture`, `ortho`, `georef`, `formats`, `jobs`,
  `eval`, `cluster`, `general`.
- `list`: `sources` for a paper of `../../plans/sources.md`, `newer` for one of `newer.md`.
- `verified`: `true` when the DOI and the links were checked against the publisher or the venue
  page; `false` if something could not be checked (the note then says what).

## Note template (`notes/<id>.md`)

```markdown
# <Authors>, <Title> (<Venue> <Year>)

- **DOI:** <doi or none> · **Link:** <url> · **Open copy:** <pdf url or none>
- **Areas:** <areas> · **Used by:** <plan sections, e.g. `plans/fv/sparse.md` §5.3> ·
  **Reference facts:** <fact ids, e.g. SB-101, or none>
- **Reference code:** <licence and link, or "none known">; <"Paper only" if so>

## What it does

Two to five sentences, in our words: the problem, the idea, why it works.

## Method

The algorithm as an implementer needs it: inputs, outputs, numbered steps, the key equations in
our notation, parameter values and their defaults, and complexity.

## What we take

What ParallaxCraft uses from it and where; what we change and why. Note where the reference app's
observed behaviour (a reference fact) follows or departs from the paper.

## Pitfalls

Degenerate cases, numerical issues, errata, and known follow-up papers that fix something.
```

A paper that the plan only mentions in passing may have a short note: the header block and
"What it does". Every paper that an MVP package implements gets the full note.
