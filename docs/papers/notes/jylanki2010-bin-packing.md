# Jylänki, A thousand ways to pack the bin: a practical approach to two-dimensional rectangle bin packing (2010)

- **DOI:** none · **Link:** https://github.com/juj/RectangleBinPack · **Open copy:** https://raw.githubusercontent.com/juj/RectangleBinPack/master/RectangleBinPack.pdf
- **Areas:** texture · **Used by:** `plans/fv/dense.md` §5.13 (atlas packing) · **Reference facts:** DP-077 (the reference app's atlas, not this method)
- **Reference code:** Public domain (author's RectangleBinPack repository, per its description)

## What it does

A survey, with tests, of heuristics for packing axis-aligned rectangles into one or more fixed-size bins, as used for texture atlases. It compares the main families and says which is best for which input.

## Method

The families, each with several choice rules:

1. Shelf: fill horizontal rows; simple, fast, wastes space.
2. Guillotine: keep free rectangles produced by axis-aligned cuts through a placed rectangle; choose the free rectangle and the split by a rule.
3. MaxRects: keep the list of all maximal free rectangles; after each placement cut every overlapped free rectangle into up to four, and drop any contained in another. Placement rules: best short side fit, best long side fit, best area fit, bottom-left, contact point (maximise the perimeter touching placed rectangles or the bin edge).
4. Skyline: keep only the upper contour of the packing; cheaper than MaxRects, a little worse.

For offline packing the paper recommends sorting the rectangles (by area or by a side, descending) and trying several rules, keeping the best result. Packing is NP-hard; these are heuristics.

## What we take

The plan packs charts into pages of a set size with a gap between charts; it names this paper as the source for the packing step, with MaxRects with sorting as the natural choice. The reference app uses xatlas for its atlas (DP-077), a different method. The plan fixes the rules around the packer: charts are never scaled to fit, a chart that fits no page is split, and when one triangle with its padding does not fit, the page size is refused.

## Pitfalls

Charts are not rectangles; pack their bounding boxes (or oriented boxes) and accept the waste, or pack by the chart's own shape with a bitmap test. The results depend on input order, so fix the sort and the tie rules for repeatability.

## Unchecked

The paper is an unpublished survey with no DOI; the title is as the author's repository gives it and the repository link is the best identity. Year 2010 comes from the plan, not checked on the PDF.
