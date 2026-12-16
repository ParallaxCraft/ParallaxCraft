# Zuiderveld, Contrast limited adaptive histogram equalization (Graphics Gems IV, 1994)

- **DOI:** 10.1016/B978-0-12-336156-1.50061-6 · **Link:** https://doi.org/10.1016/B978-0-12-336156-1.50061-6 · **Open copy:** none known
- **Areas:** sparse (front end) · **Used by:** `plans/fv/sparse.md` §5.1 (local contrast option for dark scenes) · **Reference facts:** none
- **Reference code:** C code in the book; its licence is unclear: **Paper only**.

## What it does

Equalises contrast locally: the image is cut into tiles, each tile gets its own histogram-equalising map, but the histogram is clipped first so noise in flat tiles is not amplified; maps of neighbouring tiles are blended by bilinear interpolation to hide tile borders.

## Method

1. Split the image into a grid of tiles (typically 8 × 8).
2. Histogram per tile; clip each bin at a limit (a multiple of the mean bin count) and share the clipped excess equally over all bins (repeat if needed).
3. The cumulative histogram gives the mapping of the tile.
4. A pixel's output is the bilinear blend of the mappings of the four nearest tile centres (edge tiles use fewer).

## What we take

The optional local contrast step before feature detection on dark scenes (plan §5.1). Parameters (tile grid, clip limit) are versioned inputs.
