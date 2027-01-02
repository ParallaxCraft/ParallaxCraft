# Weiss, Deriving intrinsic images from image sequences (ICCV 2001)

- **DOI:** 10.1109/ICCV.2001.937606 · **Link:** https://doi.org/10.1109/ICCV.2001.937606 · **Open copy:** none recorded
- **Areas:** ortho, texture · **Used by:** `plans/fv/dense.md` §5.14a "The light of the photos"; bead pxc-za3l8 · **Reference facts:** none
- **Reference code:** none known

## What it does

Splits a sequence of images of one still scene under moving light into one image of the surface's own colour and one image of the light per frame. Taking the median of the frames at each pixel keeps the shadows that lie there most of the time. The paper takes the median of the *derivatives* instead: a shadow's edge lies at one pixel in few frames, so the median derivative there is that of the surface.

## Method

1. Take the logs of the frames: the surface times the light becomes a sum.
2. Filter each frame with a few derivative filters (the horizontal and the vertical difference are enough).
3. At each pixel take the median over the frames of each filter's output. With light whose derivatives are sparse (Laplacian), this is the most likely derivative of the surface.
4. Find the image whose derivatives are the medians in the least-squares sense (a Poisson-type linear system); its mean is free.
5. The light of a frame is the frame less that image.

This is the method as it is generally described; no open copy was read and the DOI was not checked at the publisher for this note.

## What we take

The light that each photo is taken to before the orthomosaic's blend (`parallaxcraft_raster::light`). What differs:

- **Nodes, not pixels.** The photos are compared on patches of 32 × 32 output pixels every 64, so a registration error of a few pixels, which would spoil a pixel's derivative, does not matter, and only the slow light is changed, never the detail.
- **Photos come and go.** The sequence is a fixed camera; our photos each see a part of the ground. The difference between two nodes is the median over the photos that see both, so a photo that enters or leaves the set gives no step.
- **An anchor.** The free mean would be a free drift over a large raster. The field is held weakly to the median light of each node.
- **Three channels.** A lamp's shadow is lit by other light, so each channel has its own field.

## Pitfalls

- A shadow that lies at the same place in most photos (the lamp fixed to the ground, the sun during a short flight) has its edge in the median too: it stays, as it should in an orthomosaic.
- Saturated pixels have no light to compare; a patch that is mostly saturated measures too dark.
