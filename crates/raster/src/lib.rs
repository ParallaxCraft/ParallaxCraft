#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! The plan-view orthomosaic (plans/fv/dense.md §5.14a; MVP-C10, its "MVP method"): a raster of
//! the scene seen from above, along the up axis of the model frame, on the bound surface,
//! coloured from the photos, with no georeference. FV-01 deepens the method behind the same
//! interface (the pyramid blend, the score trial); M10 georeferences it.
//!
//! Layer 2: no file or network access, no clock, no random numbers. The stage adapter of
//! `parallaxcraft-pipeline` (`stages::c10_orthomosaic`) reads the inputs and stores the
//! outputs. The method is our own (D7, D10): the plan describes it, and the numbers marked
//! "Proposal" there are constants here. A change of a constant or a rule raises
//! [`KERNEL_VERSION`] (plans/plan.md §4.3 "Cache key").
//!
//! # The plan frame and the grid ([`grid`])
//!
//! The plan frame is the whole model frame: `X_model = Qᵀ X_internal`, with the origin of the
//! internal frame (plans/fv/sparse.md §5.5). Plan coordinates are the model x and y; the view is
//! along −z of the model frame (looking down its up axis), never along an axis of the work
//! volume or of the internal frame. [`grid::PlanFrame`] holds `Q`.
//!
//! The extent is the box of the surface in plan, clipped to the box of the work volume in plan,
//! and to the region of the step when it gives one (a rectangle of the plan, [`grid::PlanRect`]).
//! The lattice origin is at zero of the plan axes; the box is rounded outwards to it, so no part
//! of the surface is cut off and a non-empty box has at least one pixel. Columns run along +x,
//! rows along −y. The stored corner is the outer (upper-left) corner of the first pixel; the
//! centre of pixel (i, j) is that corner plus (i + 0.5) column steps and (j + 0.5) row steps
//! (photo pixel centres are whole numbers, plans/plan.md §3.8; this is the raster's own rule).
//! [`grid::Grid`] gives the corner and the steps in the model frame and in the internal frame.
//!
//! # The automatic pixel size ([`pixel_size`])
//!
//! Fixed sample places, independent of any raster: the centres of a lattice of
//! [`PIXEL_SIZE_PLACES`] × [`PIXEL_SIZE_PLACES`] cells over the plan extent, each with its
//! cell area. The extent is the plan box of the surface's vertices, so a surface that covers a
//! small part of it (a steep band, a far fragment that stretches the box) can fall between the
//! places of that lattice. So the pattern is a bounded sequence of lattices: while fewer than
//! [`PIXEL_SIZE_MIN_VALUES`] places give a value, the lattice is made twice as fine per side, up
//! to [`PIXEL_SIZE_MAX_PLACES`] per side; the lattice with the most places with a value (the
//! finer at a tie) gives the size. A surface that fills its extent stops at the first lattice. At each place the top surface point (below) and each camera that gives it a valid
//! sample (the visibility operation, the facing rule, the valid region, the mask) gives its
//! axial footprint, the camera depth of the point over the focal length √(fx fy) of the
//! full-size photo: the size of one photo pixel there, as the cloud footprint of C6 (pxc-5x1m),
//! weighted by the photo pixels the camera has over the place's cell (|det J| of the Jacobian
//! from plan coordinates on the surface to source pixels, times the cell area). The default is
//! the weighted median of these footprints over all places and cameras (the lower one at an even
//! split): about the footprint of one full-size photo pixel, the reference's default (UI-024,
//! AV-059), and robust where a small region has very fine or very coarse sampling (pxc-tocq; the
//! earlier rule, the less resolved plan direction of the best camera, gave a pixel 1.42 times
//! the reference's on `phone-28`). With no place of any lattice that gives a value there is no size: the stage ends before dispatch
//! with the reason, and never chooses a size by itself.
//!
//! # The pixel size from a largest side ([`pixel_size::for_long_side`])
//!
//! The step may give the largest side of the raster in pixels in place of a pixel size. The
//! pixel is the longer side of the extent over that number; when the outward rounding to the
//! lattice from zero then gives one pixel more, it is the longer side over one less, which keeps
//! the side at or below the number (so the number is at least 2). A region of the step clips
//! the extent first.
//!
//! # The top surface ([`surface`])
//!
//! Per plan point, a ray from above the work volume down the up axis meets the bound surface.
//! The step setting `top_surface` ([`surface::TopSurface`]) says which hit is the top, inside
//! the work volume:
//!
//! - `front_facing`: the highest hit on a face whose normal (by its winding) has a positive up
//!   component. Faces seen from behind are skipped, so a cave ceiling seen from above is cut
//!   away.
//! - `topmost` (the default, measured against the reference run): the highest hit, whatever its facing. A top face that faces down (an overhang, a
//!   surface that the cameras saw from below) is coloured from the side it faces.
//!
//! A hit outside the work volume is not surface (open point of the bead: a top point outside the
//! volume above a face inside it: the face inside is the top). Hits at one height count once (a
//! shared edge or vertex): of hits at the same ray parameter the lowest face id is the top. The
//! top point is chosen from the geometry before colour; when it has no valid sample the pixel
//! stays empty, never coloured from a lower surface. A pixel whose ray meets a second layer (of
//! front-facing faces, or with `topmost` of any face) below its top point counts in the share
//! with more than one layer.
//!
//! # Colour: the best valid image per pixel ([`colour`])
//!
//! The candidate cameras of a tile are those that the tile's box (its plan rectangle by the
//! heights of its top points) is not wholly behind: a conservative test, which removes no camera
//! that can see the tile. Per pixel the candidates are taken by the plan error of their sample in
//! output pixels, `hypot(e · t, max(r, 1))` ([`surface::Scene::by_score`]), with exact ties broken
//! by the lower image id (the score trial of dense §5.14a "Default seams"). `t` is the plan
//! displacement of the sample per unit of error of the surface along its normal (the plan distance
//! to the camera over the camera's distance from the plane of the smoothed slope below), weighed
//! with a height error `e` of [`SCORE_HEIGHT_ERROR`] output pixels ([`CONTENT_SCORE_HEIGHT_ERROR`]
//! with the seams moved by image content, whose cut keeps a small patch of a photo a few pixels
//! off from where the photos disagree, pxc-mnxv); on a level surface it is the
//! tangent of the view ray's angle from up. `r`
//! is the plan length that one photo pixel covers at the point, along the direction where it is
//! longest, over the output pixel: a photo coarser than the output, or one that sees a slope at a
//! grazing angle, smears it; below one output pixel the output cannot show the difference. `r`
//! takes the slope of the top surface at the scale of a lattice of [`SLOPE_STEP`] pixels
//! ([`surface::Slopes`]), not the face's own normal, which breaks the choice into single pixels
//! on a rough surface; `t` takes it on a coarser lattice of [`NORMAL_STEP`] pixels. With the focus
//! of the photos ([`focus`]) `r` is multiplied by how much more the photo is blurred at the point's
//! depth than a sharp photo of the set: a close photo focused on an object in front no longer wins
//! the ground behind it, which it shows a few pixels soft (pxc-mzeu). The score adds, at
//! [`SHARP_WEIGHT`] ([`CONTENT_SHARP_WEIGHT`] with the seams moved by image content, pxc-susb),
//! each photo's measured sharpness term ([`sharp`]): where photos see the same
//! textured ground, a photo with less edge energy than the sharpest (a shake, a soft lens corner)
//! counts as coarser, by regions of the photo so that the choice does not break into pieces
//! (pxc-6pcj). On the same patches each photo's plan error against the point where the photos'
//! rays meet is measured, and the score adds it at [`SHIFT_WEIGHT`] by the same regions: a photo
//! whose ray misses the ground by a few output pixels (its lens model at the frame's edge, its
//! pose) gives way to one whose ray meets it, so the pieces of an edge line up across a seam
//! (`gopro-415`'s scale card, pxc-1wfi). The start
//! score, the plan distance to the nadir point, took a low camera near in plan that saw the floor
//! at a grazing angle, and the pieces of a flat board did not line up across its seams
//! (`phone-42-checker`, pxc-fol5); the angle from up alone then took a camera above the globe there
//! that saw its side at a grazing angle, and its text smeared (pxc-dce2). The height error is taken
//! along the normal (pxc-6n37): a surface's error lies across it, and taken as vertical it let a
//! camera that sees a steep side at a grazing angle (its ray nearly along the side, so the error
//! moves its sample far) outscore the one that faces the side; the board's pieces, level, keep
//! their cameras. A score of the angle to the normal of the surface was tried and dropped: it takes
//! oblique, farther cameras on slopes, which moved the synthetic aerial scene's shifts (95 %) by
//! about a quarter. The first candidate with a valid sample gives the colour (the selected image,
//! which the product records). There is no seam setting.
//!
//! With the blend each pixel also has a second source ([`colour::Sources`]): the image selected
//! across the nearest seam when it has a valid sample at the pixel, else the next candidate after
//! the selected one with a valid sample ([`seams`]). The blend mixes two images across a seam only
//! where each is a source on the other's side; the next valid camera in score order often is not
//! the image across (on `gopro-415`, 407 photos, only 15 % of the seam pixel pairs had it on both
//! sides, and there the blend took the step from 5.1 to 1.7 grey levels, against 9.2 to 8.4 where
//! neither side had it; pxc-0z1r). The seams are found on a lattice of [`SEAM_LATTICE`] pixels;
//! a colour task selects the lattice points of a ring of the blend's reach around its tiles as
//! well, the same choices as the tasks that hold them, so the targets do not depend on the split.
//! A pixel with no seam within the reach has no second source: its blend is its own colour.
//!
//! The rim rule ([`colour::rim_reach`]): a pit is a pixel with a top point and no valid sample
//! (occlusion or no valid image). The photos about a selected pixel within [`RIM_RADIUS`] output
//! pixels of a pit are those that the pixels outside the rims within [`RIM_AROUND`] of it (a
//! square) selected. It takes the one that most of those pixels selected (a tie to the lower image
//! id), whatever its rank; when that one fails the tests below, the first of its candidates in
//! score order, before its selected one, that is about it and passes them: the ghosting filter did
//! not reject it and its footprint is in the valid region and unmasked, with no facing and no
//! visibility test, all its sub-samples as seen. On rough ground the fine relief at a pit's rim
//! hides the photo of the patch around from a pixel or two, and those pixels took the next photo
//! as slivers on one side of the rim; the reference keeps its patch photo across the rim and the
//! pit (on `gopro-415`, of the small filled pits of 1 to 10 pixels, it takes one photo over the pit
//! and the 3 pixels about it at 71 %, we took one at 18 %; where its photo differs from ours at
//! those rims, our visibility says that photo is occluded or faces away at 44 %, against 1 % far
//! from holes; pxc-p4wm). Whatever its rank: at the rim pixels of a photo other than the main one
//! of a small pit's ring, that photo ranked after theirs at 76 % (it faces away from the pit's wall
//! or sees it at a worse score), and the rule that took only the candidates before the selected one
//! left those pixels, a sliver that goes on past the rims (pxc-4d5j). The rule reads the selection
//! of a halo of [`colour::rim_reach`] pixels about a task's tiles, selected as the tasks that hold
//! them select, so it does not depend on the split; the lattice's labels and the targets of the
//! second source are the selection before it, and a pixel the rule moved whose target is the photo
//! it took has the photo it had as its target (a second source is never the selected one).
//!
//! A sample is valid when the camera sees the front of the top face; the footprint of the
//! output pixel (its four corners and a k × k pattern of sub-samples, all on the plane of the
//! top face) projects into the raster of the photo inside the valid region of the calibration
//! and on no masked pixel; and the pixel centre is visible (the visibility operation of
//! `parallaxcraft-visibility`, the target being the top face). `k` is the longest side of the
//! footprint in photo pixels, rounded up, at most [`MAX_SUBSAMPLES`]: a pre-filter over the
//! footprint when the output pixel is coarser than the photo pixel (dense §5.14a; the
//! reference-app samples with no pre-filter and aliases, DP-089). The colour is the mean,
//! in linear light, of the bilinear samples of the visible sub-samples (of the centre when no
//! sub-sample is visible), stored as 8-bit sRGB. A sub-sample decides only whether it enters the
//! mean: on a steep, rough surface the plane of the top face passes behind its neighbours, and a
//! least share of visible sub-samples left single pixels with no camera (pxc-fol5).
//!
//! An empty pixel keeps its reason ([`grid::Reason`]): no top point is a surface gap; else the
//! furthest check that a candidate reached and failed: occlusion (a camera had the footprint in
//! its valid region and unmasked, and the point was hidden or undecided) before mask, before no
//! valid image (no camera saw the front with its whole footprint in the valid region).
//!
//! # The blend ([`blend`])
//!
//! The step setting `blend` is `pyramid` (the default) or `off`. With `off` each observed pixel
//! keeps the colour of its selected image. With `pyramid` the colours of the selected images and
//! of the second sources are mixed by a masked Laplacian pyramid in linear light of
//! [`BLEND_LEVELS`] levels above the raster (dense §5.14a, DP-093): low frequencies across a wide
//! band about each seam, fine ones across a narrow one, so a step of exposure between photos is
//! spread and the detail stays sharp. Before it, with the default seams, the colours of both
//! sources are taken to the light that the photos of the place agree on, by a smooth gain per photo
//! ([`light`]): a lamp's shadow in one photo, its exposure and its fall-off do not stay as patches.
//! Then the default seams move off the edges of the
//! images' data (the ramp of dense §5.14a "Default seams", DP-090; [`blend::ramp`]): a seam where
//! one image's data ends (a frame edge, a mask, a hole the surface hides) moves [`blend::RAMP`]
//! pixels into that image's region, where the image across has data, so the blend has both images
//! on both sides; there the pixel takes its second source, which takes its selected image (on
//! `gopro-415` the specks of other photos along ridges and rims, each a ring of such steps, grow
//! into patches whose seams blend). Then a speck of one photo within another where the photo
//! around is valid too (a few pixels where the two scored about the same, whose textures do not
//! line up at that scale) takes the photo around, its second source ([`blend::specks`]). Above the
//! two finest levels the pyramid works on each image's difference to the mosaic of the selected
//! colours, so photos that agree give that mosaic; the
//! two finest levels take each image's own colours, so the mosaic's step across a seam where an
//! image's validity ends does not come back in its sharpest bands, and at the finest level a seam
//! is soft over seven pixels on each side; on the third level an image takes its own colours as far
//! as they hold little of the kernel of the level above (its side of a seam where no image is valid
//! across: the step goes to the coarser levels), and its difference where they hold most of it (a
//! junction, where its mean would carry the texture between the parts). Past its validity, at a
//! pixel with two sources, an image takes the colour of a source at its gain over that source,
//! low-passed where both are sources, so a photo's exposure carries past its frame edge and the
//! coarse bands blend the seam there too. Near the edge of an image's validity its weights fade and
//! the second source takes the pixel at the finest level, so a seam along a frame edge is blended
//! on the photo's side. A blended colour with a channel below 0 (photos that differ much, mixed
//! with other weights per level, are not a convex mix) takes each channel within the span of the
//! pixel's two sources. A pixel with one valid source keeps its colour; states and reasons do not
//! change, and the recorded source is the selected image after the ramp and the specks. A blended
//! pixel reads the input less than [`blend::reach`] pixels away on one lattice for the whole
//! raster, so a window of tiles with that ring gives the bytes of the whole raster blended at once.
//!
//! # The ray tests on the device ([`gpu`])
//!
//! The kernel `raster.colour` is the GPU variant of the colour task (plans/speed.md §S4 "C10
//! plan-view orthomosaic"): the device answers the ray queries of the geometry pass (the front
//! hits of each plan ray, the segments of each candidate camera with the top face as the
//! target), the CPU decides the close ones and does the rest in `f64`
//! ([`colour::tiles_geometry_with`]). So every decision and every colour is that of the CPU path,
//! bit for bit. The candidates of a tile, the automatic pixel size, the gap fill, the reduced
//! levels and the product stay on the CPU.
//!
//! # Gap fill ([`fill`])
//!
//! After colour, over the whole raster, never per tile: the raster is read a band of rows at a
//! time and the gaps are joined across the bands ([`fill::GapFill`]), so no step holds the
//! raster or the bounding rectangle of a gap, and the result does not depend on the band. The
//! step setting `fill` ([`fill::FillMode`]; owner decision pxc-maec) says which holes it closes:
//!
//! - `holes` (the default, as the reference's hole filling): a hole is a 4-connected group of
//!   empty pixels whose reason is a surface gap, occlusion, or no valid image, whose
//!   4-neighbours are all inside the raster and observed. A masked pixel is never part of a hole,
//!   so a group beside a mask is not enclosed. A hole is filled when it is within the width limit
//!   below and its border holds data: no plane or camera check, so a hole that no image sees is
//!   filled (on `gopro-415` the empty pixels of the rock rim lie on surface that no photo sees,
//!   pxc-re03).
//! - `gaps`: only an enclosed surface gap (a group of surface-gap pixels, enclosed as above), with
//!   every check of this section.
//! - `off`: the holes of `holes` are found and counted, and each stays empty (refused as
//!   `switched_off`).
//!
//! The rest of this section is the rule of `gaps`; `holes` shares its width limit and its
//! pull–push. Its width is the diameter of the largest disc inside it (`2 d − 1` pixels, with `d`
//! the largest distance from a gap pixel centre to the nearest border pixel centre); a gap wider
//! than [`FILL_WIDTH_LIMIT`] pixels stays empty (the width limit, not an area limit). A plane is
//! fitted to the top points of the border pixels (total least squares); its front is its upper
//! side, or with `topmost` the side that the border faces face. It is refused when its
//! root-mean-square distance is above [`FILL_FIT_RMS_PIXELS`] output pixels, or its normal has
//! an up component of a size below [`FILL_MIN_UP`] (a well-conditioned meeting with each plan
//! ray). Each gap pixel, on that plane, must be inside the work volume and have one
//! camera that sees the front of the plane, has its footprint in the valid region and unmasked,
//! and passes the occlusion-only query, all for that same camera; else the whole gap stays
//! empty. The values come from the observed border of the whole gap only, by pull–push on the
//! common lattice (Gortler et al. 1996, "The Lumigraph", the pull–push step): the border colours
//! are summed into the cells of each level `l` (cells of 2^l pixels, from the raster's first
//! pixel); a gap pixel takes the bilinear interpolation of the cell centres of the finest level
//! whose four nearest cells hold data, in linear light. Filled pixels are never observations and
//! never the input of another gap (nor a pixel that bounds its width).
//!
//! # Tiles, reduced levels, and the product ([`levels`], [`product`])
//!
//! The raster is stored in tiles of [`TILE_SIZE`] pixels from its first pixel. A tile whose
//! pixels are all empty for one reason has a valid empty outcome and no payload. A tile that no
//! face's plan box meets ([`grid::occupied_tiles`]) has no top point at any pixel: it is a
//! surface gap, known before any ray is asked (the stage plans no colour work for it). A reduced level
//! halves the level above it from the same origin: a reduced pixel is observed only when every
//! pixel of its footprint (clipped to the raster) is observed, filled when all are observed or
//! filled and one or more is filled, else empty; its colour is the linear mean of the non-empty
//! pixels. Levels are made until one tile holds the level, from the rows of the level above as
//! they come ([`levels::Pyramid`]: each level holds at most two rows of tiles of the level above
//! it). The coverage shares come from the full raster.
//!
//! # Colour enhancement ([`enhance`])
//!
//! With the step setting `colour_enhancement` on (FV-09; off by default), after the colour and
//! before the gap fill: levels from the raster's own lightness histogram, shadows lifted by the
//! local Laplacian filter on the common masked pyramid (one-sided, with a gain limit), and a
//! little more saturation with a gamut rule. Pixel states never change. The split into blocks and
//! one coarse task gives the same bytes for any split; its own constants are versioned with
//! [`enhance::VERSION`], so a raster without it keeps its keys.
//!
//! # Open points decided here (MVP-C10)
//!
//! Tile size, the MVP split (the stage), the edge rule (closed barycentric bounds, lowest face id
//! at one height), the tie rule (lower image id), gap connectivity (4-connected), the sample
//! pattern of the pixel size, the pre-filter, and the numbers of the plane fit and the pull–push
//! are the constants and rules of this document, versioned with [`KERNEL_VERSION`].

pub mod blend;
pub mod colour;
pub mod content_seams;
pub mod enhance;
pub mod fill;
pub mod focus;
pub mod ghost;
pub mod gpu;
pub mod grid;
pub mod levels;
pub mod light;
pub mod parts;
pub mod pixel_size;
pub mod product;
pub mod pyramid;
pub mod seams;
pub mod sharp;
pub mod surface;
/// Always built: the check row of [`gpu`] runs its scenes on a node.
pub mod testkit;
#[cfg(test)]
mod tests;

/// The version of the method and its checks (cache key of the C10 task kinds); it includes the
/// version of the visibility operation. 3: tiles record the source image of each observed pixel.
/// 4: the step setting `top_surface`. 5: the score of the view's angle from up and the
/// visibility of a footprint by its centre (pxc-fol5). 6: the automatic pixel size is the photo
/// pixel's axial footprint (pxc-tocq). 7: the score counts the plan length of a photo pixel
/// (pxc-dce2). 8: the fill closes the enclosed holes of `fill = holes` (pxc-re03). 9: the blend
/// (its second valid sources and pyramid, pxc-erho). 10: the second source is the image across the
/// nearest seam, and the blend fades an image's mixing weight by its validity's share (pxc-0z1r).
/// 11: the score's height error lies along the normal of the smoothed slope (pxc-6n37). 12: the
/// default seams move off the edges of the images' data before the blend (the ramp, pxc-01kg). 13:
/// the score's resolution takes the blur of each photo at the point's depth, and the height error
/// is 6 (pxc-mzeu). 14: with the seams moved by image content the score's height error is
/// [`CONTENT_SCORE_HEIGHT_ERROR`] (pxc-mnxv). 15: the specks of the default seams move to their
/// second sources before the blend, and the soft seam at level 0 has a radius of 7 (pxc-zmjq). 16:
/// with the default seams the score takes the measured sharpness of each photo where it sees the
/// ground of other photos ([`sharp`], pxc-6pcj). 17: with the seams moved by image content the
/// score takes it too, at [`CONTENT_SHARP_WEIGHT`] (pxc-susb). 18: with the default seams the score
/// takes each photo's measured plan error against the point where the rays of the photos of its
/// ground meet ([`sharp`], pxc-1wfi). 19: the rims of a pit take the photo about them with no
/// visibility test (the rim rule, pxc-p4wm). 20: the photo that most pixels about the rim selected,
/// whatever its rank, over rims of 5 pixels and a window of 8 (pxc-4d5j). 21: with the default seams
/// and the blend each photo's light is taken to the light its ground has in the photos ([`light`],
/// pxc-za3l8). 22: the rays of that meeting point weigh less the more oblique they are ([`sharp`],
/// pxc-zdz3e).
pub const KERNEL_VERSION: u32 = 22;
/// The height error of the surface that the source score weighs against the resolution of the
/// photo, in output pixels (ours; measured on `phone-42-checker`: in pxc-dce2 at 4 or less the
/// board's pieces no longer line up across seams, at 16 the globe's text smears again; in pxc-mzeu,
/// with the focus of the photos, the tiles under 0.7 of the reference's sharpness fell from 18.3 %
/// at 8 to about 16 % at 6 with the board as level, while at 4 small patches of a close photo
/// that is a few pixels off there broke the board's lines at some norms of the focus and not at
/// others: 6 keeps a margin).
pub const SCORE_HEIGHT_ERROR: f64 = 6.0;
/// The weight of a photo's measured sharpness term in the source score ([`sharp`]; ours,
/// pxc-6pcj, on `phone-42-checker` with the default seams: the tiles under 0.7 of the reference's
/// sharpness 9.3 % at 1.5 (the board's worst line 0.308 mm, 0.31 allowed), 8.7 % at 2 (0.194 mm);
/// at 3 the board's affine rms was 0.239 mm, 0.21 allowed).
pub const SHARP_WEIGHT: f64 = 2.0;
/// The weight of the sharpness term with the seams moved by image content (`seams` = `content`),
/// in place of [`SHARP_WEIGHT`] (ours, pxc-susb). Their height error
/// ([`CONTENT_SCORE_HEIGHT_ERROR`]) already trades further toward resolution, and the term, which
/// compares the photos' edge energy at the output's pixel, adds to that trade: at 2 a photo a few
/// pixels off took 89 % of the board of `phone-42-checker`. Measured there (one fixed frame for
/// the judge; without the term 14.4 % of the tiles under 0.7 of the reference's sharpness, the
/// board's affine rms 0.203 mm, worst line 0.154 mm, 144,202 seam pixels): at 0.75 13.5 %, at 1
/// 10.5 %, at 1.25 9.9 % (rms 0.200 mm, worst line 0.299 mm with the board split between two
/// photos, 143,089 seam pixels), at 1.5 8.7 % and at 2 8.4 % with the board's rms 0.224 and
/// 0.237 mm (0.21 allowed); at 2 neither a height error of 6, a dead zone of 0.3 of the term nor
/// a cap of 1 kept it.
pub const CONTENT_SHARP_WEIGHT: f64 = 1.25;
/// The weight of a photo's measured plan error against the point where the rays of the photos of
/// its ground meet in the source score with the default seams, per output pixel of error ([`sharp`]; ours, pxc-1wfi: at 1 `gopro-415`'s
/// scale card went from +1.00 % scale, 10.0 % spread and 0.48 mm after-shift rms to −0.17 %,
/// 6.4 % and 0.38 mm (the reference: −0.07 %, 5.0 %, 0.36 mm), `phone-42-checker`'s board from
/// 0.200 to 0.197 mm affine rms and 0.194 to 0.179 mm worst line, its tiles under 0.7 of the
/// reference's sharpness the same 30; at 2 the card was −0.11 %, 8.6 %, 0.31 mm but 13.8 % of the
/// checker's tiles under 0.7).
pub const SHIFT_WEIGHT: f64 = 1.0;
/// The height error of the score with the seams moved by image content (`seams` = `content`,
/// [`content_seams`]), in output pixels, in place of [`SCORE_HEIGHT_ERROR`] (ours, pxc-mnxv). The
/// cut puts a seam where the images at its sides agree and pays for its length, so a small patch
/// of a photo that sits a few pixels off, whose seams cross edges the photos place apart, goes to
/// its neighbour, and the score can trade further toward resolution. Measured on
/// `phone-42-checker` (one fixed frame for the judge): the tiles under 0.7 of the reference's
/// sharpness were 15.6 % at 6, 14.4 % at 5 and 13.9 % at 4 with content seams (16.2 % with the
/// default seams at 6), the board's worst line 0.158, 0.154 and 0.294 mm (0.31 allowed): 5 keeps
/// a margin; with the default seams at 4 the line was 0.97 mm.
pub const CONTENT_SCORE_HEIGHT_ERROR: f64 = 5.0;
/// The pixels between two nodes of the lattice of the slope of the top surface
/// ([`surface::Slopes`]; ours).
pub const SLOPE_STEP: u32 = 16;
/// The pixels between two nodes of the lattice of the slope whose normal carries the score's height
/// error ([`surface::Scene::ranked`]; ours, measured on `phone-42-checker` in pxc-6n37: at
/// [`SLOPE_STEP`] the floor's small bumps move the score, and the seam pixels grew by a third; at
/// 128 the globe's sides lose part of the gain).
pub const NORMAL_STEP: u32 = 64;
/// The side of a tile, pixels.
pub const TILE_SIZE: u32 = 256;
/// The pixels between two points of the lattice on which the seams of the second sources are taken
/// ([`seams`]; ours: a target is one of the images across a seam within the pyramid's reach of 259
/// pixels, so the lattice only has to find the nearest seam; the selection of the ring of lattice
/// points around a colour task's 4 × 4 tiles is 8 % of its pixels).
pub const SEAM_LATTICE: u32 = 4;
/// The levels of the blend's pyramid above level 0 ([`blend`]; Proposal: the depth of the
/// reference's push–pull fill, DP-094; its blend's band count is not known, DP-093). The
/// pyramid's reach, `4 · 2^6 − 4` = 252 pixels and the soft seam's 7, stays within one tile; with
/// the colours of the images past their validity (pxc-3a6d), the specks and the ramp
/// ([`blend::reach`]) a window reads 323 pixels about its tiles, into a second ring of tiles.
pub const BLEND_LEVELS: u32 = 6;
/// The sample places of the automatic pixel size per side of the plan extent, on the first
/// lattice (Proposal).
pub const PIXEL_SIZE_PLACES: u32 = 32;
/// The places per side of the finest lattice of the automatic pixel size: the budget of the
/// sampling pattern (ours).
pub const PIXEL_SIZE_MAX_PLACES: u32 = 512;
/// The places with a value at which the automatic pixel size takes a lattice and refines no
/// further (ours).
pub const PIXEL_SIZE_MIN_VALUES: usize = 256;
/// The most sub-samples per side of the footprint of an output pixel (pre-filter; Proposal).
pub const MAX_SUBSAMPLES: u32 = 4;
/// The radius of the rims, output pixels: a pixel within it of a pit (a pixel with a top point
/// that no photo sees) takes the photo that most pixels about it selected, with no visibility test
/// (crate document, "Colour", the rim rule; measured on `gopro-415`, pxc-p4wm, pxc-4d5j).
pub const RIM_RADIUS: f64 = 5.0;
/// How far about a rim pixel, output pixels (a square of side `2 a + 1`), the photos that it may
/// take are selected by the pixels outside the rims, and counted (the rim rule; pxc-p4wm,
/// pxc-4d5j).
pub const RIM_AROUND: u32 = 8;
/// The widest gap that is filled, output pixels (Proposal of dense §5.14a: 64).
pub const FILL_WIDTH_LIMIT: f64 = 64.0;
/// The largest root-mean-square distance of the border points from the fitted plane, in output
/// pixels (Proposal).
pub const FILL_FIT_RMS_PIXELS: f64 = 2.0;
/// The least up component of the unit normal of the fitted plane (Proposal: about 75° from up).
pub const FILL_MIN_UP: f64 = 0.25;
/// The coarsest level of the pull–push (cells of 2^l pixels); a gap with no data there stays
/// empty.
pub const FILL_MAX_LEVEL: u32 = 10;

pub use grid::{Grid, PROJECTION_WORDS, PlanFrame, Projection, Reason, State, Volume};
