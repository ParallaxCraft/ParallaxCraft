# The ParallaxCraft icon set

Our own drawings for what is photogrammetry: the steps and their products, the work volume, the
views and tools of the 3D view, and the panes. The app draws them beside the icon catalogue of
craft-ui, which gives the icons every app has (new, open, settings, pin, a warning). Both are
on one grid with one stroke, so a menu or a toolbar that mixes them reads as one set.

- `svg/`: the drawings, one file per icon. They are the source.
- `sheet.png`: every icon at 16, 20 and 24 px on a light and a dark ground.
- `sheet.py`: makes `sheet.png` again from `svg/`.
- `crates/ui/src/icons.rs` registers the set (the icon `svg/depth.svg` has the name `pxc_depth`)
  and says which command, product kind, pane and state shows which icon.

All drawings are our own work. None is copied or traced from another program.

![The set](sheet.png)

## The idea

The set speaks the language of the mark (`brand/parallaxcraft-mark.svg`): a box seen from above
at 30°, and one point in the accent colour. Photogrammetry makes measured geometry from
photos, so each drawing has two inks with one meaning each:

- **Ink** is geometry that is given: photos, cameras, rays, the box, the instrument.
- **Accent** is what the step finds or what the tool acts on: the point, the product, the face
  that the view looks at, the arrow of an export. An icon has at most one accent part.

An icon must read without the accent: a disabled button and an icon on a strong fill show it in
one ink.

## Grid, stroke, shapes

- View box 24 × 24. The centre lines of the strokes stay between 2.25 and 21.75.
- Straight edges lie on 2.25 + n × 1.5. At 16 px these are the centres of the pixels, so the
  edges are sharp at the size the app uses most. An icon that is symmetric about its centre
  stays on 12 (the catalogue's icons do the same).
- Stroke width 2, round caps and joins, no fill; these attributes are on the root element. The
  app scales the width to the stroke of the theme (`stroke.icon`), as it does for the catalogue.
- Corners: radius 2 for a frame, 1.5 for a small frame.
- Clear space between two strokes: 2 or more (one pixel at 16 px).
- Angles: horizontal, vertical, 45°, and 30° for the box.
- A fill is a face: the face a view looks at, the facet of a surface, the tile of an
  orthomosaic, a masked area, the plane of a cut. Nothing else is filled.
- No colour in a file. A part of the root with `class="accent"` takes the accent colour of the
  theme, any other part the ink of its place. A colour class is only on a part of the root.

## Vocabulary

| Shape | Meaning |
| --- | --- |
| Frame 19.5 × 13.5 with a ridge line | A photo |
| Dot 3.4 wide | A point of a cloud (smaller or larger where the size is the message) |
| Dot 4.5 wide | A camera station |
| Dot 5 wide, accent | The point: what is measured |
| Line from a station | A ray |
| Triangle from a station | The view of a camera |
| Box (half width 9.75, rise 5.625, height 8.25) | The work volume, the 3D view |
| Diamond with facets | A surface |
| Rhombus with tiles | The ground plane, an orthomosaic |
| Filled plane, larger than the box | A section cut |
| Arch | A closed space (a cave, a tunnel) seen from its mouth |
| Plus, minus | Add, reduce |
| Arrow up and to the right | Export: the product leaves the project |
| Lens | Locate |

A dot is a line of no length (`M12 12h.01`) with its own `stroke-width`, so the app scales it
with the strokes.

## The icons

| File | Drawing | Stands for |
| --- | --- | --- |
| `project` | The outline of the box and the point | The project |
| `block` | Two photos, one behind the other | A block of images |
| `current`, `not_current` | The point, small; a small ring | The state of a product at the end of its row: the one the next steps read, and an older one. A product that is out of date has the warning diamond of the catalogue. In a table or a list: an image or a file that is used, and one that is set aside |
| `photo` | A photo with the point | The image inventory, ingest, the Images pane |
| `photos_add` | A folder, plus | Add a folder of photos |
| `photo_add` | A photo, plus | Add photo files |
| `photos_locate` | A photo, lens | Locate moved photos |
| `quality` | A photo with rising bars | Image quality |
| `masks` | A photo with a filled area | Masks |
| `raster` | A frame with cells | The Raster view pane |
| `sensors` | A square sensor with its four edge marks and the principal point | Sensors |
| `match` | Two photos with one tie line between a point in each | Matches |
| `orient` | Two stations, their rays to the point, the base between them | Orientation |
| `depth` | A station, its view, and a stepped profile at its end | Depth maps |
| `dense` | A diamond of points around the point | The dense cloud |
| `threshold` | Rows of points, a slider line through them, fewer points below | The confidence threshold |
| `surface` | The diamond as facets, one filled | The surface |
| `decimate` | The diamond with one edge, minus | The decimated surface |
| `ortho` | A rhombus of four tiles, one filled | The orthomosaic |
| `pipeline` | Two steps on a line, a play triangle | Run a pipeline file |
| `export_points`, `export_cameras`, `export_surface`, `export_ortho` | The product small at the lower left, the arrow out | The exports |
| `volume` | The box | The work volume box, shown or hidden |
| `volume_set` | The box over a length with end marks | Set the work volume by numbers |
| `volume_edit` | The box with three handles | Edit the work volume box with handles |
| `volume_rotate` | The box over a turn arrow | Turn the model frame (the rings of the 3D view) |
| `points_confidence` | Three columns of points, small to large | Colour the points by confidence |
| `points_height` | A pile of points beside an arrow up | Colour the points by height |
| `section_cut` | The outline of the box with a plane through it, larger than the box | The section cut |
| `section_cut_to_view` | The plane, and an arrow that brings it | Move the section cut to the view |
| `inside` | The mouth of a tunnel and its far end | The inside view |
| `model_frame` | The outline of the box with three axes inside | The model frame |
| `view_front`, `view_back`, `view_left`, `view_right`, `view_top`, `view_bottom` | The box with the face the view looks at filled; a hidden face shows through the open box | The predefined views |
| `view_fit` | Four corners of a frame around a small box | Show all |
| `axes` | Three axes from the point | The 3D view pane |
| `orbit` | A sphere and a turn arrow around it | Navigation of the 3D view |
| `pick` | A pointer at the point | Select |
| `measure` | Two points, the line between them with a tick | Measure |
| `marker` | A circle with cross hairs around the point | A marker |
| `scale_bar` | Two points with a bar between them, under a length with end marks | A scale bar |

`pick`, `measure`, `marker` and `scale_bar` are drawn for tools that have no
entry in the window yet; each gets its place with its tool.

## Marks inside the panes

A mark before a line, a cell or a value is an icon (`Mark` in `crates/ui/src/icons.rs`), never a
character in the text: the app's font has no geometric shapes or signs, so `●` or `⚠` draws as an
empty box. The words stand beside the icon; where there is no room for words, the icon has a name.

## A new icon

1. Look for it in the catalogue of craft-ui first. Draw only what is photogrammetry.
2. Use the vocabulary. A step has the icon of its product; an export has the product and the
   arrow out.
3. Judge it at 16 px, on a light and a dark ground, and in one ink. Compare it with its
   neighbours in the menu and in the tree: it must differ from them at a glance.
4. Add the file to `svg/`, its name to the set in `crates/ui/src/icons.rs`, and a row here.
   Run `python3 brand/icons/sheet.py` and look at the sheet.
