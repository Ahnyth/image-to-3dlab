# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- **The queue's finger check says where a finger too many comes from.** A hand with more than five fingers is
  still sent to be looked at, whatever its raw model shows, and the check makes the same cuts on the raw model to
  name the source: "a hand with a finger too many (left hand 6, right hand 6; the raw model shows the same: make the
  raw model anew)" or "...; the raw model shows 4 there: AssetFurnace made it". A generator's six-fingered raw model
  is made anew, not passed on to a game. Any other hand that shows what its raw model shows, no more and no fewer
  parts, passes; fewer than the raw still asks for a look.
- **A raw model's hard edges stay hard in the game figure.** `--normal-smooth` joined every split point of a model
  from elsewhere and shaded it smooth below 62 degrees, and the game mesh was hard only above 62 too, so Hy3D's armour
  plates, claws and knuckles came out as round bulbs that read as extra fingertips. Its own hard edges (both sides'
  normals 20 degrees apart where the surface bends 20 degrees or more) now stay hard in the model the normal map is
  baked from, and the game mesh is made hard along them by place. Splits on round places (UV seams, facets) are still
  joined, so faces stay smooth. `--no-raw-creases` gives the old shading. The queue's route for a model without a
  skeleton keeps them in the model its normal map is baked from too.
- **A thinned prop keeps its raw model's hard edges too.** The queue's route for a model without a skeleton shaded
  the thinned mesh round everywhere (a spirit wolf: 4 of 2,252 points hard, its raw model 5,589 of 24,999; now 651),
  so a plate's rim or a claw lived only in the normal map. `prop_ready.py --harden-along RAW` now makes the thinned mesh
  hard along the raw model's own hard edges, by place and only where the thinned edge bends 10 degrees or more
  itself, before its normals are baked; the queue runs it between thinning and baking. `--crease-reach` widens how
  far off such an edge may lie: the queue adds its remesh's voxel.
- **figure_check no longer doubts the fingers of a curled or closed hand.** Its cuts lie level across the hand; curled
  fingers, or claws of different lengths, lie on no one level, so seven of nine finished heroes came back as "look at:
  fingers" though every hand has four fingers and a thumb. A hand that shows too few is now cut again at every slant: a
  row of four in three neighbouring planes is a hand (4 to 9 on good hands, at most 2 on mittens), a row of five still
  fails. A closed fist (thick, its fingers apart and folded back) is named and left to the eye instead of called a
  mitten; a fist whose fingers are one block still speaks up. The Hero chain's own gate on a built hand is unchanged.
- **`foreign_model.py` reports on every figure of the batch folder.** A run with `--only` left a report with that one
  figure. Figures an earlier run finished now keep their place, with their saved check, or a new one when a check was
  added since.
- **A fist beside the thigh no longer drags spikes to the hip.** The auto-rig can give patches of a hanging hand to
  the leg's bone; once the arm rose, they stayed behind. `figure_tidy.py` (part of `foreign_model.py`) finds every
  patch of skin whose whole rim belongs to bones far away in the skeleton and gives it its rim's weights, and takes
  a far bone's share from a single point (one claw tip drew a line to the thigh); a cape's blend stays. Two limbs
  that really grew together are named in the report instead, for a look.
- **A demon arm's cracks glow, not its haze; a lightning bolt keeps its white core.** `game_ready.py --glow` painted
  every texel of the glow's hue flat and widened it. Cracks painted bright in a dark haze of their own colour now glow
  alone whenever the two are far apart in brightness, however many there are (before: only when they were a quarter of
  the hue or less). The new `--glow-own-paint` leaves the paint as it is and lets the accents glow in it, for a model
  whose paint is already sharp: a bolt's white core stays white between its yellow edges.
- **`prop_ready.py --glow` keeps an animal's eyes.** The glow painted every accent flat in the glow's colour and widened
  it, which a thin line needs at a game's camera; a wolf pup's orange eyes lost their shading and their glint and became
  two flat discs, its ember spots grew into blobs. An accent wider than 4 texels (at 1024) now keeps its paint and glows
  in it, so an iris keeps its shading and a pupil stays dark; a thin line is painted and widened as before. An accent
  decides as a whole, measured on the model's surface across the UV seams, so a seam through an eye or a crack's wide
  fork shows no crumbs and no knots. `game_ready.py`'s glow on figures with a skeleton is unchanged.
- **`--normal-from` takes a model without paint.** A sculpt or a generator's finest export often has no material; the game
  step stopped with "no painted mesh". Only `--colour-from` needs the paint.
- **`game_ready.py` takes a model from elsewhere (Hy3D, a shop) with its own normals and normal map.** Two faults made
  its face faceted: such a model's normals are split along every UV seam and facet, and `--normal-from` baked each
  split as a line; the new `--normal-smooth DEG` joins its points and shades it smooth below DEG degrees first. And
  with one file for `--colour-from` and `--normal-from`, the colour bake took the model's own normal map off it, so
  the figure's map held the bare shape only; such a model is now read once for each.
- **Built hands take the figure's own hands' lightness, and a hand marking keeps its glow.** `hero_hands` matched a
  built hand's paint to its drawing only, and a drawing can draw a dark gauntlet silver: the new hands came out
  whitish with dark blotches. After the tone match their lightness now goes to the figure's own hands' (their
  markings left out) when those agree with the picture's hand, else to the picture's, and their spread is damped
  toward the old hands' (`hand_level`). Carried hand markings take their paler glow along (`marking_halo`): only
  the vivid core came over, at a third of the rune's size.
- **`--drop-hidden` reads the body's sealed inside once, from the mesh before thinning.** Thinning widened the slit
  of a stitched seam (a grafted hand's wrist) past the closing, so a thinned figure's whole inside read as open air:
  the drop kept thousands of hidden inner triangles, which took the visible surface's triangles and poked through
  it (dark shards on a knight's tabard and shin). Every try now asks the unthinned mesh's hollow (`hollow_air`).
- **Built hands keep the figure's own hand markings and their glow.** A drawing keeps a glove's colour but drops what
  is painted on it, so the Sturmmagier's glowing blue rune on the back of both hands came back as plain black gloves.
  `hero_hands` now carries the old hands' markings (vivid colours far from the hand's main one, on at most a quarter
  of it) onto the new hands, texel by texel from the nearest old surface facing the same way (`--hand-markings
  carry`, the default; `drop` keeps the build's paint), and records them in `hands.json`; the Hero chain then leaves
  the game step's glow on hands that carry them instead of passing `--glow-not-on-hands`.
- **`--keep-normals` keeps the normals only on a grafted face and round its seam, not on the whole head.** The thinning
  spares the head as a whole (`--head-protect 1.0`), so the model's own normals were kept on every head triangle;
  on a class figure they shaded the underside of an ear lighter from below than the version before (figure_check's
  light 0.71 %, 0.21 % without the option). The new `game_ready.py --keep-normals-face FACE_JSON` takes a Hero head
  stage's face.json, reads the grafted face (its result's last part) of the model the game step takes its shape from,
  and keeps the normals only within `keep_normals_seam_m` (1 cm) of it and one ring of triangles round that, so the
  body's pieces the face's seam cut stay whole (the jaw fix `--keep-normals` was made for). The Hero chain passes it
  after a kept head stage (`Models.face`, kept in `chain.json`); a chain record written before keeps the old rule.
- **figure_check frames the head's close views on a grafted face far above a low head joint.** Every head check
  (dark strokes, jagged outline, loose flakes, the neck ring, the light on the shape) drew its close views on the
  rig's head joint; on rigs whose head joint sits at the neck's foot (5 and 11 cm under the grafted face on two class
  figures) they showed the neck and collar and only the face's lowest 1-4 cm, so a pass said little about the face.
  When the face `face_piece` finds has its chin a quarter of the head's size or more above the joint, the frame now
  runs from the joint (the neck's foot) to above the face's eyes, and the head's size is the face's height (at least
  the joint's estimate, at most what reaches the head's top). A rig whose joint frames the head keeps its frame: on
  all 35 rigged in-game figures it is unchanged. On the same rig, a version before without such a face (`--before`,
  a chain stage's input) is measured in the same frame, so "worse than the version before" compares the same place.
- **figure_check finds a grafted face far above a low head joint, and frames its seam on it.** `face_piece` looked
  for the face's middle just above the rig's head joint; on rigs whose head joint sits at the neck's foot (5 and
  11 cm under the grafted face on two class figures) it looked at the neck and collar, said "no face of its own"
  and the face seam check never ran, a pass that was none. With no face just above the joint it now looks again a
  quarter of the head higher each time up to the head's top, where only a sheet facing the front counts (all of a
  grafted face's area faces the front; hands, hats and strands 10-60 %), so a hat of its own is still no face. The
  seam's close views keep the head's scale and move to hold the face's skin part, which they showed only its lowest
  centimetre of before.
- **Hero hands: a hand that overshoots its triangle budget is cleaned up once more.** The clean-up size was planned
  from the share of the reference clean-up the hand takes, and a small clean-up spends a larger share on the hand: the
  Beschwoerer's 3,000-face clean-up kept about 580 faces a hand against budgets of 340 and 329. A hand more than 1.25
  times over its budget is now sized again by the share just measured (`tighter_sizes`, once); the finger guard
  still steps a hand whose fingers merge back up.
- **Game-ready: `--hand-protect` spares only the built hands, not the cuff and wrist (`--hand-mask`).** The
  protection reached every vertex weighted to the hand bones, and on the Beschwoerer most of those are the sleeve's
  cuff and the wrist: the thinning took the triangles from the chest and shoulders instead, and figure_check saw
  lighter patches at the fur collar. `--hand-mask HANDS_JSON` (the Hero hands stage's record, which now names each
  wrist cut's direction) lets only what lies past the wrist cuts resist (`hand_mask_planes`, `built_hand_mask`); the
  Hero chain passes it for a kept hands stage. Without it, or with a record from before, nothing changes.
- **Hero hands: new hands take the picture's lightness, not the drawing's.** The hands' paint was matched to the
  drawing they were built from, and a drawing can draw a dark gauntlet silver (the Waechter's hand L* 60.3 where the
  picture's is 51.9 and the game figure's old hands 45-52): its new hands came out 25-51 L* lighter than before. The
  tone they are matched to now moves by the picture's hand against the drawn one (`drawn_tone_shift`); a drawing
  that missed the picture's colour is still painted from the picture's hand as before.
- **Hero chain: built hands no longer take the triangles of the chest and shoulders.** The game step spares built
  hands from its thinning (`--hand-protect 1.0`, or the fingers join), and the hands stage put them on at the
  rigged model's own density: on a 40,000-triangle figure thinned to 14,000 the new hands kept 2,569 triangles where
  the old ones had 280, so the chest and shoulders were thinned from 1,356 to 618 and shaded in lighter patches at
  the collar. `hero_hands.py --game-faces N` (the chain passes its game step's `--decimate-to`) now cleans each new
  hand of the rigged model up to its old hand's share of those N triangles (`hand_budget`), and a hand whose fingers
  merge there (the finger count: 4 per cut in at least 2 of 16 cuts) is cleaned up 1.5 times finer, step by step up
  to the reference clean-up, until they hold. When the game step thins a `--mesh-from` model (`--game-mesh`, the
  chain names it), that model takes the same budgeted hands; the finer models it bakes from keep theirs as before.
- **Hero hands: a knuckle crease is no longer taken for the wrist, so a new hand is not sized to the old fingers.**
  The figure's wrist search took the valley nearest the fingertips; on a mitten-like hand that narrows all the way
  down, that was the crease at the knuckles, 2.2 cm from the tips and 7 cm past the rig's wrist joint (the
  Runenklinge's hands, the Jaeger's right). The new hand was sized to the fingers, a third of the old hand, and set on
  the old palm: hand builds that count five digits on their own showed 2-3 fingers per cut once grafted (six of six
  builds dropped). A wrist must now leave at least half of the hand bones' reach past the rig's wrist joint, and with
  no wrist the arm is cut at that joint instead of halfway along the profile. Rerun of the graft alone from the kept
  builds: the Runenklinge 2 -> 4 fingers per cut in 2 of 16 cuts on both hands; the Jaeger's grafted count now equals
  the build's own; the Waechter, the Beschwoerer and the Arkan-Duellant graft exactly as before.
- **Hero chain: the head stage is judged on the face seam and the light as the final check is.** The stage compared
  its game figure's head looks (dark strokes, jagged outline, loose flakes) and counted see-through over the whole
  figure at 400 px, 20 new pixels a side; `figure_check` counts the face seam close on the head (60 pixels) and the
  light on the shape. The Arkan-Duellant's head builds passed the stage's see-through count and failed both at the
  end (181 and 274 see-through pixels beside the face, light patches 2.4-2.6 %). `figure_check.stage_against` now
  adds `face_seam` and `light_on_shape` to the head stage, one measure for both.
- **Hero hands: no second cuff under the sleeve when the old hand is a mitten.** The figure's wrist is the valley
  between its cuff and its palm, at least 1.15 times narrower than both; the Arkan-Duellant's mitten is only
  1.12-1.14 wider than its wrist, so no wrist showed, the arm was cut halfway along the hand and the old mitten's top
  half (38 mm of it on each arm) stayed under the sleeve, a loose second cuff with the new, slimmer hand coming out of
  its flat-closed end. Failing the deep valley, the wrist search now takes a wrist under a cuff: the first valley from
  the arm, in the arm half of the profile, 1.5 times narrower than the cuff above it and 1.05 times narrower than the
  palm below it. The arm is cut just below the cuff's lip (8 mm below its mouth, the lip included) and the new hand,
  sized by the old hand's length from that wrist, reaches the old fingertips.
- **Hero face: no thin dark crack lines on the cheeks and chin.** Where the face's texture lies between a pixel the
  seam's cover paints (the smooth change into the figure's skin, the figure's paint over hair) and one it leaves to the
  picture, the cover's colour was read as it is, and beyond its reach that colour is the figure's own paint all over:
  the Nachtschwinge's old eyes and cheek shadow showed through as a line about one pixel of the face's window wide,
  from the eyes' outer corners down both cheeks and along the chin, up to 17 levels darker than both sides. The
  cover's colour is now read weighted by its weight, so such a texel takes only the colour the cover holds where it
  reaches.
- **Hero face: no pale streak or drawn shadow where the face meets the cheek beside the hair.** With the seam run out
  to the old cheek's edge, the face carried the picture's own edge shading onto the cheek's side: on the Nachtschwinge
  a drawn cheek shadow 1 to 4 % of the head's width inside the seam and a pale rim between it and the hair (25 levels
  lighter than a few pixels in), lifted further by the seam's paint offset, a streak down the cheek seen at three
  quarters. Where the figure's own paint and the picture's are both skin, the face's paint over 6 % of the head's
  width inside the seam is now the smoothest paint that meets the figure's at the seam and the picture's further in
  (Laplace's equation, `hero_face.seam_blend` and `harmonic_fill`, together with the hair rule in `seam_cover`): one
  smooth change from the face to the figure, no shadow band, rim or pale band. Over hair, a hood or a collar the
  picture's paint stays, and so does an eye, a brow or a lash the picture draws there (left out of the fill, so its
  dark draws no halo). Paint only: the face's shape and texture coordinates are the same. A first try (the figure's
  paint over 1 %, eased into the picture's over 3 %) left the shadow beside a wider, ragged pale band.
- **Hero face: a graft that opens the head from the side is cut again against where the face finally lies.** The
  face cut the figure against the face as built, then rose up to 1.7 cm at its seam (in full to hair beside it) or
  kept its own high relief there; the figure's surface behind that raised edge was gone, and one looked under it into
  the head from the side. On the Arkan-Duellant (a free side lock at the right temple) that was 37 new see-through
  pixels from the left on every seed, and the Hero chain dropped its head stage three times. The face command now
  counts the see-through of its graft from four sides as the chain does (seconds); past the chain's limit it grafts
  again with `graft_face(cut_to_face=True)` (only what stands in front of the face or within two tuck gaps behind it
  goes, checked at every corner) and keeps that graft when it opens less (the Arkan-Duellant: 37 -> 13, 17 and 8 new
  pixels on its three builds). The finer models get the same cut; `face.json` says which and the counts.
- **Hero chain: `chain.json` names the options the final game step ran with.** `final.game_options` held the options
  as the chain started, so a figure whose kept built hands added `--hand-protect 1.0` and `--glow-not-on-hands` was
  recorded without them.
- **Figure check: a repaint is no new patch in the light.** "Light on the shape" against a version before failed a
  figure whose shape had not changed: the game step's colour transfer painted a temple under a hair lock its own skin
  where the version before carried the lock's dark, and the temple, turned away from the front-left camera, lay
  darker than the skin round it (0.74 % of the view's skin, same vertices and normals). The check now also lays this
  figure's skin on the version before's shape, and a mark that shape shows too is not new; a changed shape still
  fails (the four faults it was set on still do).
- **Hero chain: a Pixal3D stage is built again before it is dropped.** Pixal3D's build differs from seed to seed (one
  glove drawing came out once with five separate fingers and once with two fused), yet the chain dropped the head stage
  whole when its one build failed its check (the Arkan-Duellant's head, twice), and the boots stage kept its first
  build. Now a head or boots stage that the chain's own check drops is built again with the next seed (`--rebuilds`,
  default 3 builds; `--rebuild-seeds`), keeping its tool's crops and drawings, and is dropped only when every build
  fails; a rerun after a drop builds with the seeds not yet tried. The report and `chain.json` name each build's seed
  and why it was kept or dropped. A stage added later that builds with Pixal3D gets this by default.
- **Hero chain: built hands keep their fingers in the game step.** Built hands (the chain's hands stage kept, or the
  rigged model's provenance names Hero hands) are now thinned with `--hand-protect 1.0` (was 0.6, which still
  pointed two built fingers and let two glove fingers join), unless the options after `--` set it. After the game
  step the chain counts the game figure's fingers; when the rigged model's hands pass and the game figure's do not,
  it runs the game step once more with the hands fully protected and keeps that figure when it passes. The game
  step's figures are now keyed on the options they really run with, so a figure made without hand protection is no
  longer taken for the same models with it.
- **Finger check: four fingers in at least two cuts.** `figure_check`'s finger count passed a hand whose four fingers
  showed in one of its 16 cuts alone (a gap a coarse clean-up opened); the game step's thinning then joined two of
  them. A five-digit hand now passes only with 4 separate pieces in at least 2 of the 16 cuts (`hand_status`), in
  figure_check, the chain and the Hero hands stage alike; the value names the cuts (`left hand 4 in 3 of 16 cuts`).
- **Hero hands: a gloved figure gets gloved hands.** The picture editor drew the Arkan-Duellant's black glove as a
  bare hand in all eight drawings, the stage kept them by their finger count alone, and the finished figure got
  skin-coloured hands with gold fingers. The hand stage now measures the picture's hand (the figure's old hand past the
  wrist, projected into the crop: its median colour and how much of it is skin-toned) and each drawing's hand below its
  sleeve the same way, and drops a drawing whose hand's median colour lies more than 25 L\*a\*b\* units from the
  picture's (the bare drawings sat 56 to 62 from the black glove). A hand that is
  not skin is asked for as a glove of its colour ("black glove", never "skin": three drawings of three then kept the
  glove, 1 to 8 units from the picture's; the Daemonenhexer's bare drawings sat 3 and 7 from its bare hand). When no
  drawing keeps the colour, the nearest five-digit drawing is built and the hands painted from the picture's hand
  (`--colour-miss paint`, the default: five separate black fingers where the figure's own hands were a creased mitten),
  or with `--colour-miss keep` the figure keeps its own hands (exit code 3, the reason in `hands.json`; the Hero chain
  then skips the stage, as it does for boots). A hand's clean-up whose bounds stray from its build (a coarse one of a
  glove's thin fingers sat 3.7 % off, allowed 3 %) is made again finer instead of stopping the stage.
  A rerun redraws a drawing made with another prompt. The Hero chain passes `--glow-not-on-hands` to the game step once
  its hands stage is kept and the game options make something glow (the new fingers took the figure's gold glow), unless
  `--glow-on-hands` asks for glowing hands.
- **Hero hands: the stage hands on only hands the chain's finger count keeps.** Pixal3D's build of one drawing and seed
  differs from run to run: in the Hero chain the Arkan-Duellant's glove build fused two fingers, the chain's own count
  (`figure_check.fingers`) found 3 and 3 per cut where a five-digit hand shows 4, and it dropped the whole stage, though
  the stage's all-round count had kept the build. The stage now runs that same per-cut count on its grafted figure and,
  while a hand counts wrong, drops the build that hand came from and grafts the next kept one (next seed, then next
  drawing); when every build of the kept drawings is dropped, it makes one more drawing within `--tries` and builds
  from that (both kept glove drawings of the Arkan-Duellant drew two fingers pressed together, and all four builds
  counted 3 per cut, even with 64 cuts). It stops with a plain message when none is left. `hands.json` reports
  `builds_grafted`.
- **Hero hands: no flap where a hand comes out of a wide cuff.** Where no wrist shows on the figure's arm, the cut runs
  through the sleeve's mouth: on the Arkan-Duellant 1.55 times as wide as the glove's wrist. The new hand's wrist was
  stretched to it over a quarter of the hand, and the glove's top lay across the palm as a loose flap, a sheet when seen
  from the fingertips. A cut more than 1.25 times as wide as the new wrist (`CUFF_RATIO`; the Daemonenhexer's 1.13 to
  1.16 eases in as before) now leaves the hand as built, and the stitch closes the cuff flat round it; `hands.json`
  reports `wrist_eased` beside `wrist_ratio`.
- **Hero face: made lighter no further than it shows no facets.** The density rule gave the Nachtschwinge's new face
  1,500 triangles, and with its hair fringe, eyes and nose its light strayed from the fine face's on 19 % of it: pale
  polygons on the cheeks, facets round the nose. Neither a decimation weighed by the normal's turn nor relaxing the
  triangles back onto the fine face helped at that count (both worse); the face now keeps more triangles until its
  light, drawn smooth as the game step shades it from the front and both three quarters, strays on no more than
  7.5 % of it (`hero_face.lighter_without_facets`, `facet_share`): 2,500 for the Nachtschwinge (5.9 %), a flat face
  no more than asked. `face.json` reports `face_facets`.
- **Hero face: no dark notch under the chin where the cut leaves the old chin's lip.** The seam's surface takes
  strands off the figure's front, and it took the lip the cut leaves of the Nachtschwinge's old chin for one: the
  face's skirt, laid behind that surface, dived 4.5 cm back under the chin, a shelf whose tip reached a pixel into the
  window and showed as a dark notch from the front. The skirt now hides behind the nearer of that surface and the
  figure's front as it is (`hero_face.skirt_under`'s `front`); the notch is gone from the game figure.
- **Hero face: no ledge where hair beside the face ends at the seam.** The face rises in full to the figure's hair
  beside it, and where that hair ended at the seam (the tip of a side lock) the face dropped back to the cheek at once:
  a ledge along the lock's underside, painted with the picture's dark hair and in shadow, drew a black stroke from the
  Nachtschwinge's eye toward its ear seen from three quarters. That rise now grows at most 63 degrees (`TAPER_SLOPE`) from where
  the face rises less at the seam (`hero_face.taper_rise`), so the lock's end slopes into the face; face.json reports
  `seam_tapered_max`.
- **Hero face: a lighter face spends its triangles on the face, not on its hidden edge.** The decimation kept every
  point of the face's outline, the skirt hidden under the figure's cut edge: on the Nachtschwinge 392 points, where
  523 of its 1,500 triangles went, and its cheeks and nose came out in large flat facets. The outline is now first
  thinned where it runs straight, within a pixel of its line (`hero_face.thin_border`); the same 1,500 triangles
  leave 202 at the edge, and the face's shading strays from the fine face's by more than 0.05 on 12 % of it instead
  of 21 %.
- **Hero face: the seam keeps off the head's own edge.** Where the figure's front falls away behind the head's edge
  (the jaw over the neck), a seam run out to that edge carried the depth behind it in as the surface the new face
  meets: on one figure the face lay up to 1.4 cm under the jaw's cut edge at the jaw's corner, the jaw's coarse facets
  were laid back onto it by up to 4.6 mm, and the face showed through that dent from the side and from three quarters
  as a pale patch with a hard edge, with ragged bits at the jaw from the front. The seam now keeps six pixels inside
  every such step near it (a fall of a tenth of the head's width within two pixels, both as the front is and without
  its strands, at least twelve pixels long); a lock, a hood or a brim in front of the face, a strand's edge and the
  outline against nothing leave it where it was. The same figure's game model: the old cut edge over the face 11.4 %
  of the seam -> 0 %, the longest new crease in the light 44 -> 19 px (limit 40), the patch gone.
- **Hero face: a face made lighter keeps its seam.** The face was made lighter before it was cut along its seam and
  laid under the figure's cut edge, so large flat triangles crossed the seam: the cut followed their edges and the
  tuck up to the figure moved only their few points. On one figure the old cut edge hung over the face along 17.5 %
  of the seam (10.3 % with the fine face; figure_check's limit 12 %) and a block of the face, painted with the
  picture's hair, stood out beside an eye as a dark wedge. The face is now cut, tucked and laid under the edge fine and
  made lighter afterwards, where its final shape is flat (its texture coordinates worked out again for the points the
  decimation moved): the game figure's seam 11.4 %, the wedge gone, the triangle count as before.
- **Hero face: no hair from the picture on the face's edge where the figure shows skin.** The picture's hair lock may
  reach a few millimetres further than the figure's own, and just inside the seam the face lies on the figure's own
  shape: one figure's face carried the lock's paint onto its jaw corner and temple, black notches from the front and
  a black wedge from the side. Within the hair margin inside the seam, and on the face's skirt past it, the face now
  takes the figure's own paint where the picture shows hair and the figure skin.
- **Hero face: a face matched to its head's density has no stair steps.** A new face finer than the head it replaces
  was laid out on a coarser grid, and every edge across it (where the fringe crosses the face, round the eyes, the
  nose's root) became a staircase of the grid's squares: on one figure 1.78 times coarser, square notches a second
  reviewer called clear in every view and that a rerun at the fine layout took away. The face is now built fine and
  made lighter where its skin is flat (a quadric decimation, `fast_simplification`, that keeps the outline's points
  and the fine points along each edge in the surface): the same figure's face 1,493 triangles for 1,582 on the coarse
  grid, the game figure no heavier (8,784 triangles for 8,901), its eyes and brows smooth.
- **Hero parts keeps a figure's own boots when they follow its picture.** The boots stage builds each new boot from a
  drawing, and the drawing may make up a boot the picture does not show: one figure's own mid-calf boots with a gold
  V cuff became tall riding boots with a tan heel, 92 % of their paint from the drawing. With a top (`--top auto` or a
  row), `hero_parts.py --boots` first measures the figure's own boots against the picture in its own front camera:
  from the boots' top down to the ankle, how much of them lies past the picture's outline, and down to the drawn feet,
  how much of the picture's boots they leave bare (a sole made up under the feet does not count; the game-ready
  step's foot rule cuts it). Under 15 % both, the boots stay and the tool stops with exit code 3 before drawing
  anything (`--even-if-fine` builds anyway), and the Hero chain says so. Two approved figures' own boots measure 6 and
  12 % past and 0 to 2 % bare; boots the stage built wrongly, each as wide as two legs, 18 and 40 % past and 40 and
  44 % bare.
- **`game_ready.py` no longer turns an open piece inside out when one edge is folded.** `clean_mesh` ran Blender's
  `recalc_face_normals` on every face as soon as two faces ran a shared edge the same way, and its guess of "outward"
  flipped an open piece (a face swapped onto a head): the face culled in the game and the bake read the surface behind
  it. Now only the patches beside a folded edge that the outside sees from their back are flipped (rays from their faces;
  `visible_winding_flips`), and the report counts them as `faces_reoriented`.
- **`game_ready.py --glow` no longer lights slivers of hair in the glow's own colour.** A red glow meant for a coat's
  trims lit the brightest bits of the figure's red hair as scattered flecks: the hair is cut into many thin islands
  in the atlas, and a thin island of hair passes the width gate as if it were a painted line. A glowing bit whose
  ring is mostly the glow's own hue and that is no brighter than that ring now stays paint; a trim on black cloth and
  a bright line on a dark plate of the same hue glow as before. The ring is measured on the surface, across the UV
  seams (the bit's own triangles and the ones round it), not in the atlas, where next to a sliver of hair lies
  whatever part was packed beside it.

### Added
- **figure_check poses the figure and finds skin that is drawn into spikes.** Patches of a fist on the thigh's bone show
  nothing at rest and drag spikes to the hip once the arm rises; the check passed such a figure. It is now posed as a
  game moves it (nine poses), and an edge between bones far apart that grows to six times its length or more counts: 10,
  39 and 563 on three faulty figures, 0 to 3 on 33 good ones, a fur cape from shoulder to leg among them. The report
  names the two limbs and the centimetres and shows the worst pose with the spikes boxed. From 6 edges it asks for a
  look, from 20 it fails. Skin that tears between neighbouring bones is not judged (`image_to_3dlab/motion_check.py`).
- **`foreign_model.py`: one verdict a figure and one picture for the whole batch.** `DIR/report/overview.jpg` shows each
  figure raw and finished from the front, finished from the back and in the pose its skin moves worst in, with "ready",
  "look: why" or "failed: why", the doubtful ones first and the doubted place close up beside them. A hint the raw model
  shows as well (spiky hair) is no doubt. The same verdicts stand in `index.html`, in the last printed line and, for a
  program, in `report.json` ("summary", "overview", and per figure "verdict", "why", "file").
- **`foreign_model.py --write-figures` writes a first figures file to correct**: every model found with its name, the
  default height and the glow colours its paint suggests, marked as suggestions. And `--then hibernate` (Windows) puts
  the computer into hibernation two minutes after everything is written; a file `stay_awake` in the output folder or
  Ctrl+C stops it.
- **A foreign model's accents glow in their own paint by default** (`foreign_model.py`; "glow_own_paint": false for a
  figure switches it off). `game_ready.py`'s own default is unchanged.
- **One command turns a folder of raw models made elsewhere into finished game figures.** `scripts/foreign_model.py
  FOLDER --figures figures.json --out DIR` takes dense painted models without a skeleton (Hy3D, a shop, a sculpt) and
  runs each through the auto-rig, `game_ready.py` and `figure_check.py`, or without a skeleton through Finish's
  thinning and `prop_ready.py`, and writes one line a figure into `DIR/report`. `--stage rig` does the graphics card's
  part for all of them, `--stage finish` the rest; a rerun keeps what is done, one figure's failure never stops the
  others. A finer version of a model ("fine") gives the normal map and is refused when its shape is another.
- **Three repairs for a figure made elsewhere (`image_to_3dlab/figure_tidy.py`), part of that command.** The skin
  weights between the legs go over into the hips and the crumpled triangles there are smoothed, as far as three poses
  then fold them less (a coat's inside keeps its weights); the glow map fades out 3 texels (at 1024) before another,
  dark UV island, so a game's halo does not light the neighbour part (on six figures 0.1-4.3 % of the halo fell on
  other parts, 0.0-0.2 % after); nodes, accessors and buffer views nothing uses leave the file (4.3 of 13.5 MB on
  one).
- **`I2L_BLENDER_DEVICE=cpu` bakes on the processor**, so `game_ready.py` runs while the graphics card is busy
  (about 10 minutes a figure instead of 2.5).
- **`game_ready.py --keep-normals`: the model's own smooth normals where the game step leaves its triangles as they
  came.** The game step throws the incoming normals away and makes them anew from the geometry. A grafted Hero face's
  seam cuts the figure's own large triangles (3.5 cm at the Nachtschwinge's jaw) into pieces; the face stage gives them
  smooth normals, made anew they shade flat: a darker patch under the jaw (0.42 % of figure_check's view from below,
  limit 0.35 %). With the option every triangle that comes through the cleaning, the feet fix, the thinning and the
  drop as it was keeps its corner normals (matched by place, so both sides of a welded texture seam keep their own);
  a vertex beside a thinned or changed triangle keeps none on any corner, so the normals made anew blend in over the
  next triangle instead of stepping; a vertex on a crease the game step makes hard (an edge whose two triangles stand
  more than 62 degrees apart; an open rim is none) keeps none either, because Finish's retopo exports every model
  smooth across every crease and the hard edge made anew is truer there (kept, the Nachtschwinge's jaw crease leaned
  25-33 degrees and shaded a darker patch at the neck); a model that came in shaded flat keeps none. The report says how many
  (`kept_normals`). Off by default: other figures come out as before. The Hero chain turns it on by itself once its
  head stage is kept (`Models.new_face`, in `chain.json`'s models), unless the options name it already.
- **figure_check looks at the shape in the light.** A new check draws the head close up from the front, both
  three-quarter fronts, the sides and below with the figure's own (smooth) normals, lit from the camera as a game
  shades it, and beside it unlit (the base colour): what the light shows on the skin that the paint does not, a crease
  (the light jumping with no step in depth) or a patch clearly darker or lighter than the skin round it. Against the
  version before (`--before`) a new patch over 0.35 % of a view's skin or a new crease over 40 px fails: the first
  Nachtschwinge v19h's grey chin, made again (0.92 %), the later v19h's grey fleck at the jaw (0.65 %) and
  skin_sorcerer_c's jaw patches (1.86 %) fail, six approved rebuilds against their versions before pass (0 to 0.26 %). Alone it only counts, for a person to look at: a face's
  own nose and cheekbones shade it too, and approved figures show as much as faulty ones. The report gains "head lit"
  and "head unlit" sheets; a figure whose GLB has no normals is drawn smooth, as a game imports it.
- **The Hero chain counts see-through holes in each shape stage's own models, before the game step.** A stage's hole
  showed only in the game figure ten minutes later (skin_sorcerer_c's face stage: 223 pixels one sees through from
  behind in its shape model, 145 in its rigged one). `figure_check.see_through` counts, from the front, back, left and
  right with back faces culled as a game draws, where something shows but no surface faces the camera, in seconds;
  a shape stage (hands, head, boots) that adds more than 20 such pixels on one side of its rigged or shape model is
  dropped before its game step. figure_check's report also draws the head twice as large beside the measured views
  (three light specks under a brim showed only on an enlarged picture).
- **figure_check's hand views draw the hand alone.** From inside, the body stood in front of the palm (the view
  showed the other hand's back), and from the tips the sleeve and the cape; the palm and the fingertips were never
  shown. Each hand's views now draw its own triangles only.
- **A new face no finer than the head it replaces.** The rule Hero parts take (`hero_parts.matched_faces`: no finer
  than 1.5 times the model round it) holds for the face too: skin_sorcerer_c's face had 4,705 triangles where the head
  it replaced had about 2,026, the game step's head protect kept them and thinned the body about 30 % harder. The face
  is laid out coarser to match (`hero_face.matched_step`, at most 8 of the window's pixels apart); face.json gives the
  target (`face_faces_target`).
- **The chain passes `--hand-protect 0.6` to the game step once it keeps new hands**, unless its command line names
  its own: without it the even thinning to 14,000 triangles left them thin flat claws.
- **The Hero face's cut never goes through the head.** Where the face's build shows no face (skin_sorcerer_c's lower
  cheeks), its relief falls to the build's own back of the head, up to 0.9 head widths behind the figure's face, and
  the cut, which takes what lies just behind the new face, followed it through the head and out of the back hair:
  holes a game shows from behind (dark shards in the game figure's back hair, 223 see-through pixels behind the full
  shape model). `hero_face.py` now measures the cut against the new face only where it is a face, reached from the
  nose without a cliff and less than a quarter of the head's width behind the figure's front; the four models it wrote
  for skin_sorcerer_c show no hole from behind. Where the new face falls into the head, the log says so and face.json
  gives its share (`off_cliff_share`).
- **Where the new face is no face, the figure keeps its own skin.** On skin_sorcerer_c the old lower cheeks were cut
  away all the same, and the new face's pits showed from the front as mottled grey, white and maroon patches with
  ragged edges beside the jaw. The face's window now shrinks to what the new face takes: the part reached from the nose
  without a cliff and less than a quarter of the head's width behind the figure's front, smoothed as the window's own
  edge and holding the nose; outside it neither is the figure cut nor the new face set in. face.json gives the share
  left out (`face_left_out_share`).
- **Hero parts set a part into each finer model no finer than that model.** The finer models a figure's game step takes
  its shape and paint from got every new part at 150,000 faces: skin_sorcerer_b's two boots took its 58,000-triangle
  shape model to 344,000, and the game step's even thinning to 14,000 left the body a few thousand (a smashed face, no
  shins). `hero_parts.py` now measures each finer model's own density round the part (triangles per area in the part's
  box) and, where the part is more than 1.25 times finer, cleans it up again at a matching size (1.5 times the model's
  density, at least 1,500 faces); the shape model then grew to 60,000 and the game figure kept its body.
- **The Hero chain judges each stage on its game figure, and new boots keep their feet.** Each stage that changes the
  shape is compared on the game figure with the one before it, in its own region: the head's jagged outline, flakes and
  jaw strokes (`figure_check.against`), the feet reaching ahead of the ankles (`figure_check.feet`, also in the
  figure check). New boots stand where the game step will cut the figure's feet: the chain reads the cut game_ready
  plans from the figure's Finish run (`--feet-from`) and hands it to the boots (`hero_parts.py --floor-at`); stood on
  the made-up sole's floor below it, they lost their feet to that cut and were left as straight shafts; once the boots stage
  is kept, the game step cuts no feet (`--feet off`: the made-up sole went with the old feet, and a cut measured from
  the new lowest point took the new boots' feet). A problem game-ready names in its report after a stage and not before
  (a height off, colour patches) drops the stage: boots built far finer than the body took most of the triangle
  budget, the body came out crude, and only game-ready's report said so. A stage's
  colour check draws both versions in one frame (`colour_compare.shared_frame`): when the boots took the made-up sole
  away, the figure's box shrank 5.7 %, each was drawn in its own frame, and every thin trim read as a changed patch.
- **The Hero chain** (`scripts/hero_chain.py`): a rigged figure and its front picture to a finished game figure in one
  command, with no numbers given by hand. Hero hands, Hero head (the whole head under a hat's brim, or the face alone
  without one), the boots (where they end read in the picture; no boots, no stage), the band's runes carried round it
  (the band found in the picture; no band, no stage) and the game-ready step run in order on the rigged model and the
  finer models the game-ready step bakes from (read from its options after `--`). Every stage checks itself and is
  dropped when its check fails, the chain going on with the models from before it: the hands must count five digits
  on both sides, the colour the game figure takes its paint from must stay as it was outside where the stage changed
  the figure, and a stage that changes the shape must open no hole in motion that was not there before (a game-ready
  run on its models). One page (`report/index.html`, and `chain.json`) says what each stage did and measured and why
  it was kept, dropped or skipped, above the finished figure's own check (`figure_check.py`, against `--before` when
  given). A rerun keeps each stage whose inputs did not change; `--gpu-lock` folders let two runs share one card.
- **Hero hands** (`scripts/hero_hands.py`): a rigged figure's mitten hands replaced by hands with real fingers. Each
  hand is cut from the picture, upscaled, redrawn flat by the picture editor (fingers apart, seen from the back of the
  hand) and built on its own, so it fills Pixal3D's whole box; drawings and builds are kept only when their outline
  counts five digits and one thumb. The thumb is told by its cleft, which runs deeper toward the wrist than the gaps
  between the fingers, and must sit on the side the picture editor was told; its length says nothing (on 32 drawings
  the length rule kept 5, the cleft 13, twelve of them good to a second look and one unclear, and it still turns
  away six fingers and two
  thumbs). The wrists are found from the rig (no hand-drawn box), each arm is cut straight
  through below its cuff, and the new hand is put on at the old hand's place, length and turn and stitched to the arm as
  one surface: no overlapping skins at the seam (the Hero face's fault in #229). The figure keeps its skeleton and every
  body weight; the new hand moves as the old one did. The finer models a game-ready step bakes paint and bumps from get
  the same hands (`--also`). Armoured hands too: a section is measured as the solid its outer wall encloses, so a
  gauntlet built with an inner skin, a cuff's lip hanging round its wrist or a knuckle plate open toward the palm is
  cut below its cuff, not across its knuckles, where the Waechter's first gauntlet lost its thumb and needed a 0.70x
  squeeze to meet the arm. A build whose palm came out as a plate round an empty inside, or whose wrist is open plates
  where the figure's cut falls, is turned away for the next seed; where a build's inner wall is fused to its outer
  one, the stitch keeps to the outer wall. Each model's hands are as fine as the model round its wrists (`--hand-detail`; Pixal3D's own clean-up at that
  size), so a game-ready step thins them with the rest of the figure: with a raw hand in its shape model, the
  Waechter's game figure stopped at 37,887 triangles instead of 14,000 and came out 10 cm short.
- **Hero face** (`scripts/hero_face.py`): a figure's face built again on its own and set in between its hat brim and
  its collar. A face is a few dozen pixels of a full-body picture, so a thin hair strand can come out fat and in front
  of an eye, and Pixel Match then paints the eye's glow onto it. The face is cropped from the picture, upscaled and
  built alone (both eyes free), put where the picture has it through the build's own camera, and set in along a seam a
  little inside what the front view shows of the face: under a brim, above a collar, inside the temples and above the
  chin, found on the figure's front depth map with no hand-drawn box. Only the face is swapped, so hat and collar stay
  the figure's own (the Hero route's whole-head swap left loose slabs at a big hat). The new face is the build's skin
  as seen from the front, painted by the crop itself, so the eyes are the picture's own pixels; it reaches a little
  past the seam, tucked just behind the figure's surface, so the figure's cut edge lies over it. Its creases are
  rounded a little: built alone, a face can come out in crisp planes, and a game figure's decimation turned them into
  a hard line down the nose with dark facets beside it and under its tip. The crop's paint is moved to the figure's
  own just outside the seam and smoothly across the face (as in seamless cloning), since a figure's paint is often
  lighter or darker than the picture and the face's outline showed. Each model's new face is laid out about
  as finely as its old one (the 40k rigged model's took 3,200 triangles instead of 47,000). A rigged figure keeps
  its skeleton and the new face moves as the old one did. The finer models a game-ready step bakes paint and bumps from get the same face (`--also`). A
  figure with its Hero hands on (two parts) is read as it is.
- **Hero head under the brim** (`scripts/hero_face.py --region head`): for a figure with a hat brim, and best with a
  high collar, the whole head between the brim's underside and the collar is built again instead of the face alone:
  face, ears, side strands and the hair under the brim (`--region auto` picks it when the measure finds a brim over
  the face, else the face alone, and falls back to the face when the head cannot be set in). With the face alone, the
  coarse old head stayed all round it:
  a seam from the eye down the cheek, a thick side strand between ear and face, and under the brim open shells of old
  hair with gaps through which the hat's inside showed. The head is unrolled round an axis through skull and neck;
  the brim's tilted underside is read from below, the collar told from the neck by where the air between them opens to
  the outside (a collar's own wall is hollow too), and the neck followed down to where it fuses with the collar. The
  old head goes, hat and collar stay whole, and so does the hair under the brim: the hat's opening, where the hair
  meets the brim's underside (read from below, the brim's down-facing underside followed in from its ring), is found
  all round, and the old head is cut out up to just over it and the brim's innermost ring with it, so the cut runs
  through the brim's smooth underside, not along the seam where the hair meets it, as jagged as the build's mesh
  there, and out past any old hair standing out under the brim beyond it; the opening is closed by a part of its own
  in the hat's colour (the figure's own paint on the brim next to it), spanning it like a film (a fan from its middle
  folded where the outline turns back, dark spikes under the brim) that never rises over its own outline nearby, and
  the cap of the hollow's inner wall over it is kept above it (on a saddle-shaped opening the two films crossed, and
  the inner one, facing up, showed through from below as a see-through hole in the gallery), so from below the brim's
  underside runs on to the hair. The new head is the build's outermost surface (its own
  brim and collar left out, and any plate of it the rays only graze or lying further out than the old head reached: a
  piece of its brim stood out as a comb of thin plates under the hat) and keeps its own width up into the hat: under
  the brim it eases to that width (a high percentile of the build's softened surface there, rounded round the head),
  so a notch or a stray plate near the build's own brim sets nothing. On the Zauberer the old hair flaring out under
  the brim had stayed, and the new head was widened by up to 1.7 cm to cover it: a shelf wider than the head, a cap or
  a mushroom from below and behind. Without a brim found round the head the old head stays over the cut and the new
  head widens evenly to cover it, as before. It is stitched to the figure's own neck inside the collar, with every
  outline the cut leaves closed: no edge stays open round the head. It is painted by the picture where it faces the camera (the eyes are the picture's own pixels),
  moved to the figure's tone read there, and elsewhere by the figure's own paint seen from the head's axis (its old
  head's outermost surface in that direction), kept where it is the kind, hair or skin, the build has there, else
  the figure's own hair or skin colour (the build's own paint painted the Zauberer's hair in blue, white and tan
  patches, a helmet in close views). Where the build has no paint to tell hair from skin (over its own brim, and where
  the new head stands out of it) the head is hair, its skin counts only round the face and the ears (a
  build from a front picture makes up the back of the head; the Zauberer's came out bald), and up in the hat, over the
  old head's cut, the figure's own hair is carried up: right under the Zauberer's brim a quarter of the hair had been
  painted in his skin colour, and the band over the cut in tan streaks; taken as the nearest kind the build tells, his
  forehead's skin stood under the brim as a tan band. The hat's own colour, which Pixel Match bled onto the figure's
  hairline, is not taken onto the hair under the brim: the hair under it is carried up (cut up to the hat's opening,
  the Zauberer's head wore it as a plum strip with white specks all round, a fifth of the band under the brim; now
  none, and 97 % of that band is hair). The picture paints none of it over the cut,
  where it shows the hat: a dark band with teal flecks stood over his forehead. Its neck, from the stitch up to the
  chin's
  underside, takes the figure's own paint at the stitch, eased into the chin's skin over it (the picture's throat lies in the
  chin's shadow), so no dark beard shows under the chin and the stitch no change of paint, and it slopes down to the stitch under the chin and the jaw, rounded from side to side (a
  narrow neck under a wide jaw left a pocket that the game figure's few triangles spanned in the air, baked from the
  collar's dark inside). The neck reaches up to the jaw's edge beside the chin too (on the Zauberer 0.15 to 0.23 of
  the head's width over the stitch, where a groove under the jaw had stayed), the chin's and the jaw's lower edge are
  rounded (the build's chin has a flat underside, and seen from below it stood as a squared block), and the figure's
  own paint there is never taken darker than its skin by more than 30 (L*): beside the jaw its neck lies in the
  collar's dark, a black mark under his ears. Bits of the old head the cut leaves just past the region's edge
  (a chin's tip that dipped under the stitch) go with it. head.png shows the region unrolled, head_paint.png the new
  head's paint.
- **Hero parts** (`scripts/hero_parts.py`): any small part of a figure built again on its own at full detail and set
  in, as the Hero hands do for hands. A part a few dozen pixels big comes out of a full-body build coarse (a holstered
  pistol as a flat slab with the pistol's outline, boots as smooth tubes with their straps only painted on); cut from
  the figure's front view, upscaled, redrawn alone by the picture editor and built on its own, it keeps its shape.
  `--box` takes a part on the body by its box in the front picture (a second `--box` with `--mirror` takes the pair);
  it fills its box by height, is turned to lie along the body (a build from one drawing can lean: the Revolverheld's
  pistol by 21 degrees) and settles with its back on the body behind the slab Pixal3D made of it, never on the slab.
  Inside its outline the figure loses what lies in front of its back (the slab, a strap across it, a piece of the
  slab that reached past it) and keeps what lies behind (the thigh); every face the outline crosses is split, so no
  crack opens, and every outline the cut leaves is closed; the part moves rigidly with the bones the slab followed.
  `--boots` finds the legs from the rig, draws each boot from its outer side, stands it on the figure's floor with
  its sole laid flat and turned as the old foot was, as tall as the picture shows it (`--top`: where its shaft ends;
  `--top auto` finds that row itself, where the boot's colour ends up both shins from the ankle to the knee, a strap
  on the shaft not moving it, and stops with exit code 3 when the picture shows shoes, bare legs, one colour down to
  the foot or two legs that disagree; on ArcherSoul's figures it put the Zauberer's top at row 1062 of his front view
  where it had been read by hand at about 1060; a build deeper than long is a pair, one boot behind the other, and the
  next build is tried), cuts the leg straight across under its rim's lowest point, closes the
  cut and tucks the old leg inside it up to its
  top (the old boot's wider top showed over the new rim as a ledge); the boot takes the old leg's weights point by
  point, so it bends at the ankle. Each part is painted by the figure's own picture where that sees it,
  through the camera the figure was built with (found through its licence record) and past the coat in front of it,
  and by its own build elsewhere, moved to the picture's tones; the finer models a game-ready step bakes from get the
  same parts (`--also`), cleaned up to 150,000 faces (`--fine-faces`: two raw boots of a million faces each kept the
  game-ready step on one core for over thirteen minutes). A build is kept when it is one piece and touches itself on
  at most half a per cent of its edges (sheets meeting at one edge); one that touches itself more is made one closed
  skin (`--solid`: Blender's voxel remesh, thinned back to its size and its paint baked back on, through the Finish's
  own retopology), and the finer models get that skin too. The Zauberer's boots touched themselves on 1.5 per cent of
  their edges: in the 150,000-face clean-up the game-ready step made 81,000 triangles of a 14,000 budget and dropped
  the hat, and at 20,000 or 8,000 faces its thinning tore the sheets into shards at the ankle and the heel. The check
  counts each part's pieces, the edges left open round it, and a boot's sole against the picture's feet (the foot
  rule). `--hard` makes a hard part's nearly flat pieces flat and their edges sharp (a
  pistol, a buckle; never a face or cloth): planes are found on the build's smoothed normals, a strip of a tube or the
  facets of a round surface stay smooth, a plane's points go onto it and its edge splits the shading.
- **Pixel Match through a crop**: a view can carry its own focal length and principal point, so an upscaled crop of a
  run's picture paints where the whole picture would, only sharper; `occluders` are surfaces that hide what lies
  behind them without being painted (the rest of a figure a part was built for).
  the same hands (`--also`). Armoured hands too: a section is measured as the solid its outer wall encloses, so a
  gauntlet built with an inner skin, a cuff's lip hanging round its wrist or a knuckle plate open toward the palm is
  cut below its cuff, not across its knuckles, where the Waechter's first gauntlet lost its thumb and needed a 0.70x
  squeeze to meet the arm. A build whose palm came out as a plate round an empty inside, or whose wrist is open plates
  where the figure's cut falls, is turned away for the next seed; where a build's inner wall is fused to its outer
  one, the stitch keeps to the outer wall. Each model's hands are as fine as the model round its wrists (`--hand-detail`; Pixal3D's own clean-up at that
  size), so a game-ready step thins them with the rest of the figure: with a raw hand in its shape model, the
  Waechter's game figure stopped at 37,887 triangles instead of 14,000 and came out 10 cm short.
  (a chin's tip that dipped under the stitch) go with it. Where a collar stands round at least half of the head, the
  new neck reaches on down into it (0.3 of the head's width under the stitch), at least 1 % of the head's width round
  the old neck wherever that lies close to it, its lowest rows under the old surface, and ends closed there; the old
  neck's outline at the stitch is closed inside it; over the stitch the region stays as measured down to the stitch
  (measured deeper, the air between his collar and head opened to the outside lower down, his collar's inside was
  read 10 to 15 mm further out round his back, the cut took it away and the caps closing it showed as pink-white
  stripes beside his jaw). Stitched under the chin, the Zauberer's old neck had shown through
  his collar's open front down to 0.24 of his head's width, painted with his old chin's shadow: a dark zigzag and a pale
  chevron under the new chin. A narrow strand of the build standing off its own skin with air between (a strand over
  the forehead) is laid onto it, at most 2 % of the head's width off it: unrolled round the head it stood as a fin
  8 mm off his forehead, whose sides read as a dark notch; a wider lock keeps its volume and an ear (no air behind it
  along the rays) stays. The skin the picture does not see takes the face's colour as the picture paints it, shaded by
  the build's own paint (the build painted the head it built: an ear's bowl darker, its rim lighter; its own colours,
  orange at the head's sides, are not taken), and on an ear (found as the rounding below finds one, eased out round
  it) the picture paints no skin, since it sees the ear edge-on: his ears had worn the old head's pink, misplaced, and
  the right one a strand and the brim's dark violet from the picture. Elsewhere on the head's sides the picture stays:
  gated on all the skin off the face, its edge stood as a hard line down both his temples, cut his eye's outer corner
  into dark specks and turned a strand there to skin. On the head's sides a piece standing out of it no wider than 15 % of the head's width
  either side (an ear) stands at most 12 % of it out, its rim rounded over 4 %: unrolled round the head an ear is a
  fin whose rim the rounding kept as a wall, a flat oval plate with a hard rim. Neither the ears' rounding (done last,
  and never within 10 % of the head's width under the brim's cut) nor the strands' laying down (beside and behind the
  face, not in the band under the brim where the head's own width there is read) narrows the head under the brim: a
  first try did, and round the narrower head the hat's opening film showed its up-facing parts from below,
  see-through slits in the gallery (533 pixels against 20). Under the hair the neck eases into a
  narrower nape instead of ending in a shelf 3 mm deep. head.png shows the region unrolled, head_paint.png the new
  head's paint.
  Waechter's game figure stopped at 37,887 triangles instead of 14,000 and came out 10 cm short. The new hands' paint
  is brought to the tone of the drawing they were built from (`--hand-paint match`, the default; `keep` leaves it as
  built): Pixal3D's clean-up paints a built hand darker and far more saturated than its drawing (a summoner's skin
  L*a*b* 59/17/24 where the drawing and its own hands were about 69/7/13, its black wrap 7.5 L* for about 24), and the
  hands read as gloves of another colour. Each tone of the build's paint is moved to the drawing's same tone, not
  stretched: its contrast stays (quantile curves doubled the wrap's and showed the atlas's blocks), and a near-black
  lifted several times keeps that much less of its tint (the atlas holds the beads' red and teal there). The drawing
  is the reference, not the figure's old hand: the summoner's mitten below the cut is skin with brown creases where
  the new hand wears a black wrap, and the wrap came out brown. A shift over 20 L* is flagged.

- **Hero head, a deep neck without a ring**: where the new neck reaches down into a collar, the band over the
  stitch now eases from the new neck's own paint just under it up to the chin, not from the figure's old neck in the
  collar's shadow; eased from the old one, the new neck stood under a wizard's chin as a pale ring with a hard top edge.
  The new neck under the stitch counts as neck too: where the picture shows the collar's dark there, it turns into the
  skin a little shaded, easing in with how dark it is, so neither a black blotch nor a ragged edge stands under the jaw.

  The band never starts from a collar's dark: where the picture shows a shirt under the stitch beside the throat, the
  band starts from the skin a little shaded, easing in with how dark the shirt is, so neither a black blotch nor a
  ragged edge stands under the jaw; under the stitch the shirt stays.
- **Ring paint: a band's pattern goes on all round it** (`scripts/ring_paint.py`). Pixel Match copies the picture only
  onto surfaces that face it, so a hat band, a belt or a bracelet kept sharp marks in front and the generator's blur on
  its sides and back (the Zauberer's hat band: runes in front, blue smears at the sides). Given the band's box in the
  front picture, the arc the picture sees is repeated round the rest of the ring, cut between two marks and laid at the
  same height on the band, tilt included; only the marks travel (the band's plain colour is a slow trend round it, so
  the picture's painted light leaves no seam at the joins), what another picture sees keeps its paint, and only the
  ring's outer wall changes. Without `--box` the band is found in the front picture itself: a level row of marks
  evenly spaced round the ring, alike in size and colour, over most of the band's visible width, on one plain colour
  set off from what lies above or below it, the marks stopping at its edges; its box reaches a little past the band's
  visible rows and ends (a brim hides a hat band's lower edge, and the band's faces at its very sides lie on its
  outline). Of ArcherSoul's 28 figures only the Zauberer's rune band is one, and his band repainted from the found box
  matches the one from the box read by hand in every view round the hat; eyes and brows, a buckle with its loops,
  armour plates, a coat's trim and a fringe of hair are not. With no band in the picture nothing is written (exit
  code 3).
### Fixed
- **Hero face: a tighter seam between the new face and the figure.** Where the figure stood in front of the new
  face at the seam (the Nachtschwinge's cheek, up to 2.5 cm), the face could rise only 0.05 of the head's width, and
  the figure's cut edge hung over it: a light line down the cheek, and from the side and below a gap into the head.
  The face now rises to meet the figure's surface (up to 0.2 of the head's width; a strand standing off the surface
  is no target, so no ramp across a brow), is tucked half as deep, and a cut end still standing a little over the
  face (up to 0.05 of the head's width) eases down onto it; a strand standing further in front stays as it is (laid
  down, the Nachtschwinge's hair locks drew dark scratches on its cheeks). Where the new face's build showed no face
  (a pit, as beside skin_sorcerer_c's jaw), the
  face takes the figure's own shape, painted by the picture, instead of the figure's old jaw being cut away over a
  pit (the grey, white and maroon patches; keeping the old skin there left a crumpled piece of the old jaw instead).
  The crop's paint is matched to the figure's at every pixel just outside the seam, not only at the figure's points
  there (a coarse model's few points left a 5 L* step). face.json reports how far the face rose and the figure was
  eased (`seam_rise_max`, `seam_eased_max`) and how much of the window was filled (`face_filled_share`, replacing
  `face_left_out_share`). figure_check gains a face seam check, judged on the face's lower part (its sides and chin,
  where the seam runs through skin): the figure's cut edge hanging over a grafted face (fails over 12 % of the edges
  over it; the Nachtschwinge v19b 14.7 %, rebuilt 7 %), holes in the face that show the head behind it, and
  see-through beside it close up from the sides and below. Not yet closed: a faint line where the old cheek's own
  facet meets the face (seen from three quarters), and more see-through beside skin_sorcerer_c's face from three
  quarters after the pits are filled (both taken up in the next entry).
- **Hero face: the seam runs along the old cheek's edge, and no see-through beside a face framed by hair.** The
  Nachtschwinge's hard diagonal lines down both cheeks were the seam itself: it ran 0.06 of the head's width inside
  the face's reach, and the strip of old cheek it left (one flat facet of the coarse head, at another angle, in its own
  paint) showed between it and the side hair, from the front and from three quarters. `hero_face.face_window` now takes
  the figure's part and reads its paint: over the figure's own skin the seam runs only 0.015 of the head's width
  inside the reach at the face's sides (toward the chin the old margin stays: run out there, the seam reached the neck),
  never out over hair, a hood or a collar (run out over the Nachtschwinge's side lock, the cut took it: see-through
  from the side 12 -> 939 px), nor nearer it than 0.03 of the head's width (the picture's lock reaches a few mm
  further than the figure's paint has it; run up to the paint's edge, the face's edge carried the dark lock onto the
  skin as jagged notches at the jaw). The window only grows; the crop and the depth fit keep the old one, so a kept build still
  fits. Where hair or a hood hangs beside the face inside the window, the face now rises to it in full (inside the face
  the strand rule stays): held under it, skin_sorcerer_c's face lay up to 2.7 cm under the hair it replaced and from
  three quarters one looked over it into the hood (see-through 433 and 356 px in the face stage, now 5 and 0; in the
  game figure 161 and 9, now 11 and 0). The paint match leaves
  out the seam's pairs that are no one surface (hair in the figure against skin in the crop, a third of the
  Nachtschwinge's pairs, up to 196 levels apart), which lit its jaw corners up. face.json gives `seam_grown_share` and
  the skin colour found. Not closed: on the Nachtschwinge the line stays from three quarters on the cheek where only
  about 5 mm of the old cheek lie between the seam and a hair lock (the seam keeps 4 mm from the lock); there its paint
  (the old Pixel Match paint, lighter, on a facet turned toward that view) makes it, not its shape.
- **Add-ons on Windows: installing a new version over an old one works**, and an install leaves no temporary clone
  behind in `addons/`. Git keeps a clone's objects read-only on Windows, so replacing an installed add-on stopped with
  "Access is denied", and each planned or failed install kept its `.<id>-install-*` folder; every removal of a cloned
  folder now clears the read-only flag first, as `addon remove` already did.
- `scripts/figure_check.py` checks a finished game figure the way a second reviewer would: it
  draws the head, neck and hands up close (found from the skeleton) and counts the fingers per
  hand, finds a neck that reads as a pale ring, holes in motion (from game_ready's report) and,
  against the version it replaces, where the colour changed; dark strokes under the jaw, saw
  teeth along the head's outline, loose flakes and colour changes come back as "look here" with
  the spot circled, and fail only when they got clearly worse than before (or, with `--same-look`,
  when a rebuild that should only lose faults changed colour). An HTML page shows every view and verdict side
  by side, so a run of versions reads at a glance (`--series`). The hands are found by the bones' names on a game
  figure and by the skeleton's shape on a raw Rig output (its bones are bone_0 ... in no telling order), so the
  fingers are counted before the game-ready step too: the Zauberer's rigged figure shows mittens (3 and 2 pieces per
  cut), the same figure after Hero hands 4 and 4. A thumb whose tip reaches down among the fingers (Hero hands draw it
  long and spread) is told from a sixth finger by standing apart from their row; on the Sorcerer's grafted hands the
  cut there showed five pieces and the hand was failed for a digit too many it did not have.
- **`prop_ready.py --glow`: a glow for a model without a rig.** `game_ready.py --glow` needs a skeleton, so a slime,
  a rock creature with ember cracks or a pet before its rig left Finish with base colour and normals alone, and a game
  had to key the glow itself. `prop_ready.py --glow COLOUR` (repeatable, with `--glow-strength`, `--glow-width`,
  `--glow-max-width` and `--glow-max-area`) applies game_ready's body rules to the model's own paint inside its UV
  islands (the hue, the width gate, the bright split, the 8 % cap and its ladder; any width by default, so eyes glow)
  and writes the emission map into every LOD, each from its own paint; the record gives each LOD's glowing share and
  names a glow that lit nothing.
- **`game_ready.py --hand-protect`: the hands keep their fingers when the figure is thinned.** Thinned evenly to 14,000
  triangles, a figure's built five-finger hands kept about 200 triangles each and read as thin flat claws. Like
  `--head-protect` for the head, the hand and finger bones' skin now resists `--decimate-to` at the strength given
  (0 to 1, default 0: nothing changes); at 0.6 a figure's hands get about 1.7 times the triangles, the body gives up
  under 200, and the fingers read as fingers again.
- **Create can draw a prop's sides ("Draw the sides too").** A vehicle, a machine or furniture drawn from one side
  had its depth guessed by the 3D step (a scissor lift came out deeper than long). With the new box under Advanced: 3D
  model (front + back on, a prop), the 3D step first draws the side with the picture engine, or the subject's end when
  the front shows it side-on (`make_side_views.py`), and builds from four views, the sides shaping only. Also
  `pixal3d_generate.py --draw-sides`, the studio's `sides` setting and the agents' `draw_sides` choice.
- **`game_ready.py` caps the glow at 8 % of the figure (`--glow-max-area`) and moves it onto the head by itself
  when the eyes carry its colour (`--glow-where auto|body|head`).** A glow colour taken from a small accent (a knight's
  red eye slit) also matched his dark red cape faintly: the soft part of the colour match was never judged by
  `--glow-max-width`, so 25.8 % of the figure glowed while the report said 0.6 %. The report now counts what visibly
  glows (`glow_share`). Past the cap, when the colour lies on the head too (eyes, a visor slit), the head's skin alone
  glows (auto, the default), since colour cannot tell an eye slit from trims of the same red but the skin weights
  can. On the head the glow takes each colour's solid core of any width: eyes are compact patches of the exact
  colour, not lines (the width gate took a warden's eyes for plates while the soft match lit his cheeks); otherwise the glow is narrowed step by step (faint matches only beside a solid accent, a closer hue, thin
  lines only, dropped). The log says what was done; `--glow-where body` keeps the narrowed glow on the body,
  `--glow-where head` (or `--glow-only-on-head`) asks for the head alone, `--glow-max-area 1` lets large areas glow.
  Figures under the cap glow exactly as before.
- **`make_side_views.py` notices a front picture that already shows the side.** A vehicle drawn side-on has its
  profile as the "front"; asked for its right side, the picture engine drew that profile again, and the four-view
  build took a scissor lift's length for its depth too (a near-square footprint). When the drawn side has the
  front's outline, the script draws the subject's end and keeps it where it differs; where the end comes back alike
  too, the subject looks alike from every side (a round slime) and the side stands. The record says which view.
- `scripts/unity_humanoid_names.py` renames a rigged character's bones from `bone_0`... to Unity
  Humanoid names (Hips, Spine, ... LeftToes) or Mixamo names, so game engines map the skeleton
  on their own (#237).
- `scripts/game_ready.py` makes a rigged character ready for a game engine in one go: a cleaned
  mesh, one material with one texture atlas (the normal map's detail baked into the colour), the
  real height with the feet on the floor, engine bone names, at most 4 bones per vertex, every
  move kept. Optional: brighter for small on-screen figures (or `auto`, as much as the figure
  takes), glowing accents in a chosen colour (thin lines only, if asked), fingers folded into the
  hands. A report says what an engine would still trip over.
- `game_ready.py` keeps faces: a figure Finished at 8,000 triangles loses its nose, chin and eye
  sockets, because a face is a small share of the surface. Rig a finer Finish (40,000) and let
  `--decimate-to 8000 --head-protect 1` thin it here: the body gives up the triangles, the head
  keeps them. `--colour-from` paints the result from a finer model of the same figure, such as
  the raw model after Pixel Match (`photo_paint.py`), whose face keeps the picture's eyes;
  `--head-texel` gives the head more of the texture: by default (`auto`) as much as the colour
  source holds on the head at the texture size the game loads, from 1 to 4 times its share
  (`--game-texture 1024` for a game that shrinks every map to 1024; the atlas size otherwise), so
  a face never takes texels from the body that its picture cannot fill; a fixed `--head-texel 2`
  or `1` (no extra share) as before. Only the face grows (`--head-zone face`, the default: the
  head's front from the chin to the brows, between the temples), so a ponytail reaching the waist
  or a tall hat keeps the body's texels; a figure whose ponytail took 76 % of the map had the
  thin lines on its back plate melt into one blob. `--head-zone head` grows the whole head.
  `--mesh-from` does it without rigging again: it takes the finer Finish as the mesh and carries
  the skin weights over from the figure already rigged at 8k (a rig on a finer mesh sometimes
  misses the legs or the spine).
- `game_ready.py --look clean` takes the grey veil off a figure: by default every surface mirrors
  about 4 % of a bright room, and on a dark coat under a studio light that lifted the darkest
  tones from 7 to 29 (of 255) and halved the colour (measured against the picture it was painted
  from). `clean` mirrors a fifth of that (`KHR_materials_specular`), so dark cloth stays dark and
  colours stay full in engines and viewers that light with a bright environment; `stylized`, the
  default, is the material as before.
- `game_ready.py --normal-from <raw model>` gives a close-up version of a figure (a menu, a hero
  stage) a normal map baked from the fine raw model, so the engine lights its nose, lips and folds
  on the coarse mesh. Costs a second texture of the atlas's size.
- `game_ready.py` shades a character softly by default: only edges steeper than 62 degrees stay
  hard. Before, every UV seam above 25 degrees was hard too, and on a figure thinned to a few
  thousand triangles that showed each triangle of the face ("made by hand"). Soft edges cost
  nothing (the seams split the vertices either way); `--hard-seams` brings the old shading back.
- `game_ready.py --drop-hidden` spends the triangle budget on what can be seen: a generated figure carries
  a hidden inner wall inside its body, about half its triangles after the thinning. After the thinning
  it drops the triangles no ray from outside reaches and that face a sealed hollow, keeping any that a
  stride, a crouch, a straddle, arms up or a twist shows; the thinning aims higher first and adjusts per
  figure, so it still lands on `--decimate-to`. On a 14,000-triangle knight 63 % of the triangles are
  seen instead of 44 %.
- `game_ready.py --transfer-cage` / `--transfer-reach` let `--colour-from` and `--normal-from`
  reach deeper: where thinning sank spiky hair more than the default 12 mm into the finer model,
  the rays started inside it and painted skin-coloured patches into the hair; 30 mm / 60 mm
  cleared them on the faces tested.
- `game_ready.py` stops on a broken rig: when the auto-rig found no bone for a slot Unity's
  Humanoid needs (spine, shins, ...), it says which and writes nothing, since such a figure bends
  wrongly in every move; `--allow-missing-bones` bakes it anyway. In one game's records, 20 of 190
  rig tries lacked the spine or the spine and both shins. Missing optional bones (neck, chests,
  toes) stay a note in the report.
- `scripts/prop_ready.py` makes a finished prop or vehicle ready for a game engine: the front to
  +Z, its real size from one measure, the pivot at the bottom centre, LODs baked from LOD0 as
  `finish_props.py` bakes them (and compressed like Finish's), and a box or convex-hull collider.
  A record says the size, the LODs and what looks wrong. With `--parts` a vehicle keeps its wheels
  and doors as parts on their pivots and the record says how each moves (a wheel turns, a plug
  door steps out and slides, as the model says); each LOD thins small parts more and gives every
  part a floor by its size, so a long car's 24 small parts no longer starve its body.
- `scripts/pixal3d_generate.py --right --left`: build from four pictures (front, right side, back,
  left side) instead of two, so the sides come from your pictures too and Finish paints them.
- `scripts/make_side_views.py` draws those side pictures for you: the studio's own picture engine
  draws the right side from the front picture, and the left one is its mirror, so both agree on
  how long the subject is. Animals built from front and back alone often come out too short or
  with a second pair of ears or legs; from four views they come out right.
- `pixal3d_generate.py --sides-shape-only`: the side pictures shape the model, but Finish paints
  only from the front and the back. A side drawn by `make_side_views.py` never puts an eye or a
  nose exactly where the front has them, and painting from it gave an animal a second pair of
  eyes; real side photos and a vehicle's sides (doors, lettering) still paint without it.
- `make_side_views.py --four-legged` checks that the legs stand apart in the drawn side. Where the
  front and the hind legs touch in a picture, the generator fuses them into one lump; such a side
  is drawn again with the next seed (up to `--tries`, default 4), and the first one with open
  space under the body is kept. A puppy drawn with its legs bunched (6 % of its height open under
  the body, where clean builds had 21-36 %) built fused legs; the check
  (`image_to_3dlab/leg_check.py`) also measures front and back views.
- `make_side_views.py --draw-left` draws the left side too instead of mirroring the right one (it
  draws the right side of the mirrored front and mirrors that back). A mirror puts a part that sits
  on one side only, such as a tail curled to the right, on both sides, and the build then grows it
  twice: a puppy's thin tail came out as a Y on four seeds.
- `scripts/fx_markers.py` marks where an effect was taken out of a picture. A flame or a glow built
  as geometry looks like a sheet of paper from the side; take it out of the front picture with the
  studio's picture editor, build from that, and this lines the two pictures up, finds where the
  effect sat and writes an empty node there (`fx_flame_1`, with its size), where a game attaches
  its own moving effect. The mesh and textures stay as they are. With `--side` (the right side view
  with and without the effect) each node sits at the depth the side shows, so a mane of flames on the
  back of the neck is marked there and not on the face.
- `scripts/colour_compare.py` says where two models of the same figure differ in colour: both
  drawn from eight sides in their base colour as a game shows them, every patch that changed
  named (which side, how big, darker or lighter, where on the figure), a marked picture with
  `--picture`. A hole check in motion does not see a wrong colour; this caught a bake that put a
  dark, faceted patch on a cape's back, and passed 16 of 20 rebuilt figures untouched (the other
  four only lost dark specks their old bake had). `--ignore-glow` leaves out where the second
  model glows on purpose, for a game model against its source. The comparison can also leave out a
  part changed on purpose (`leave_out`: the pixels whose surface lies there, in either model), so a
  step that swaps hands or a head is checked for a change anywhere else.
- `game_ready.py` checks its own result by colour: the finished figure against the model its colour
  came from (`--colour-from`, else the source), from eight sides, where it glows on purpose left
  out. A patch that differs is a bake fault: it is named in the report and its problems, and marked
  in `<output>.colour.png`. The readability curve the figure got (`--readability`) is put onto the
  source first, so a figure lightened on purpose is no fault (without it 5 of 21 figures were
  flagged for their faces and plates). On a knight it named the dark patch a folded atlas had baked
  onto the cape's back (three views), and nothing on the fixed build or on 21 rebuilt figures.
  `--no-colour-check` skips it.
- `game_ready.py --drop-hidden` checks its drop in motion and repairs it: the figure before and after
  the drop is posed in a run, a dodge, a fall and a reach (other moves than the drop's own veto) and
  looked at from twelve sides by rays; where a ray first meets a dropped face and, without it, nothing
  close behind, the figure would show a hole, and that face is put back. The report says how many
  pixels of holes were found, how many faces went back and what is left; the worst view is marked in
  `<output>.pose.png` (`--no-pose-check` skips it). A separate check of this kind found the holes a
  looser drop rule had opened that the colour check could not see; on a knight in white fur it found
  50 small hole pixels in 27 of 48 views and put 35 faces back, leaving none, for about 30 s more.
- `game_ready.py --feet-from <Finish run>` fixes a sole the generator made up below the pictures'
  feet: the outline check finds the parts below the outline that start on the floor; one reaching
  4 % of the height or more (a second, larger shoe glued under the real one) is cut off, the cut
  closed with a flat sole and the inner wall's second cap left out; a lower one (a heel too high)
  is pressed flat to 2.5 cm, which keeps the shoe's length. The bones go with it, the figure stands
  on its new soles at its height, the colour model and the colour check get the same feet, and the
  report says what was done (`--feet cut|squash|off` decides by hand). Five figures fixed by hand in
  Blender set the numbers (cut at 6-7 %, pressed at 3.5 %).
- `game_ready.py` finds the Finish run for the feet by itself: without `--feet-from` it reads the
  rigged model's provenance record and takes the Finish run it came from, so a figure rigged in the
  studio needs no folder named (`--feet off` leaves the feet alone). On ten figures it found the
  run given by hand eight times, once an earlier Finish of the same model, and once it caught that
  the hand had named another try.
- `game_ready.py --feet auto` checks its cut: where the made-up shoe was longer than the real boot,
  a cut leaves flat blades of it lying in front of the toe. After the cut it looks straight up from
  each new sole near the feet; a sole with another surface a few millimetres above it is such a
  blade, and when they reach well past the boot those blades are cleared and the toe is closed,
  so the boot keeps its own length, and the report says so. On four figures with platform shoes
  two cuts were clean and two left blades. A blade is thinner than 0.35 % of the height (6.5 mm on a
  1.85 m figure): a real toe left by the cut is 1-1.5 cm thick and thins only at its rim, so it stays
  (a first rule at 1.5 % took a gunslinger's whole toe for a blade).
- `game_ready.py --glow-not-on-hands` keeps the glow off the hands and fingers (glowing hands read
  as too big at a game's camera), as `--glow-not-on-head` does for the head.
- **Outline check** (`scripts/outline_check.py`): lays a model over the pictures it was made from, with the generator's own cameras, and says which parts stick out past the figure's outline, how far, which way and where on the model; it can mark them in red over the pictures. Such a part is the generator's guess: a tail built longer than the picture, a second sole glued under a boot. It only reports. Works on a Finish run folder, on a Pixal3D model with its saved pictures, or on any model with `--views`.

### Fixed
- `prop_ready.py --collider hull` builds the hull on Blender 5.2 again: a vertex that was both inside
  the hull and unused was handed to the delete twice, and Blender 5.2 refused (every tree of a prop
  sheet failed to place).
- `game_ready.py --colour-from` never takes paint from the back of a surface. Its rays start
  `--transfer-cage` outside the figure and look inward, and round a neck standing in a high collar
  they started behind the collar's inside: the first surface they met faced the other way, so a
  wizard's neck wore the collar's dark as a zigzag under the chin and tufts at the collar's edges
  (4 % of his atlas met a surface facing away, most under a hat's brim and round the neck). Each
  texel now takes the longest of three cages (the whole, 35 % and 10 % of it) whose ray met a
  surface facing it, both normals baked in the figure's own space; a texel no cage reaches that way
  keeps its own paint (0.2 % on that figure), and the normal map stays flat where the full cage met
  a surface facing away. The report counts it (`colour_transfer_guard`).
- `game_ready.py --colour-from` takes no paint from another layer standing off the surface. A collar
  flap 8-11 mm off a wizard's jaw, facing the same way, lay inside the full cage, so the long rays met
  it first and drew dark strokes along the jaw. Another layer is told by where the rays met it, not
  by its paint: each cage also bakes where its ray met the colour model, and a long ray that met a
  surface more than 5 mm farther out than the shortest cage that met one facing the texel met
  another layer (all the cages' rays of a texel run down one line). Of the two layers the texel
  takes the one whose paint lies nearer the mesh's own. Judged by paint alone, a flap 2.5-2.9 cm
  off a new jaw left a dark blot at the jaw's corner (the mesh's own paint comes with `--mesh-from`
  from a second model tinted to its own tone on purpose) or, judged against the colour model's
  paint, a dark notch on the neck below it, whose own paint is dark there too. A strap lying a few
  millimetres on a robe keeps its paint; a hair spike the thinning sank keeps the long ray's paint,
  since the shorter cages start inside it and meet no surface facing it, or meet a scalp whose
  paint lies farther from the mesh's own. The report counts it (`colour_transfer_guard.other_layer`).
- `game_ready.py --drop-hidden` never opens an edge a camera sees. Where two surfaces cross (hair going up
  into a hat's brim), each lost its part inside the other, and the thinned mesh's wide triangles left two
  jagged rims with slits between them that showed the hat's inside from below: ten such edges on a wizard's
  game figure, holes in a viewer that hides back faces. Before the drop, every edge it would open is asked
  with rays from its middle; where one reaches the outside, the face on it stays, and the edges that opens
  are asked again. The report counts them (`kept_for_seen_rims`).
- `game_ready.py --normal-from` shades a dense model that came without vertex normals smooth before
  baking from it: a glTF without normals is flat by the spec, so a refiner's million small triangles
  put their facets into the normal map as noise (skin read as dirty on a knight).
- `game_ready.py --glow` no longer glows on paint in the glow's own hue: a figure with dark crimson
  plates and a few bright red lines glowed, and was painted over in the glow colour, on every thin
  plate edge, a blotchy bright red. When most of a glow hue's thin lines are clearly darker than
  its brightest ones, only the bright group glows now (the report's `glow_split` says so); a hue
  that is mostly bright lines is left as it was.
- `game_ready.py --glow-max-width` judges a line's width in centimetres, not in texels: a face
  grown into the atlas packed a figure's body twice as dense, its light blue jacket lines grew too
  wide to count as lines, and the check above flipped and lit the whole jacket. The width now
  follows the body's own texel density (the report's `body_texels_per_cm`), so the same figure
  gives the same glow however the atlas is packed; on 22 glowing figures every glow colour keeps
  the decision it had.
- `game_ready.py`'s atlas paints no texel twice: Smart UV Project at its wide angle folded some
  islands onto themselves, and the bake wrote hidden faces from inside over seen ones (a dark,
  faceted patch on a cape's back, after a finer thinning). Only the faces that overlap are now
  unwrapped again, at the same texels per square metre as the rest, so the compact islands stay;
  on that figure 1.3 % of the texels were painted twice before and none after, at 5.0 texels per
  cm (4.85 in the last build). The report says how many faces still overlap.
- `game_ready.py --drop-hidden` also drops the inner wall that pokes out past the outer surface
  after the thinning. Such a piece lies a millimetre or two over the surface and faces it: a game
  never draws it (its back faces the camera), but the sky-light bake took it for a roof and baked
  small dark triangles into the surface under it (a cape's hem, the legs). It is found by rays: seen
  from behind, its front facing another face's front close by, and its front seen from no direction
  at all, in the A-pose and in every pose the hidden wall is checked in; then it goes with the hidden
  wall. (A looser first version, which let a face go when it was seen only flatter than 66 degrees,
  opened holes at the edge of a figure's hair and at the joints of six of 21 figures.) The report
  counts it per try (`poking_out`, `poking_kept_for_poses`).
- `game_ready.py`'s sky-light bake looks through a piece lying over the surface and facing it, with the
  sky behind it: a game culling back faces never draws such a piece from outside, so the light reaches
  the surface under it. Pieces a camera sees at a grazing angle stay in the mesh (dropping them opened
  holes) and kept baking flat grey triangles into a knight's white fur; now only the shadow and bounce
  rays pass through them (163 of 13,912 faces there), their own texels are baked as before, and the
  grey patches are gone but for one or two small ones.
- `game_ready.py`'s report measures the atlas honestly: texels per centimetre of surface, the share
  of the atlas covered and the share painted twice, instead of a summed UV area, which counted a
  folded island twice (a knight's atlas looked 68 % used while 1.2 % of its texels were painted
  twice).

## [0.6.0] - 2026-11-18

### Added
- **Add-ons: "Partly run-checked"**: when only some of an add-on's tools could be test-run (the others need a picture or
  model file), the studio, command line, install plan and agent tools say so and name the tools that were not run.
- **Add-ons: "Not run-checked"**: a Listed add-on we could not test-run on a clean machine now says so in the studio, the
  command line, the install plan and the agent tools; one that passed the test run says "and a test run".
- **Add-ons (core + CLI)**: install and run someone else's repo with an `addon.json` via
  `./lab addon list|add|remove|run`. Listed add-ons are pinned to an exact commit, verified
  on clone, and run with `HF_HUB_OFFLINE=1`. The core writes the `.provenance.json` sidecar.
- **Add-ons studio UI**: a dedicated Add-ons page linked from Setup lists reviewed add-ons
  (installed first) with author, summary, links, star rating, Install/Remove and inline tool
  cards. The Library labels models "made with <add-on>" from their provenance sidecar.
- **Add-ons for agents**: `list_addons`, `install_addon` and `run_addon` MCP tools call the
  same studio API as the UI; `install_addon` asks before installing, and `run_addon` returns
  a run id to poll with `run_status`.
- **Add-on pictures**: an add-on's card in the studio shows a picture of what it makes, and `list_addons` gives agents the link.
- **`--unlisted`**: the way to install an add-on that is not on the list (it is marked Unknown). `--unreviewed` still works.
- **Verified, Listed or Unknown**: every add-on now carries one of three labels, the same words in the studio, the command line, the agent tools and the install plan, and in the licence record of what it makes. The old yes/no "reviewed" flag is gone.
- **Cloud or on this machine**: every add-on says whether it runs on your machine or uses the cloud. The studio shows a badge, and the install plan says plainly when your models would be sent off this machine.
- **Add-ons author guide** at `docs/add-ons.md`: how to write an `addon.json`, what v1
  add-ons can do, how to test locally, and the rules for being listed.

### Fixed
- **Add-ons on Linux**: an add-on whose run command names its script by a bare file name (`-P crate.py`) now finds it, so the list's test run can run it.
- **Add-ons docs**: "Getting listed" now describes the submit page, not a pull request on the list repo (those are closed).
- Installing an unreviewed add-on no longer fails when its repo name differs from its id.
- An add-on you installed without review is no longer shown as reviewed just because a listed add-on has the same name.
- A model made by an add-on now keeps the licence of the model that went into it, including restrictions such as "not licensed in the EU, UK or South Korea". A model with no licence record counts as unverified. The record also holds a fingerprint of the result file.
- Prop finishing writes file paths with forward slashes on every system, so its manifest reads the same on Windows.

## [0.5.11] - 2026-11-17

### Added
- **Export for Roblox**: a button under a model's stats (and `export_roblox` for agents, and
  `scripts/export_roblox.py`) makes a copy Roblox Studio imports at the right size, with PNG
  pictures and the four surface pictures loose for a SurfaceAppearance. It checks the model
  against Roblox's limits (20,000 triangles per mesh, 4,000 for a wearable item) and says
  plainly what won't fit. Rigged characters keep their skeleton but stand still: Studio
  plays our moves wrongly, so they are left out for now.
- Rig: a **Bone names** choice. **Unity Humanoid** gives the body bones Unity's names (Hips,
  Spine, ... LeftToes) and keeps at most four weights a vertex, so Unity maps the avatar on its
  own; hair, capes and gear keep their names under the nearest body bone. Also for agents
  (`advanced={"bone_names": "unity"}`), and `scripts/name_bones.py` does it for a model rigged
  before. The names live in `image_to_3dlab/bone_names.py`, one table per engine (#237).

### Fixed
- The Windows installer's anonymous started / stopped / finished count reaches the site.
  Its message was split apart on the way to curl, so the site turned every one away.
- Stable Fast 3D's setup says its real size (about 5.5 GB with the CLIP model), and on AMD a
  Hugging Face refusal says to sign in and accept the terms, not just that setup stopped.
- Stable Fast 3D models are marked as facing front, so a prop sheet made with it splits in
  the right order.
- Choosing Unity bone names can no longer turn a finished rig into a failed one.
- A rig asked for Unity bone names whose skeleton is not a humanoid keeps its numbered names,
  and its record now says so (and why) instead of claiming Unity names.
- Rig runs on RTX 40 cards again. The new card check refused them, because the torch we
  install carries code for sm_86 and sm_90 but not sm_89; code for an earlier card of the
  same family runs on a later one, so it now counts.
- Picking an option in Create no longer leaves an error in the browser console, and the panel
  puts its scroll position back itself instead of relying on the browser to keep it.
- Dropping the surface maps for a phone now makes the file smaller, as promised. The colour
  picture came out with an unused see-through layer, which kept it as a large PNG: a light
  chest was 1.7 MB with them dropped against 1.5 MB with them kept.
- Setting up Stable Fast 3D or TRELLIS.2 says what actually stopped it. A Mac without libomp
  was told to sign in to Hugging Face, because those setups mention that their model is gated
  before they begin; it now shows the line that says to install libomp.
- Hunyuan3D-MLX (Xiong) builds models again from Create. The run stopped at once and showed
  "Working…" for good, with Cancel unable to stop it. A run that cannot start now says why.
- Wave, Jog, Jab, Sit down, Fighting stance, Punch combo, Strafe left and the "take B" moves
  show in the Library again. They were made and saved, then hidden as spare takes of
  another move, so a character looked as if the move had never been added.
- Stable Fast 3D models face the front, like every other engine's. They came out turned the
  other way round: a prop showed its back as its front in the studio, and in a game engine
  each SF3D file faced away from the ones Pixal3D and Hunyuan made.
- Stable Fast 3D makes models on a Mac again. Setup now also fetches the CLIP model SF3D uses
  to guess materials (605 MB, MIT), which it showed as ready without and then failed on its
  first run; and its texture baker no longer crashes under current PyTorch
  (`scripts/patch_sf3d_mps_queue.py`, applied by setup, which rebuilds an older install).

## [0.5.10] - 2026-11-13

### Added
- The installer counts one anonymous **started / stopped / finished** event (no id, no
  address) so a machine it turns away, like an old graphics card, is not invisible.
- Usage counts now also say which graphics card was used (a product name, never an
  identifier), which of a short list of choices were picked (Hero, 512 px, surface maps off,
  skins, cleanup mode...), and why jobs failed, as one of a fixed list of kinds (card too old,
  missing package, out of memory, download, crash, other). The error text itself never leaves
  the machine.
- The usage statement is one sentence, in the same words, in the first-start notice, on the
  About page, in the README and in both installers: "We collect anonymous data to make
  AssetFurnace better: which steps you run, whether they work, and what computer you use.
  Never your pictures, prompts, files or anything private. Turn it off any time on the About
  page. See exactly what's sent."
- Finish offers Height (m), with 1.8 m for characters and optional sizing for props.
  Models are centred on the floor before rigging.
- Finish's Advanced panel (and the agent tools) can pick how a Pixal3D model is cut down to
  its face count: Fast, Rebuild (keeps thin parts from tearing), or Auto.
- A single prop can stand upright at Finish: it straightens a prop that leans because the
  picture was taken from above. On by default for props; turn it off if it is meant to lean.
- Finish has a **game budget**: pick 512, 1024, 2048 or 4096 px and the model's colour and
  normal maps are that size instead of 2048, with metal-roughness capped at 1024 so the default
  file does not grow. **Surface maps: Keep / Drop** drops the normal and metal-roughness maps
  for a flat, matte model and smaller files, which is what a phone budget wants. Agents get both
  as `texture_size` and `surface_maps`, and a skin finishes with its model's own choice.

### Changed
- The agent guide covers Windows: connect Claude Code and other agents with `lab.cmd`
  (tested on Windows 11), where it said Windows was not tested yet.
- The prompt guide now suggests eye-level pictures or prop sheets for upright props.

### Fixed
- Rig works again on new installs. A library it uses (diffusers 0.43, out 12 Nov) broke
  it at start-up; setup now holds it at the last good version, and an install that already
  has the broken one is fixed the next time you rig.
- Rig says what is wrong when the graphics card is older than it supports, instead of dying on
  a CUDA `no kernel image` traceback: "Your graphics card (NVIDIA Quadro P5000) is older than
  Rig supports: it needs an NVIDIA RTX 20-series or newer." The sentence reaches the studio and
  Report a bug, and Setup refuses such a card before downloading anything.
- Finish below 10,000 faces keeps thin parts whole again: it now uses the classic clean-up
  there, since Pixal3D's own tore lattices, dropped small parts and left holes at small game
  budgets.
- Report a bug names an NVIDIA graphics card on Windows too, not just "Windows · AMD64".
- The Pixal3D **Finish** works on Windows from the NVIDIA download again. Its clean-up tool
  read the saved dump's header in an order Visual Studio gets backwards, then exited without
  a word, so every Windows Finish quietly fell back to the classic route. The new download
  fixes it, and Setup & Status swaps an older one for you. (Diagnosed by Ahnyth in #192.)
- Walks, jogs, sneaks and strafes loop smoothly again: 0.5.9 could drop a frame where they
  repeat, which left a small hitch.
- Crouch sneak no longer floats above the floor. A move whose feet never reach the floor is
  lowered until they do; jumps keep their height.

## [0.5.9] - 2026-11-10

### Added
- Pull requests run the file checks, then the test suite; a failed run leaves one note listing
  the failed checks, removed again by a green run. Commit checks are available locally with pre-commit.
- A line-coverage report for the package and the viewer: `uv run pytest -q --cov-config=pyproject.toml --cov --cov-report=html`. It writes `htmlcov/` and leaves `scripts/` out.
- An **In place** switch on the Animate tab, one answer per move: loops (walk, jog, sneak, strafe,
  idle) play on the spot by default, one-offs (jump, roll, kicks) keep their travel, and either can
  be flipped for the move you are making. Agents get the same choice.
- New moves: **Sprint**, **Crouch sneak**, **Zombie walk**, **Robot dance**, a **One-two** punch combo,
  a second death, **Death 2** (knocked to the knees, then down), and **Strafe right** (the mirror of
  Strafe left).
- Two new idles replace the old ones: **Idle (subtle)** breathes and looks left and right, **Idle
  (restless)** does the same with more life. Both play their whole clip instead of a cut-down loop.

### Changed
- The development commands in the README use `uv run pytest`.
- `uv run pytest` finds the package without `PYTHONPATH=.`. `pytest.ini` sets `pythonpath = .`.
- Move names read like what they do: Jog (was Run take B), Sneaky walk, Hook and Jab for the two
  punches, and Walk (female) for the female walk. Old names still work for saved plans and agents.
- Hook and Jab play at 1.3x speed by default, so they land with some snap.

### Removed
- Moves that did not read well: Roundhouse kick, Flying kick, Kata, Sword swing (it comes back once
  characters can hold a sword), the second takes of Walk, Jump, Roll, Hit react, Cheer, Wave, Sit down,
  Dance and Kick, and the first takes of Run, Strafe left, Fighting stance and Punch combo.

### Fixed
- A failed check on a pull request from a fork still leaves a note. GitHub leaves the pull request list empty on those runs, so the note is found from the branch instead.
- Animated characters keep their feet on the floor, and repeating moves (walk, run, idle, sneak,
  strafe) no longer jump when they restart.
- A move that keeps its whole clip has its seam blended, so the restless idle no longer jumps
  when it repeats.
- A planted foot keeps the sole angle it was built with instead of copying the preset
  skeleton's: the toe is levelled at the ball, so no toe tips up while the foot is down.
- A Hero-finished head no longer grows a second set of ears. The body's old head, kept as a
  liner under the new hair, carried more volume than the new head and poked out beside it; the
  liner is now tucked inside the new head, above the neck only, and faces with no new head
  behind them are dropped.

## [0.5.8] - 2026-11-08

### Added
- Every 3D file now says it was made with AssetFurnace, with the app version, in its own metadata.
  The licence record that travels with each file says the same, separately from the model's licence.
- Pixal3D runs leave their licence record as `<run>.provenance.json`, the name every other route
  uses. Runs made before this keep working, and their old `.json` record is still read.
- The viewer has a switcher for every model an asset has (3D model, Finished, Rigged), so
  looking at the raw model is no longer a one-way trip back through the Library.
- Library rows for a model with no picture show a thumbnail rendered from the model itself,
  once and in the background, and kept for next time.

### Changed
- The lab is a uv project on Python 3.11. `pyproject.toml` and `uv.lock` replace the root
  `requirements.txt`, `requirements-dev.txt` and `requirements.lock`. Installers still
  use uv; they do not require mise.

### Fixed
- The one-line installers work again on 0.5.7 and older releases. They had moved to `uv.lock`
  before any release shipped one, so installs and updates stopped with "No `pyproject.toml` found".
- Pixal3D and TRELLIS.2 models are now marked `commercial-clear`, because the DINOv3 License has
  no commercial limit. Its use bans are still listed in every record. A commercial run manifest
  is no longer refused for these engines, and command-line runs now file them under `commercial`.
- Long bug reports produce bounded GitHub links without hanging; copied text and website drafts retain the full report.
- Setup can remove weights from the active custom models folder while retaining path and shared-weight protections.
- CLI runs keep the primary image ahead of additional views, preserving output naming and provenance.
- Agent-created Finish jobs accept uploaded models without requiring a reference picture.
- Cancellation during job startup reaches the child job and remains cancelled even if that job finishes at the same time.
- Damaged background-remover weights fail with repair instructions instead of downloading replacements without consent.
- Setup readiness lists every model component, including weights sharing one download repository.
- Finished models and kept spot fixes retain source and paint licences through later rigging and export.
- SF3D uses the installed background remover correctly for opaque and noisy-alpha pictures.
- Finish says why Pixal3D's clean-up could not run: it checks the saved dump against the
  size its own header asks for, so a dump that was not fully written names itself instead
  of failing with a bare exit code. A clean-up that exits without printing anything now
  says that too (#192).
- On an AMD card, a missing Python environment stops the install with a message instead of
  installing about 6 GB of NVIDIA wheels the card cannot use.
- Updating no longer removes packages it did not install. The installer adds and updates
  the lock's packages and leaves the rest of the lab's Python environment alone, so a
  backend installed there keeps working.
- Setup scripts say `uv sync` instead of pointing at the requirements files this release
  removed.
- A run that dies before its first step says Stopped. It used to say "Stopped at undefined". When the step is known, the library names it.
- Clicking a Library picture while Create starts from a picture now fills the picture source instead of closing Create.
- Library filter dropdowns now wrap when the sidebar is narrow, so their selected labels and arrows stay readable.
- The Library shows a compact loading state before its search and filters appear, and offers a retry if loading fails.
- Tooltips at the edge of the studio now flip or clamp into the browser window instead of being clipped.
- Picture headings now have their own space above the image, and the picture keeps its caption and zoom controls inside the viewer.
- Clicking a picture at its zoom-in cursor now zooms to 200% toward that spot; dragging still pans without an accidental zoom.
- Picture and empty views no longer show the 3D toolbar or orientation gizmo.
- Drawing a Library picture again keeps its original goal (or its asset category
  for older records), picture size, steps and seed settings; new pictures start
  at 1024×1024 unless you choose another available size.
- Create expands a long description instead of hiding part of it in the text box.
- Changing a Create control keeps the form's scroll position and open advanced sections.
- Create turns pasted prompt line breaks into spaces and keeps ending
  punctuation when it redraws a picture.
- A stale Library refresh can no longer replace newer results after a retry.
- Finish at a low triangle count (5k and below) no longer stops at the detail bake on slim characters.

## [0.5.7] - 2026-11-03

### Changed
- Installing the lighter background remover now removes the older, heavier copy it replaces (224 MB), once
  the new one loads. Runs still on the older copy say where to get the lighter one, and so do agents.

### Fixed
- 3D engines no longer show as "partly downloaded", or get refused when an agent asks for them, on installs
  from before 0.5.5. The background remover you already have counts again.
- Long steps, such as Hero's head build, no longer show as stalled while they are still working.

## [0.5.6] - 2026-11-02

### Added
- **FLUX.2 klein Light**, the same picture model in smaller files: about 5 GB of memory while drawing instead of
  about 9, for machines with 16 GB or less. Setup & Status suggests the one that suits your machine, and you can
  install and pick either; the standard files stay the default where memory allows.

## [0.5.5] - 2026-11-02

### Changed
- Cutting the subject out of a picture uses less than half the memory (about 4 GB instead of 9.5 GB) and is
  faster, with the same result. Same background remover, a leaner file (181 MB). Existing installs keep
  working; Setup & Status offers the new file.
- Setup cards show one clear size per download, and two files from the same place no longer look like one.
- The progress card can be moved and resized, and its log stays on the latest line unless you scroll up.

### Fixed
- Nothing downloads model weights on its own any more. Generate, the command line and the setup scripts say
  which backend, route and size they need, and wait for you to install it. Older Mac TRELLIS installs keep
  working.
- Stopping the studio also stops a picture, an animation, a skin build or a download that was still running.
- Live Blender helpers (turntable, light orbit, normal fix and the bakes) work in their own scene and leave
  the rest of your open file alone.
- Mesh repair no longer treats a texture seam as a hole, and textures with transparency are saved as PNG.
- Every Hunyuan export carries its licence record.
- Every version in the Library has its own id. Finishing a second 3D model again could give two versions the
  same one, so the studio or an agent could pick up the wrong version.

## [0.5.4] - 2026-10-31

### Added
- Fix part of the back: paint over a spot on the back picture, right in the big view, say what goes there, and only that
  spot is drawn again; the rest stays exactly as it was. Agents: `brush_back`.
- Fix part of the picture: the same brush on the front picture, before a 3D model is made from it. The
  fixed picture replaces the old one. Agents: `brush_back(which="front")`.
- Back versions: every back you redraw or brush is kept. See them all under the Picture step, use an
  older one again, or delete the ones you don't want. Agents: `back_versions`.
- Draw the back again: under the Picture step, a new try at the back picture, with an optional
  "what to change". The old back is kept. Agents: `continue_asset(up_to="back", again=True, back_change=...)`.
- Bring your own back view: in Create, drop a back picture next to the front and Pixal3D builds
  from both, with nothing drawn. Agents pass `back_image_path` to `create`.
- FLUX.2 klein 4B as a picture engine, and the default when installed: Apache-2.0, so the pictures
  are yours for any use, and much faster than Qwen-Image. It also draws the back for front + back
  builds, with nothing extra to download. Qwen-Image stays as a choice in Create and for agents.
- Agents can find and run the repo's Blender helpers: a new `blender_helpers` MCP tool lists each one, what it does and how to run it.
- Models folder: on Setup & Status, pick a folder on any drive for downloaded models, handy when the
  system drive is small. Restart the studio to use it; models you already have stay where they are.
- Finish says whether Pixel Match ran: "on (front)", "on (front + back)", "off" or "skipped" with the reason,
  when the step finishes and in the Library.

### Changed
- Front + back no longer needs Qwen-Image: any installed picture engine can draw the back.
  Qwen-Image's own setup now includes the small vision projector its skins and back views need.
- A setup card names each download. The header and each file show the measured size when the bytes are here, and the advertised size when they are not. Two files from the same Qwen repo no longer look like one.
- A setup card names each download. The header and each file show the measured size when the bytes are here, and the advertised size when they are not. Two files from the same Qwen repo no longer look like one.
- The Hunyuan setup card links `docs/hunyuan-mlx-recipes.md` so the recipes open from the card.
- Finish's "Full detail" now says what it is: Pixel Match on the raw model, its own mesh untouched.
- The usage-counts notice is now a small card in the corner instead of a big block of text.
- Runs with a non-default model (e.g. a custom `--sf3d-repo` or a ComfyUI workflow loading a foreign
  checkpoint) must now declare it in a run manifest with `license_policy.allow_unverified: true`; the
  provenance sidecar records such models as unverified instead of labelling them with the backend's
  default licence.

### Fixed
- The progress card can be dragged and resized. Its log stays on the latest line, and a scroll up the log is kept.
- Measuring a flat mesh no longer warns, and a colour pushed past the display range keeps its lightness without a conversion warning.
- The setup docs match the tools. Weight downloads are asked for, BRIA stays unloaded, and a prop sheet's pictures are yours while the meshes carry the Pixal3D and DINOv3 licence.
- The agent starts the studio the same way `./lab` does. On a RunPod pod that listens for the pod's web link and uses a key.
- Stopping the studio also stops a picture, an animation, a skin build, and a weight download. Each of those leaves a process id so the next start can clear one the stop missed.
- Growing a feature mask no longer wraps onto the opposite edge of the texture. Repair no longer treats a texture seam as a hole or drops the texture coordinates. A closed mesh split only along those seams is reported watertight.
- Paint refuses a checkpoint that leaves a tensor out. A 15-step DDIM run steps back by 66. The small paint script is no longer a setup command.
- The old Mac setup scripts hand off to the installers that ask first, and the Hunyuan setup stops when there is nobody to ask.
- Importing a TRELLIS patch no longer edits a tree, and a missing remesh-checkpoint patch fails its check.
- A pod install ref is checked and quoted, and the traffic history is replaced only after the new file is finished.
- Headless Blender savers refuse to overwrite the blend file they were opened with. An action name with a quote stays inside the snippet.
- The Windows updater keeps learned timings and no longer stops because it rewrote its own baseline file.
- The agent refuses to open a skin picture that is not inside the output folder.
- The ComfyUI download writes into the working folder under a new name, so it does not replace a mesh that is already there.
- Hunyuan exports write a licence sidecar beside the mesh. A shape-only file does not claim paint, and two paint runs no longer share one output file.
- `--model 2.1` refuses before downloading when the converter cannot import torch. The default 2.0 download does not need it.
- The Hunyuan shape downloaders ask before they fetch, and a file that came up short is not treated as finished.
- The AMD Hunyuan weight check looks in the models folder you chose. Turning the attention chunk off clears a leftover chunk setting.
- Walk (woman) shows in the move list with the other primary moves.
- Baking stiffness onto a textured mesh keeps its picture and its UVs, and adds the stiffness colours.
- Compressing a texture that still has transparency labels it `image/png`. JPEG cannot store that transparency, so the file was PNG bytes with a JPEG label.
- `audit_model_weights.py --apply` keeps a checkpoint when the matching safetensors file does not hold the tensor bytes. A header that only describes them is not a finished conversion.
- A quality workflow with no reviewed checkpoint is refused, or recorded as unverified when the manifest allows it. It no longer inherits the Tencent licence. Manifests honour `commercial_intent` and `allow_research_only`, can name a `workflow`, and a bad TRELLIS material mode is rejected before generation.
- The Mac TRELLIS patch no longer builds the BRIA background remover. An unpatched tree is refused before the model loads.
- Generate no longer downloads model weights on its own. A route stays not ready until its weights are on disk, and the run cannot reach the hub. On a Mac, TRELLIS.2's Setup button downloads the weights after the port is built (it names the size and waits for yes) instead of fetching them on the first generate.
- The generate commands (`pipeline.py --fast`, TRELLIS, Hunyuan, the input advisor) refuse when the weights are not already on disk. They name the backend, the route and the size, and they do not fetch.
- Live Blender helpers (turntable, wind demo, normal fix, solidify bake, source comparison, staging, normal bake, light orbit, and region split) no longer delete every object in the open file. Comparison renders in its own background Blender. Marker spawn refuses to replace markers unless you pass `--yes`, and then it replaces only the markers. The agent import clears meshes, not rigs.
- Every 3D engine that cuts out pictures now installs the background remover with it, and lists it on
  Setup & Status. If it is ever missing, the run says where to install it.
- Rig picks free network ports for the auto-rigger on every run, so it starts on machines where
  its usual ports are taken or reserved (Windows with Hyper-V or WSL, for one).
- Front + back: the back picture now keeps to what the front shows, the same parts and the same outline,
  whatever the subject: a full character, a bust, a head or an object.
- Fix a spot works on rigged characters: click View on the Finished step and brush away. Before, the brush
  only said "open the finished model", with no way to do it.
- Hero face no longer stops when its head clean-up fails (seen on Windows): the head takes the classic
  clean-up instead and the run carries on.
- Hero face shows why it cannot run on a model (no saved picture, or not made with Pixal3D) instead of
  vanishing, and choosing a Detail level no longer hides the "Finish as a Hero" button.
- Direct Xiong generation (`scripts/hunyuan_mlx_xiong_generate.py`) now writes a `.provenance.json`
  licence sidecar beside the GLB, recording the MIT in-repo port and the Tencent weights licence with
  its EU/UK/Korea territory restriction.
- Weight downloads now require an explicit choice: `hunyuan_mlx/download_weights.py` needs `--yes` or an
  interactive `y`/`yes`; `image_to_3dlab/matte.new_session` and `matte.cut_out` default to
  `allow_download=False` and raise fetch instructions instead of silently downloading rembg weights;
  `hunyuan_mlx/paint/scripts/convert_realesrgan.py` needs `--fetch` to download its default `.pth`.
- The Library keeps the picture you uploaded, on front-only runs too, so "Redo from picture" works. Pictures
  uploaded before this fix, and their back views, now show up as well, named after the file instead of a run code.
- Model-load errors in the studio are shown as plain text, not as HTML markup.
- Provenance records the actual model identity for every generated file and refuses to write a record when
  the model's licence cannot be verified.
- The direct Space stage-3 route never loads the BRIA background-removal model.
- `scripts/audit_model_weights.py` proves a safetensors conversion is readable before it deletes the source
  checkpoint during cleanup.
- The Hunyuan v2-1 converter honours its input and output paths and stops instead of silently retrying an
  unsafe pickle load.
- Finish, Rig, Auto-rig and Props workers are terminated and reaped if their job errors after the worker
  process has started, so the active slot is not released while expensive work keeps running.

### Security
- The studio refuses an upload with an empty or broken size up front, and lets go of uploaded pictures
  once a run ends. A picture too big for the brush is refused before the browser tries to open it.
- The picture engine download is checked against a fingerprint of the file we tested before it is
  unpacked, and the FLUX.2 and Qwen-Image files come from the exact versions we tested and are
  checked the same way.
- Setup names everything it downloads before you say yes: the picture engine with FLUX.2 or
  Qwen-Image, and Qwen's vision projector with Front + back, each with its size and licence.

## [0.5.3] - 2026-10-26

### Added
- **News in the studio.** A News button shows short notes from us: new versions, AssetFurnace Cloud,
  known problems and fixes. It never pops up, and agents hear about unread news too.

### Security
- A studio reachable from a network (a RunPod pod, `--host`, or a tunnel set up with `I3D_ALLOWED_HOSTS`)
  now needs its key: it prints a private link, and only that link gets in. On your own machine nothing
  changes. Tools on the same machine read the key from `output/.studio-token`. Hidden files such as `.env`
  are never served.
- **Re-rigging does not run the uploaded .blend's startup scripts, drivers or Rigify
  finalize script,** whatever Blender's Auto Run preference says, and your add-ons are left
  out.
- **A web page can no longer drive the studio behind your back.** Every write (setup and
  weight removal, the Hugging Face sign-in, jobs, Library changes) now needs the studio's own
  origin and a request header, which a form on another site cannot send. The studio's pages,
  the plan runner, the MCP server and `scripts/pod_smoke_test.py` send one; any other script
  that POSTs to the studio must send `X-AssetFurnace-Request` (any value). A studio on
  127.0.0.1 answers only loopback names, so DNS rebinding cannot read the repository. Behind
  tailscale serve, cloudflared, ngrok or VS Code port forwarding, list the name you open it
  under in `I3D_ALLOWED_HOSTS` (comma-separated host names). A studio bound to another
  address (`--host`, a pod) needs its key instead (above).

### Fixed
- **The Discord link works again for good.** The old invite was set to expire; the README, the studio
  and bug reports now use a permanent one.
- **Setup finds uv right after install.** In a shell that has not picked up `~/.local/bin`
  yet (a fresh WSL one, say), setups stopped with "uv is required" although install.sh had
  just put uv there (#168).
- **A plan no longer skips the move after rigging.** Rig and Finish said "done" a moment before
  recording their file, so a plan could carry on without it (seen on a robot).
- **The studio reads and writes its text files as UTF-8 on every computer.** On Windows
  Python defaults to cp1252, so non-ASCII text such as an em dash or a middle dot read from
  `prompt_recipes.json` and similar files came out garbled.
- **The studio's jobs talk UTF-8 on Windows.** A Chinese prompt or a name outside cp1252 no
  longer breaks a job or the studio reading its progress.
- **On Windows the studio's helpers stop when the studio does,** even when it is ended
  from Task Manager: sd-cli and the other workers no longer keep running and holding GPU
  memory. Background jobs the studio tracks still outlive it, as before.
- **The Windows installer installs the tested package versions** from `requirements.lock`,
  as `install.sh` does, with CUDA PyTorch at the lock's versions. It used
  `requirements.txt`, so each install got whatever PyPI had that day. If that PyTorch build
  cannot be installed, it warns and installs as before: the newest CUDA PyTorch and
  `requirements.txt`.
- **Finish no longer paints texels twice.** Its wide-angle UV projection folded islands onto
  themselves (about 10% of the UV area on two real models); the retopology is now unwrapped
  so almost nothing overlaps (under 0.1%). Islands are now packed 0.002 apart instead of
  0.0002: there are about twice as many, and a gap near zero lets neighbours share texels at
  their edges. On Blender 5.2.0, whose overlap check crashes (fixed in 5.2.1), Finish keeps the
  old projection.

## [0.5.2] - 2026-10-25

### Added
- **`lab` on Windows.** Start the studio with `.\lab`, the same as `./lab` on Mac and Linux.
- **Anonymous usage counts.** Once a day the studio tells us it is in use and how many jobs
  were made, from the studio or an agent. No pictures, prompts or file names. Nothing is sent
  until you have seen the notice (or told your agent yes). Turn it off on the About page, or
  with `I3D_NO_USAGE=1` or `DO_NOT_TRACK=1`.

### Fixed
- **Auto-rig setup works on Windows.** It looked for Python in the wrong folder and stopped
  before installing anything.
- **A failed Finish clean-up shows its real error** in the bug report, not just an exit code.
- **Finish still finishes when Pixal3D's own clean-up crashes** (seen on Windows): it
  switches to the classic clean-up instead of stopping.
- **A failed Hero step shows its real error** in the bug report too, and in the error headline.
- **Hero checks Pixal3D can save its clean-up data before it starts**, and says to Rebuild,
  instead of failing after building the body.
- **Hero and Finish on Windows cope with any folder name**, and with odd characters in a log.
- **Installing TRELLIS.2 on an older Mac through an agent** says macOS is too old, not that
  the Mac is the wrong kind.
- **Cancel on a skin build** works even if clicked just as a step starts.
- **The README says how to stop and restart the studio**, and no longer claims the Windows
  installer starts it.
- **TRELLIS.2 on a Mac older than macOS 26 says so in Setup**, and points to Pixal3D, instead of
  building and then crashing on the first run.

### Security
- **Bug reports hide your user name everywhere.** Errors pasted into the message, and Windows
  paths written as `C:/...` or `C:\\...`, used to keep it.
- **Copy details hides your user name too**, like the bug report does. A user name that
  starts another one (`ada` and `adam`) is no longer cut in half.

## [0.5.1] - 2026-10-22

### Fixed
- **Cancelling a skin build really stops it.** The 3D engine and Blender used to keep running after
  Cancel, so the next job could run out of memory.
- **Hero face runs on Windows**, and tells you at the start, in plain words, when a model can't be
  its body, instead of failing late or keeping a full-size body.
- **Skins on a version changed by Fix a spot** now say to start from the version before the fix,
  instead of quietly bringing the fixed spots back.

## [0.5.0] - 2026-10-22

### Added
- **Fix a spot.** A brush in the 3D view for a finished model. Mark as many spots as you like
  (Fill hole for dark pockets in pupils, brows or beards; Repaint for paint-only scuffs), press
  Patch to preview, flip Before / After with the camera held still, then Keep one new version or
  Discard. Filled holes get an even, curved patch repainted from your picture; size the brush with
  the slider or [ and ].
- **High detail Finish for cleaner faces.** Pick "High" under Finish > Detail (or `finish_detail="high"`
  for agents). Keeps more of the
  model (50,000 faces) and smooths away small bumps where your picture paints, so faces stay clean
  when turned to the side instead of showing scratches, flat planes and ridged eyes.
- **Hero face: a sharper face on the full body.** Choose Face > Hero face when you create a
  character, or press "Finish as a Hero" (or "Make a Hero version") on a character you already
  have; agents use `finish_detail="hero"`. The body is finished as usual, then the head is built
  again from a close, upscaled crop of your picture and joined on: real eyelids instead of goggle
  eyes, and long hair stays solid. It takes longer than a normal Finish and needs a model made
  from a picture with Pixal3D, plus the Hero face upscaler (67 MB, in Setup). The body and head
  keep separate textures, so a new skin can later replace the body's without touching the face.
  Also on the command line: `scripts/hero_route.py picture.png [--back back.png]`.
- **Hero face can keep the body's own collar** (command line, for now). With
  `scripts/hero_route.py ... --cut-at neck`, a character whose collar sits round the neck (armour,
  high coats) keeps its clean collar from the body instead of the new head's scuffed one, and the
  new face stays whole down to the chin. `--cut-at` also takes a height. Off by default.
- **A step-by-step guide.** How to use, Create's Tips for best results and About now link the full
  guide on assetfurnace.com: one picture to a finished, animated character, with what to do when
  something looks off. Agents are pointed to it too.
- **The new Pixal3D Finish on NVIDIA**, plus the faster 8-step generation Mac already had.
  Pixal3D on NVIDIA now installs our own build, made for every card from the 20 series to
  the 50 series. Already set up? The Setup page offers a Rebuild that fetches it (about
  900 MB, a minute or two; your models stay).
- **Runs from the Steps panel survive a reload.** Making a 3D model, Finish, Rig or a move from the
  Steps panel now shows its progress in the middle like a Create run, and a reloaded or reopened
  studio picks it back up instead of losing sight of it.
- **Skins: new paint on the same model.** On any finished Pixal3D model, say what to change
  ("make the skirt gold"). You see the new front picture next to the original and approve it or
  ask again with a correction, then the same for the back. Only then is the model repainted and
  finished, in a few minutes, with the same mesh, so its rig and moves still fit. Pick a skin
  under the model to view or download it. Agents can do the same through the MCP. Models made
  before this update can't take skins; make them again from the same picture.
- **Paste a picture into Create.** With "A picture" chosen, press Ctrl+V to use an image from
  your clipboard (a screenshot, or "Copy image" from a browser) instead of saving it to a file
  first. Text pastes are left alone. Create now shows the picture you chose, pasted, dropped or
  picked, above its name, and gives small files in KB instead of "0.0 MB".

### Changed
- **Pictures are about twice as fast on a Mac** (about 2 minutes instead of 4), back views too.
  The picture engine moves to a newer stable-diffusion.cpp whose last step takes 10 seconds
  instead of over 2 minutes. Same model, same quality. Every machine now gets this tested
  engine release; existing installs update it with
  `python scripts/bootstrap_qwen_image.py --build-only` (the engine only; the weights stay).

### Fixed
- Pictures on NVIDIA Linux servers and containers now use the GPU without a hand fix.
- **Hunyuan3D-MLX (Xiong) makes 3D models again.** Picking it answered "unknown backend
  'hunyuan_xiong'" even when it was installed. Thanks to @dennich for the report and the fix idea.
- **Agents no longer finish the wrong version by accident.** After making a new 3D model of a
  character, asking an agent to Finish it by the character's first id finished the old model.
  `continue_asset` now says which version and file it starts from, and warns when a newer
  version exists.
- **Faces no longer look carved under a side light.** Finished realistic faces could show ridged
  "goggle" eyes and a lumpy mouth in Blender or a game engine (the studio's soft light hid it).
  Finish now keeps the face as painted where it was matched to your picture, and still keeps the
  surface detail on armour, cloth and everything else.
- **Mac installs get the tested Pixal3D.** New Mac installs used to build upstream's newest code,
  which nothing here had been tested on. They now build the exact version every feature was tested on.
- **No Blender? You're told at the start, in plain words.** Without Blender, Finish used to fail
  after the picture and 3D model had run, saying "Blender stopped with an error" and pointing at a
  log that didn't exist. Create and Finish now check first, say how to install Blender, and offer
  to stop after the 3D model instead. The Finish step says Blender is missing before you click,
  and Setup lists a missing Blender first instead of below every engine.
- **The new Pixal3D Finish no longer stops on some models.** Its safety check mistook Pixal3D's
  normal smoothing of spiky tips (a gnoll's mane) for a model turned the wrong way round, and the
  Finish failed. The check now asks which way round fits best, and if it still objects, Finish
  carries on with the classic route instead of failing.
- **One big job at a time, whoever starts it.** Making a picture, a 3D model, a Finish, a prop
  sheet, a rig or a move now waits for any other of these to end, whether it came from the
  studio, an agent or a second tab. Two at once could run the machine out of memory.

## [0.4.6] - 2026-10-18

### Added
- **Cleaner game models from Pixal3D.** Finish gives Pixal3D models far cleaner game-ready
  versions, with no holes or blotches, in about 30 seconds. Applies to models made from this
  version on. Macs first: existing Mac installs run `python scripts/bootstrap_pixal3d.py --rebuild`
  once. NVIDIA installs keep the previous Finish for now; the new one follows in the next release.
- **Report a bug**, in the studio's top bar and on any failed run. It fills in the version,
  your machine and the error (your home folder shown as `~`, your prompt only if you tick
  the box), and you read all of it before sending. Send it through assetfurnace.com (sign in
  with your email), as a GitHub issue, or copy it to paste in #bugs on our Discord. Nothing
  leaves your computer until you send it. Agents can draft one with the `report_bug` tool.
- **Model stats in the studio:** triangles, vertices, texture sizes, bones, moves and file
  size, under the Steps panel for whichever version you are viewing. GLB files store
  triangles only, so there is no quad count.
- **Show in folder** and **Copy path** buttons beside Download GLB. Show in folder only
  appears when the studio is open on the computer running it.
- Agents get the same through two new MCP tools, `model_info` and `show_in_folder`.
- **TRELLIS.2, Hunyuan3D-2.1 and Stable Fast 3D on AMD** (Linux, ROCm), building on the AMD
  support [@dlm21](https://github.com/dlm21) brought in 0.4.1 (#92). That release ran Pixal3D,
  Generate Image and Auto-rig on an AMD card and said these three needed NVIDIA-only parts;
  they now build for the card with HIP and are set up from the AMD tab like the rest. Each
  has its own folder and venv, so a machine with both kinds of card keeps both installs.
  Setup names every download and its size before it starts.
  - **TRELLIS.2 (AMD):** Microsoft's own checkout and the same weights as NVIDIA. Attention
    runs on AuleAttention, because flash-attn has no ROCm build. Setup tests torch on the
    card before compiling anything, and on a ROCm newer than PyTorch's index (10.x, such as
    Strix Halo) it tries AMD's index and PyTorch's newest ROCm build and keeps the one that
    runs. Tested on an RX 7900 XTX (a model in about 4 minutes) and a Strix Halo (about 22).
  - **Hunyuan3D-2.1 (AMD):** Tencent's own shape and PBR paint. Paint settings are fitted
    to free GPU memory, read through torch so a shared-memory chip (an APU) is measured
    right. Textures are capped at 256 px: at 512 px this card returns an all-black texture
    with no error, and the cause is not pinned down yet. A run that bakes a black texture
    stops rather than saving it. A run with weights missing stops and says how to fetch
    them, instead of letting upstream download 8-15 GB. Tested on an RX 7900 XTX.
  - **Stable Fast 3D (AMD):** in a venv of its own, so its old pins cannot reach the viewer,
    with the texture baker's GPU kernels compiled for the card (under ROCm, upstream quietly
    built a CPU-only one). It cuts pictures out with BiRefNet-lite like the other routes, and
    Generate waits until its weights are downloaded. Tested on an RX 7900 XTX.
- `I2L_TRELLIS_MODEL_PATH` points TRELLIS.2 at a local folder of weights instead of
  downloading them. A tree under `vendor/trellis-cuda/models` or `vendor/trellis-rocm/models`
  is found too, by both routes, and Setup counts it instead of offering to download it again.

### Fixed
- **Auto-rig setup no longer fails on Windows without admin rights.** Where a symlink is
  refused, the model files are hard-linked to the download cache instead (no extra disk),
  or copied if the cache is on another drive. Thanks to the Windows user who reported it.
- **TRELLIS.2 on NVIDIA keeps your own `PYTORCH_CUDA_ALLOC_CONF`** if you set one. The AMD
  merge had started overriding it.
- **TRELLIS.2 on AMD installs AuleAttention 0.5.0**, the version it was tested with, instead
  of whatever is newest on PyPI.
- **Pixal3D installs on Macs still pointed at the Command Line Tools.** The Mac build could
  not see the Metal compiler inside Xcode and stopped, even with the Metal toolchain
  installed. It now finds your Xcode on its own. If Metal really is missing, the message
  gives the exact Terminal commands, or tells you to install Xcode if you don't have it.
- **An AMD install gets the ROCm build of PyTorch.** The installer handed every AMD card
  PyPI's CUDA torch, plus about 6 GB of NVIDIA wheels it cannot load. A ROCm too old for
  any ROCm build gets the CPU build until it is updated, rather than no PyTorch at all.
- **Generate Image on AMD uses the card.** Its ROCm build needs ROCm's own libraries, which
  are now put on its path; a run that still falls back to the CPU is caught and explained,
  pointing at `rocminfo` rather than `nvidia-smi`.
- **Pixal3D on AMD** can fetch its weights (`--weights-only`, `--multiview`) without hipcc
  installed. Only compiling needs it.
- **Auto-rig on AMD** names its route and where torch comes from before asking, and tests
  torch on the card before installing the rest.
- **Setup & Status:**
  - The Rebuild button is back. It vanished when the page grew one tab per machine.
  - A finished setup says *Installed*, *Setup failed* or *Setup cancelled*, in green, amber
    or grey, instead of "Downloading" beside a full bar.
  - TRELLIS.2's download on NVIDIA shows bytes arriving, not only minutes elapsed.
  - A failed compile is no longer blamed on Hugging Face sign-in.
  - A route that lost its venv or build marker names the missing file instead of only
    offering Set up again.
- The macOS TRELLIS.2 bootstrap refuses a machine that is not a Mac before fetching anything,
  and names the right bootstrap.
- The background-remover setup, run without `--yes` and without a terminal, says so instead
  of crashing.

### Changed
- Setup & Status no longer says AMD support is coming, and the How-to page says the lab runs
  on NVIDIA and AMD as well as Apple Silicon.

## [0.4.5] - 2026-10-17

### Added
- **Use AssetFurnace from your agent.** `./lab mcp` is an MCP server for Claude Code, Codex,
  Kimi and others: make pictures, models and animated characters, check on a run, give a
  character another move, and install engines (only after you say yes). Setup for each agent:
  `docs/agents.md`, including how to let your agent install AssetFurnace itself. `./lab mcp
  --http` serves the same tools at a local web address.
- **Previews your agent can see:** any asset as one picture from the front, three-quarter,
  side and back, or four moments of one of its moves, so the agent can check its work and
  show you.
- **Full detail Finish.** A new Detail choice keeps every triangle of the 3D model (often near a
  million) and paints it with Pixel Match: the sharpest look we make, in under a minute. For
  renders and stills; it is too heavy for games, so rig a lighter version. Agents get it too
  (`finish_detail="full"`), along with every other Finish detail level and Pixel Match on or off.
- **Edge fade switch** for Pixel Match (Finish > Advanced, on by default). Pixel Match fades
  the picture out where one part sits in front of another; on detailed models that can leave
  coloured specks in hair and dark smudges over small eyes. Untick it and Finish again. Agents
  pass `advanced={"edge_fade": false}`.
- **Nudge switch** for Pixel Match (Finish > Advanced, on by default). Pixel Match first fits
  your picture onto the model; on some models, often with a turned head, that slides a face off
  its features and paints an eye twice. Untick it and Finish again. Agents pass `advanced={"nudge": false}`.
- **View the raw 3D model** after Finish, Rig and Animate: the 3D model and Finish steps get a
  **View** button beside Download, and **Show latest** goes back.
- **Every studio knob reaches agents.** `options` lists them all, with what each does, its
  default and when to try it; `create` and `continue_asset` take the Advanced ones as
  `advanced` (Pixel Match edge fade and nudge, texture size, rig the raw model, move speed,
  arms away from the body, keep everything). A test fails if a studio control has no twin.
- Agents can list **every version** of a character with `list_versions`: its 3D models,
  Finishes and rigs, each with its files. Library rows say which family and version they are.
- Agents can make a finished step **again as a new version** (another 3D model, another Finish,
  a re-rig) with `continue_asset(..., again=True)`.
- **Open in the studio from a link:** `studio.html#asset=<id>` opens that asset, which is how
  an agent hands you something to spin round and play.

## [0.4.4] - 2026-10-14

### Added
- **Delete** a version from the studio. It says what goes ("its rig and moves") and how much space
  it frees, and asks first. Only what belongs to that version alone is removed; the picture and
  model it shares with other versions stay, and the original stays while later versions exist.
- The Library can be **filtered** by step, engine and Main, and **sorted** by newest or name.
- **Versions** in the studio. Run any finished step again from the Steps panel and the result is
  a new version of the same character, never a replacement: **Draw another picture** (opens
  Create with the same description), **Make another 3D model**, **Redo Finish**, and **Re-rig**
  (with a choice of the finished or the raw model, which is also how to skip Finish). The Library
  shows one row per character with a "3 versions" line that opens to v1, v2, v3, and the studio
  opens the version you just made. A **Main** button marks the version to use.
- Merged pull requests post to **Discord** as cards, like releases: title, author and the start
  of the description (`scripts/discord_pr_card.py`). Opening, reopening and closing without
  merging stay quiet.
- **Front + back** in Create: for a character or a prop, Qwen draws the back of your picture,
  Pixal3D builds the shape from both, and Pixel Match paints from both, so the sides and back
  match your picture instead of being guessed. On by default when its downloads are present
  (Pixal3D's multi-view weights, 5.9 GB, and Qwen's vision projector, 0.75 GB); Advanced has
  the switch, and says what to fetch when they are missing. Scripts: `make_back_view.py`,
  `pixal3d_generate.py --back`, `bootstrap_pixal3d.py --multiview`,
  `bootstrap_qwen_image.py --vision`.
- **Pixel Match** nudges each picture onto the model before painting: first the cut-out onto
  the model's outline (a pixel or two, about 1% in size), then detailed spots such as brows,
  eyes and ink lines onto where the model built them. It only moves what it is sure of, a
  few pixels at most. `scripts/photo_paint.py` reports what moved; `--no-align` turns it off.
- The studio's **Steps** panel shows how long each finished step took, while a run is going
  and on any asset opened later (older assets too, from the run history).
- **View pictures** on the Picture step: once a model is made, one click shows the pictures
  it came from (front and back side by side), and another brings the model back.
- A guide to **picking a picture** for 3D: soft 3D-render style over flat anime art, A-pose
  over T-pose, open hands, positive wording, and a prompt to start from
  ([docs/prompt-guide.md](docs/prompt-guide.md)).
- **Walk (woman)** in the Animate presets: a walk made with Kimodo from "A woman walks
  forward.", with a narrower step than the plain walk.

### Changed
- Characters made in the studio now ask for slightly larger, clearly defined eyes, and the picture
  guide explains why: realistic faces no longer come out with a dark-rimmed shelf for eyes.
- **Finish** offers three tested detail levels: 10,000 (light), **20,000 (game-ready, the new
  default)** and 40,000 (more detail), plus a Custom count marked "unexpected results". Tested on
  five very different models: 10k and 20k stay clean, 40k adds rough patches on some, and 5k
  breaks shapes, so 5,000, 100,000 and 200,000 are no longer listed.
- Finish keeps the **normal map at 2048 px** instead of 1024 (about 1 MB more per model), so
  light models keep crisp edges on blocks and bevels. The other data maps stay at 1024.
- The **picture guide** opens inside the studio: the "picture guide" link in Create's tips
  shows it over Create, so nothing typed there is lost.
- The studio's **Activity** list is one line per step ("✓ Rig · knight · 17:19 · 42 s");
  click a line for the prompt, the file it made and the full log. New runs record their prompt.
- The studio's **Steps** panel unlocks a step once the file it needs exists, not strictly in
  order: rig a raw model without finishing it, or finish a model that has no picture (it is
  cleaned up and re-baked, with Pixel Match skipped and a note saying so). A finished model
  gets **Redo Finish**, with Detail from 5,000 to 200,000 triangles or a custom count.
- **Create** now asks for characters in an **A-pose** (arms angled down, a gap from the body,
  hands open) instead of a T-pose, without mentioning fingers or listing things to leave
  out, both of which tended to add the very thing. New tips, linked to the picture guide.
- **Pixel Match** matches colour spot by spot instead of with one shift for the whole model,
  so the sides no picture sees meet each picture's colours instead of showing darker bands.
  Slower on very dense meshes (about 12 s to 37 s on a million triangles).

### Fixed
- The **Engine** picker in Create showed only Pixal3D when TRELLIS.2 or Hunyuan3D was installed
  but still had optional or first-run downloads to come. It now lists every engine Setup calls ready.
- **Pixel Match** no longer crashes on models whose texture is stored as WebP (Pixal3D's raw
  output). The painted model is written with a plain PNG texture.
- **Finish** no longer paints patches from brows and lips onto the face behind them (grey
  smears on a muzzle, blotches round the eyes). It copies colour from a much shorter distance.
- A rig whose legs have **no toe bone** (three bones: thigh, knee, ankle) is no longer
  read as facing backward. The studio turned such a character away from the camera and its
  moves played in reverse. Facing is now read from which way the knee bends when there is no
  toe. Rigs with a toe are unchanged; re-run Rig on an affected character to pick it up.
- The two **Mac Hunyuan3D routes** now get your picture cut out first. Their shape stage trusts
  the picture's transparency, and a picture from Create has none that means anything, so the
  backdrop was built as a wall behind the model. A test now checks that every route gets a
  real cut-out.
- Hands that hang close to the thighs no longer stick to them when a character walks: the
  skin-weight clean-up was handing those hand points to the leg bones.
- Animated characters no longer bend their wrists inward on every move: the hand now turns
  with its forearm when an A-pose rest is lined up with the motion's T-pose.
- The studio shows the **front and back pictures side by side** while a Front + back run builds
  its 3D model and when you open the asset, and no longer tells you to make a picture 3D while
  it is already being made.
- The studio's **Props** tab now shows single props made with Create's prop route, not only
  prop sheets.
- **Pixel Match** no longer paints the far side of thin parts (cloaks, capes, ponytails) with
  the near side's colours, which left dark slits and holes down a cloak's back.
- **Pixel Match** no longer draws thin dark lines on heads, ears and cheeks: it now fades out
  near the edge of your picture's cut-out, where pixels are half background.
- **Pixel Match** no longer spills colour across inner edges, such as an outline drawn round
  an ear or robe colour on a neck above a collar: it fades out where one part sits in front
  of another.

## [0.4.3] - 2026-10-10

### Added
- **Keep everything** in Create (Advanced: 3D model): the 3D step keeps its textures,
  in-between meshes and resume files instead of tidying them away, for digging into a bad
  result. Off by default; it takes a lot more disk.
- A docs page for **Pixel Match**: how it works, when it runs, and what to check when a
  result looks wrong ([docs/pixel-match.md](docs/pixel-match.md)). Written by @MylesLandais (#101).
- Two new views in the studio: **Clay** (plain grey, to judge the shape without the paint) and
  **Normals** (surface direction as colour, so dents, lumps and flipped faces stand out).
  The face count now shows bottom left of the viewer.

### Changed
- Pictures take 8 steps instead of 10 by default: about a fifth faster, with no visible
  difference in side-by-side tests. You can still raise it in Create.

### Fixed
- Clicking a model in the Library now really shows it. The studio opens on Create, whose
  sheet covers the whole viewer, and picking an asset loaded the model behind that sheet:
  nothing appeared to happen. Create, Activity, How to use and About are now put away as
  soon as something else wants the viewer. Opening a GLB already did this, which is why
  it looked like the only way in. Fixed by @dlm21 (#98).

## [0.4.2] - 2026-10-10

### Added
- Every finished step in the Steps panel has its own **Download GLB** link, so the raw
  3D model from before Finish and Pixel Match is one click away. Asked for by MeAndVR.

### Fixed
- TRELLIS.2 on a Mac takes any picture again. The studio cuts the background out with our
  own remover first, as the NVIDIA route already did. The old "allow rembg" switch went
  with the classic viewer, and it loaded BRIA RMBG-2.0 (non-commercial, and it crashed on
  a Mac asking for an NVIDIA card), so it is gone for good. Reported by MeAndVR.
- Humanoids with hair, a cape, a skirt or a sword are no longer called "not a humanoid"
  and refused preset moves. The skeleton check wanted an exact bone layout, so one extra
  bone on the hips or chest failed it. Extra bones now just follow the body part they
  hang from. Four-legged creatures are still turned away. Reported by MeAndVR.
- Setting up Hunyuan3D-MLX (Xiong) from Setup & Status now builds both of its Python
  environments before fetching weights. It used to fetch only the weights, so it said
  "done" and the route still showed "not installed" (#97).

### Removed
- `--allow-rembg` on `scripts/trellis_space_generate.py`. It loaded BRIA RMBG-2.0; cut the
  picture out first instead (the studio does it for you).

## [0.4.1] - 2026-10-08

### Added
- **AMD support on Linux (ROCm)**, contributed by [@dlm21](https://github.com/dlm21) in
  #92. An AMD card is now detected, and Setup & Status has an AMD tab. Three routes run
  on it:
  - **Pixal3D** compiles itself with HIP for your card. There is no AMD prebuilt, so the
    first setup compiles for 10-20 minutes, once, and needs ROCm's HIP SDK.
  - **Generate Image** installs stable-diffusion.cpp's ROCm build.
  - **Auto-rig** installs PyTorch's ROCm build.

  Tested on an RX 7900 XTX and a Ryzen AI Max+ 395. TRELLIS.2 and Hunyuan3D-2.1 need
  NVIDIA-only parts, so Setup says they are not available on AMD.
- `PIXAL3D_CMAKE_FLAGS` adds your own CMake flags to a local Pixal3D build.
- A heads-up before a run when the graphics card looks too full, naming the programs
  using it. It warns and never blocks, because some machines share memory with the
  graphics and report less than they can use.

### Changed
- On Linux, the Blender that Setup & Status installed is used before any Blender on
  your PATH, which can be too old or bring its own Python.

### Fixed
- A run that ran out of graphics memory now says so, instead of "exited with code -6".
- The image tab says why a run failed, not just "sd-cli exited with code N".
- Generate Image installs releases that contain symlinks correctly. Links that point
  outside the install folder are skipped.
- Stable Fast 3D frees graphics memory on Linux cards too, not only on a Mac.

## [0.4.0] - 2026-10-08

The headline: **rig and animate humanoids, on your own machine.** Type a sentence or drop
a picture, and get back a textured, rigged character with moves, ready for a game engine.
Free, local, no account.

### Added
- **Rig and animate humanoids locally.** Auto-rig adds a skeleton (SkinTokens), and preset
  moves from Kimodo are fitted onto it: rest pose straightened, arms kept out of the body
  and armour, feet on the floor. Download the animated GLB for Godot, Unity, Unreal,
  Blender or three.js. Set up from Setup & Status (~1.6 GB, asks first); runs on Apple
  Silicon and NVIDIA. Every result records its licences.
- **The studio: the new home of AssetFurnace.** Your Library on the left, one 3D viewer in
  the middle, and a Steps panel on the right that shows what is done and runs the next
  step. `./lab` opens it. **Setup & Status** is its own page in the same look, with a way
  back to the studio.
- **Create: from an idea, a picture or a GLB to a finished asset in one go.** Pick what you
  want (a picture, One prop, Nine props from a 3×3 sheet, or a moving character), press
  Make it, and every step runs in order. Click any step to stop there. Progress shows in
  the viewer.
- **Runs carry on when you close the tab.** Reopen the studio and it picks the run back
  up. An **Activity** page lists everything that ran, with logs when something fails.
- **Open GLB:** look at any GLB from your computer, or drop one on the page. Nothing is
  copied into the Library.
- **How to use:** a short page in the studio that walks through each part.
- Rename an asset by clicking its title; hide assets without deleting them.

### Changed
- **New name: AssetFurnace.** A darker ember look and a new wordmark. The repo keeps its
  name, so existing links and clones still work.
- **Each try is a new try.** Pictures and 3D models now get a fresh random seed every
  time, so trying again gives a different result. The run record keeps the seed, so any
  result can be repeated.
- **Qwen-Image pictures are yours, plainly.** Qwen confirmed that what you generate is
  yours, so Setup, the run records and the docs say that instead of a licence warning.

### Removed
- **The classic viewer and its tabs** (Generate, Generate Image, Finish, Props, Animate,
  Rig Edit, Pose, Rig Review, Compare). The studio does all of it except side-by-side
  Compare, which returns in the studio soon. Old links to the classic viewer open the
  studio. Want the classic viewer? It is in release 0.3.9.
- `serve.py --open`, `--labels` and `--static-only`, which served the classic viewer.

## [0.3.9] - 2026-10-04

### Changed
- **Pixal3D models now face the front.** Pixal3D writes models facing away from glTF's
  front, so viewers and game engines showed their backs first. Each run is now turned
  half a turn as it is saved, together with the camera Pixel Match projects through, so
  Pixel Match still lands the photo on the right side. Prop sheets turned this way
  split with the same names as before; older sheets still split correctly.
- **Far prop LODs are now smaller files.** Each LOD after the first is baked with half
  the texture size of the one before, down to 256 (1024, 512, 256 by default). Before,
  every LOD carried a full-size texture, so LOD2 was nearly as big as LOD0. `--resume`
  will not mix in LODs baked the old way.

### Fixed
- **NVIDIA: the Pixal3D installer says why it is compiling.** On a driver older than
  575 it compiles for 10+ minutes; it now says so before starting, and that updating
  the driver makes it a one-minute download instead.
- **Pixal3D runs, and the props cut from them, now record their licence class**
  (commercial-conditional: MIT with the DINOv3 encoder, as for TRELLIS.2). It was
  missing, so the Props tab showed none.
- **Rig Review rebinds now report Blender's real error.** A crash in the rebind script
  used to exit cleanly and surface only as "missing artifacts"; Blender now exits with
  an error code, so the viewer shows the failure and its log.

## [0.3.8] - 2026-10-03

### Added
- **Prop sheets: many props from one image, in one run.** Generate a grid of props,
  turn the whole sheet into 3D with one Pixal3D run, then split it into separate,
  upright, named props (`scripts/blender_split_props.py`) and give each prop
  compressed LODs with Finish's normal and metallic-roughness bake
  (`scripts/finish_props.py`). The walkthrough and what was measured are in
  `docs/prop-sheets.md`. Built by @AdrielSantana (#77, #78).
- **Props tab in the viewer.** Split a prop sheet and bake every prop's LODs from the
  browser, with a 3D view and downloads per prop, a warning when gltfpack is missing, and
  a **Turn 90°** button that re-bakes just the prop that came out facing sideways.
- **Install gltfpack from Setup & Status.** One click, under 2 MB, and the Props tab's
  files come out much smaller. The Props tab now says so in plain words and links there,
  instead of asking you to put a native release on your PATH.

### Changed
- **The Props tab's names box is easier to fill in.** It fits a 3x3 sheet, takes commas
  as well as new lines, and when two names land on one line it says which line and how
  to fix it. Its hint now says to follow the order in the picture, which an image model
  does not always take from your prompt.

### Fixed
- **Hunyuan paint no longer runs short of memory after the shape stage.** The shape
  stage now hands its GPU memory back before the paint stage starts, so paint is less
  likely to be killed on smaller Macs, and the run's `.json` record now includes the
  vertex count. Thanks @gabelul (#85).
- **Install Blender and the Mac Run setup button show their progress again.** The page
  asked for a progress feed at an address the viewer never answered, so both ran blind.
- `blender_bake_normals.py` no longer knocks normal-map values from 1 to 63 down a
  step when it fixes the map's sign. It truncated where it should have rounded. The
  normal map Finish bakes goes through the same step.
- Finish now stops when one of its Blender stages crashes. Blender exited 0 on a Python
  error, so the retopology or detail bake read as done.
- Finished models now pass the Khronos glTF validator with no warnings. The detail
  bake ships the tangents its normal map was baked against, instead of leaving every
  engine to make up its own, and gives the odd zero-length one a direction. These three
  Finish fixes are also @AdrielSantana's (#76).
- Stopping the viewer (Ctrl-C) now stops a running Finish job too, instead of leaving its
  Blender stages running in the background until the next start.
- The viewer starts even when a folder inside `output/` is called `pid`. Its cleanup after
  a crash tried to delete that folder as a stale process file, and gave up with an error.
- `serve.py --open` shows the models it was given again. Its link landed on Setup & Status
  (or on About, on the first visit after an update) instead of on Compare.
- The menu bar stays on one row in a narrower window and scrolls sideways, instead of
  wrapping its labels and cutting off About.

## [0.3.7] - 2026-10-02

### Added
- **TRELLIS.2 on Linux with an NVIDIA card.** Setup & Status offers **Set up**, and
  Generate 3D runs it. It uses Microsoft's own TRELLIS.2 code, not the Mac port, with the
  same settings. Setup checks your Hugging Face access to the gated DINOv3 encoder before
  downloading anything, says what it will fetch (~16 GB) and asks first. Tested end to end
  on an RTX 3090. Windows is not supported for TRELLIS.2 yet. Also available as
  `scripts/bootstrap_trellis_cuda.py` and `scripts/trellis_cuda_generate.py`.
- **Hunyuan3D-2.1 on Linux with an NVIDIA card.** A new route, **Hunyuan3D-2.1 (NVIDIA)**,
  runs Tencent's own code: shape, then PBR paint, in one run. Setup says what it will
  fetch (~19.7 GB, including the DINOv2 encoder upstream downloads unannounced) and asks
  first; it compiles the paint rasterizer for your card, so it needs the CUDA 12 toolkit
  and a 24 GB card. Tested end to end on an RTX 3090. Not licensed in the EU, the UK or
  South Korea. Also available as `scripts/bootstrap_hunyuan_cuda.py` and
  `scripts/hunyuan_cuda_generate.py`.
- **Setup & Status has a tab per machine: Mac, NVIDIA, AMD.** It opens on yours, the only
  one with buttons; the others show what that machine gets. AMD says support is coming.
- **Finish this model**, straight from a Generate result, with its source picture: no
  download and re-upload.
- **The installer starts the lab.** Run the install command and the viewer opens. On a
  RunPod pod it prints the pod's link; over plain SSH, the tunnel command. Start it again
  any time with `./lab`.
- **Sign in to Hugging Face from Setup & Status.** Paste a Read token; the page checks it
  and shows, per gated model, whether your account has access, with a link to request it.
  A backend's "this model is gated" warning goes away once you have access. No terminal
  needed.
- **Install Blender from Setup & Status on Linux.** Blender 4.2 LTS from blender.org, into
  `~/blender-lts`, no admin rights. Finish finds it.

### Changed
- **Pixal3D on NVIDIA installs the ready-made build** instead of compiling one, so setup
  takes a fraction of the time, most of all on machines with few CPU cores. It runs 12
  steps instead of 8, a small cost on NVIDIA. An old driver still gets a local compile,
  and `scripts/bootstrap_pixal3d.py --compile` asks for one.
- Generate 3D only offers the routes your machine can run.
- With Debug off, a generated model now keeps its record (`<name>.json`) beside the GLB,
  and a Pixal3D model keeps the camera Pixel Match needs.
- NVIDIA and Hunyuan setups install the background remover, so a first generation never
  fetches one you did not agree to.
- **Fresh installs get the versions we tested.** The viewer and every NVIDIA route install
  pinned package versions, and upstream code and weights come from fixed commits, so a
  new release elsewhere can no longer break an install overnight.

### Fixed
- **Install Blender works on Linux.** blender.org's download server turned the installer
  away as a bot, so it failed for everyone; found by the NVIDIA one-shot test.
- **Updating with the install command works after you have generated.** The viewer wrote
  learned timings into a tracked file, so the installer refused every later update. Timings
  now live in `output/`, and the installer moves an old copy there.
- **Pixal3D models keep their licence record.** With Debug off, it was deleted, and Finish
  then skipped Pixel Match without saying so. Spotted by @AdrielSantana in #78. When Pixel Match is skipped, the finished
  result now says why.
- **Remove on one route keeps files another route uses** (the background remover).
- Setup & Status picks a running setup back up after a refresh, shows a moving bar while
  compiling instead of an empty one, and no longer calls a compile "stalled".
- Generate 3D notices a setup that finished in another tab, instead of saying "not
  installed" until a reload.
- Live progress no longer lags behind when the lab is reached through a proxy (RunPod,
  nginx, Cloudflare).
- Mac-only options no longer show on NVIDIA, and routes that cut pictures out themselves no
  longer ask for a pre-masked PNG.

### Security
- **BRIA RMBG-2.0 stays out of the NVIDIA TRELLIS.2 route too.** Upstream loads it by
  default; `scripts/patch_trellis_cuda_no_bria.py` removes it, and the route refuses to run
  without that patch. Pictures are cut out by our own background remover instead.

### Removed
- **Stable Fast 3D on NVIDIA.** It is Mac only again. Its pinned packages (an old
  huggingface-hub and rembg) replaced the lab's own, which breaks the Hugging Face access
  check and the background remover, and TRELLIS.2, Hunyuan3D-2.1 and Pixal3D all beat it
  on NVIDIA. An existing SF3D install there is no longer offered in Generate 3D.

## [0.3.6] - 2026-10-01

### Fixed
- **The viewer loads again.** 0.3.5 shipped with a typo in one script that stopped the
  whole app starting: no tabs, Browse did nothing and dropped models downloaded instead of
  opening. A test now parses every viewer script, so this cannot ship again.
- **A `.provenance.json` beside the GLB is kept.** With Debug off, the viewer deleted
  everything but the GLB, licence record included; the record now stays with the file.

## [0.3.5] - 2026-09-30

### Added
- **Pixel Match: Finish keeps your picture's real pixels.** Text, logos, numbers and faces
  that a generator or a repaint redraws as lookalikes now come through exactly: every
  surface the picture can see takes its real pixel. On by default for Pixal3D models made
  on this machine (their camera is found automatically); untick **Pixel Match** to turn it
  off. Also available as `scripts/photo_paint.py`.
- **Before and after in Finish.** A finished run opens side by side with the model you
  started from, cameras locked together; every finished run on disk has a **Compare**
  button too.
- **Rebuild button for Pixal3D** in Setup & Status. It shows when your install predates
  this repo's latest fixes (such as the 8-step default) and recompiles it in a few
  minutes, downloading nothing. No Terminal needed.
- **Blender shows in Setup & Status**, found or not, with where to get it. Finish and the
  rig tools need it; the viewer never installs it for you.

### Changed
- **Finish no longer repaints by default.** Pixal3D models arrive painted and Pixel Match
  keeps the front exact, so a finish takes seconds instead of minutes and needs no extra
  download. **Also repaint the sides and back** is still there (Apple Silicon, needs the
  8.7 GB Hunyuan paint weights).
- **Pixal3D setup brings BiRefNet-lite** (224 MB), the background remover. Without it the
  cut-out fell back to u2net, which eats thin and light-coloured parts; on a fresh Linux
  install it took a white robot's upper arms. The download is listed before you agree.
- **Mac-only routes point NVIDIA users somewhere.** TRELLIS.2 and Hunyuan3D say "Mac port
  here" and link the official NVIDIA version, instead of a bare "needs Apple Silicon".
- **TRELLIS.2 warns about its gated DINOv3 encoder up front** (Hugging Face login plus
  Meta's approval), so nobody waits out a 14 GB download to hit a login error.
- **Finish runs are easier to read.** The finished model is the only GLB at the top of
  the run folder, named after the asset and its face count (`vanguard_5k.glb`). The
  in-between models sit in `steps/`, numbered in the order they were made
  (`1_retopo.glb` to `4_baked.glb`), and what you started from sits in `input/`. Runs
  made before this keep their old layout and still open and resume.

### Fixed
- **Finish runs on Linux and Windows (NVIDIA).** It used to look for Blender only where a
  Mac keeps it, so it failed on every other machine. It now finds Blender on the PATH or
  in each system's usual folders (`I2L_BLENDER` overrides), and the Finish page says
  before you start if Blender is missing. The repaint needs Apple Silicon for now, so off
  a Mac it is skipped: the photo layer still keeps the front exact, and the sides and back
  keep the generator's own paint. The installers now say if Blender is missing; they
  never install it.
- Starting the viewer no longer kills a Finish run that another process is still running
  (a second viewer, or a script). Only jobs left behind by a crashed session are stopped.
- Finish's list of past runs refreshes when you open the tab.
- **Hunyuan3D-MLX paint now works on a fresh install.** The weight downloader fetched
  paint from Tencent's repo, which is missing two files paint needs and ships a third in
  the wrong format, so a new install could make shapes but not paint them. It now fetches
  Xiong's MLX-ready copy of the same weights (8.7 GB, was listed as 8.3 GB), which also
  includes the RealESRGAN super-res weights, so that manual step is gone.
  Thanks @gabelul for the report (#65).

## [0.3.4] - 2026-09-28

### Added
- `scripts/bootstrap_pixal3d.py --rebuild` recompiles an existing Pixal3D install with
  this repo's patches, which is how existing Mac and Linux installs get the 8-step default.
  Minutes, no model downloads, and no Xcode setup needed.
- **A better background remover.** BiRefNet-lite now cuts the subject out for Pixal3D,
  TRELLIS and SF3D. The old one (u2net) lost white parts against light backgrounds and
  thin things like sword blades and axe handles; BiRefNet-lite keeps them. It is an
  optional 224 MB download from **Setup & Status** (or `scripts/bootstrap_matte.py`);
  without it, runs use u2net as before and say so. Cutout edges no longer carry a thin
  outline of the old background colour.

### Changed
- Generated images now save to `output/images/` instead of `output/images/research_only/`.
  Each image's provenance record still carries Qwen-Image's licence.
- Pixal3D now runs 8 sampling steps instead of 12 by default: 15-30% faster, with the
  same shape and front in our tests. Small markings on the sides the photo can't see can
  come out a little softer; pick **12 (full)** under Steps for hero assets. Mac installs
  get this automatically on their next Pixal3D build; older builds keep running 12.

### Fixed
- Pixal3D no longer offers 1536 in Generate 3D. Its single-image mode only runs at 1024,
  so picking 1536 failed as soon as the run started.
- The finished-model preview in Generate 3D showed the whole viewer (tabs, menu, About)
  inside its own panel. It now shows just the model.

## [0.3.3] - 2026-09-27

### Added
- Finish now bakes the original's detail onto the finished model: a **normal map** (the
  fine relief a retopology throws away) and the source's **metallic-roughness map**, so
  metal stays shiny and skin stays matte instead of everything getting the same flat
  sheen. New "Bake detail" stage, a few seconds long; `--skip-bake` turns it off. The
  normal map was flagged by [@AdrielSantana](https://github.com/AdrielSantana) in #49.
  Good catch, we'd missed it.

### Fixed
- Windows with an NVIDIA GPU: the installer now installs PyTorch with CUDA. It used to get
  the CPU-only build (the only one PyPI has for Windows), so everything ran on the
  processor. Re-running the installer replaces a CPU-only PyTorch. Fixed, pending
  verification on real Windows machines: if you try it, please tell us how it went.
  Reported by [@paisanllc](https://github.com/paisanllc) in #50.
- Pixal3D now writes a record of each run (`<model>.json` beside the GLB): the input
  image, settings, licence and file hashes, like the other routes. It wrote none before,
  from the viewer or the command line. Reported by
  [@paisanllc](https://github.com/paisanllc) in #50.

## [0.3.2] - 2026-09-27

### Added
- The project is now licensed under Apache-2.0, with a `NOTICE` file asking forks and
  derived projects to credit image-to-3dlab. Model weights keep their own licences.

### Changed
- Qwen-Image: the pictures you generate are yours, following Qwen's
  [21 Sept statement](https://x.com/QwenDevs/status/2101917379785838660) that outputs are
  not part of the licensed materials. A 3D model made from one no longer counts as
  non-commercial. The licence text itself still says non-commercial, so we say plainly
  that it is ambiguous and that commercial users should check it themselves.

### Fixed
- A fresh install now includes `trimesh`, `fast_simplification` and `rtree`. The mesh tools
  and 13 test modules needed them, but nothing installed them.
- `scripts/README.md` no longer lists `build_showcase_reel.py`, which isn't in the repo yet.
  The registry tests failed on every fresh clone.
- NVIDIA driver 610 and newer: Setup no longer refuses every model. The driver renamed
  the CUDA field that `nvidia-smi` prints, so we couldn't read the CUDA version and
  treated the card as too old. Found, diagnosed and tested on an RTX 5090 by
  [@paisanllc](https://github.com/paisanllc) in #50.

## [0.3.1] - 2026-09-24

### Fixed
- Windows: the viewer no longer crashes on start after an interrupted job, and stopping
  a job now works there too (it used a Mac/Linux-only call).
- Pixal3D no longer tells you to "enable rembg" for images without a cut-out. It removes
  the background itself, and the badge now says so.
- Setup: the download progress bar now appears under the model you clicked, not at the
  bottom of the page.

## [0.3.0] - 2026-09-24

**Now runs on NVIDIA Linux.** Text to image to 3D works on a Linux machine with an NVIDIA
card, as well as on Apple Silicon: images via stable-diffusion.cpp's Vulkan build, 3D via
Pixal3D and Stable Fast 3D on CUDA. Tested end to end on an RTX 4090 and an RTX 3090 Ti.
One line installs it, and the same line updates it. Windows is wired up but untested.

### Added
- **Text to image to 3D on NVIDIA (Linux, and Windows untested).** The Generate Image
  tab and the Pixal3D route now run on a Linux or Windows machine with an NVIDIA card as
  well as on Apple Silicon. Nothing was ported: both upstreams publish NVIDIA builds, and
  the installers now choose the right one for the machine. The CUDA runtime is bundled,
  so there is no CUDA toolkit to install.
- **`scripts/bootstrap_pixal3d.py`** replaces `bootstrap_pixal3d_cpp.sh`. Macs still build
  from source with Metal. On Linux with the CUDA toolkit it compiles for the card, which
  ran about twice as fast as upstream's prebuilt on a 4090 (unless the toolkit is newer
  than the driver). Otherwise NVIDIA machines get the prebuilt CUDA 12 build when the
  driver is 575 or newer, or it says which driver to install. `--prebuilt` picks the
  prebuilt anyway, for comparing the two. It names
  the route, the size and the licence and asks before downloading, which the shell
  script never did.
- **Stable Fast 3D on NVIDIA Linux, and `scripts/bootstrap_sf3d.py`.** SF3D now runs on
  CUDA when there is a card. The new installer builds its texture baker with CUDA when
  the CUDA toolkit matches PyTorch, with its CPU kernel when it does not, and with Metal
  on a Mac. It also fetches DINOv2 (1.1 GB) up front, which SF3D used to download
  unannounced on its first run, and explains the gated licence step if Hugging Face refuses.
  Setup & Status can now install SF3D by itself.
- **The viewer says when a new version is out.** While it runs, it asks GitHub at most once
  a day for the newest release (nothing about you is sent) and shows a slim banner with the
  exact line that updates this install. Offline, nothing happens. Dismiss it until the next
  release, turn it off on the About page, or set `I3D_NO_UPDATE_CHECK=1`.
- **A one-line installer, which is also the updater.** `install.sh` (Mac and Linux) and
  `install.ps1` (Windows, untested) check the machine, install the code and Python 3.11,
  and print how to start the viewer. Re-running moves to the newest release and refuses to
  overwrite local edits. They download no model weights. `--yes` and `--dry-run` are
  there for scripts and agents.
- **An About page, which also announces updates.** `Credits & Info` is now `About`. Its top
  says hello, names your machine and lists the routes that run on it, with what changed
  in the latest release read from this changelog. The viewer lands there once on a first
  visit and once after each update. The name in the top bar opens it too, and lives in
  `viewer/brand.json`.
- **No silent CPU runs on NVIDIA.** If stable-diffusion.cpp cannot reach the GPU it quietly
  runs on the CPU instead, which takes many minutes per picture. The installer now checks
  for the GPU before downloading weights, and the viewer stops a CPU-only image job at
  once. Both say what fixes it (on a headless Linux box, `apt install libegl1 libgl1`).

### Fixed
- `image_to_3dlab.__version__` said 0.1.0 through the 0.2.0 release. A test now keeps
  it in step with this changelog.
- **SF3D models came out inside a grey slab** when the input came from Generate Image.
  Those images have a transparency channel that is really just noise, and SF3D took
  that as "already cut out", so the background became geometry. SF3D now checks
  whether anything is actually transparent, and cuts the background out if not.
- SF3D on NVIDIA Linux failed at the texture step when the CUDA toolkit did not match
  PyTorch. The baker falls back to its CPU kernel there, but SF3D still handed it GPU
  data. It now bakes on the CPU and hands the result back to the GPU.
- Generate Image read sd-cli's output in 256-byte blocks, so short lines could sit unseen
  until more arrived. It now reads whatever is there.
- Setup & Status said a finished download was a few bytes ("done · 120 B") with newer
  huggingface_hub, which stores the files outside each model's folder and links to them.
  Sizes now follow the links and count each file once.
- Setup & Status showed "0 B of 8.4 GB" while Pixal3D fetched its 674 MB build, and on a
  slow line would have called it stalled. Until weights arrive it now shows the current
  step, and only claims a stall once they have started.
- Pixal3D's CUDA compile ran one job per CPU with no limit, and on a 96-CPU machine
  with 31 GB of memory the compilers were killed for running out of it. It now caps the
  job count by memory as well, and reads a container's real limits, not the host's.

### Removed
- `scripts/bootstrap_pixal3d_cpp.sh`, superseded by `scripts/bootstrap_pixal3d.py`.

## [0.2.0] - 2026-09-23

### Added
- **A `Generate Image` tab, and `Generate` is now `Generate 3D`.** The pipeline assumed you
  already had a picture; this is the step before that. Type a prompt, get an image, hand it
  to Generate 3D. It runs Qwen-Image 2.1 locally through `stable-diffusion.cpp` on Metal.
  Defaults are the measured fast ones rather than the upstream recipe: the model does not
  use guidance, so `--cfg-scale 6.0` was doing two passes per step for nothing.
- **`scripts/bootstrap_qwen_image.py`** — installs that route: a prebuilt
  `stable-diffusion.cpp` binary and 13.4 GB of weights. It names the backend, the route,
  the size and the licence, then stops until you agree. Setup & Status lists it alongside
  the 3D backends and its download button runs this.
- **A `research-only` licence class in `provenance.py`.** Qwen-Image is non-commercial, and
  unlike the existing classes that permits no commercial use at all. `validate_run_policy`
  allows it only for a private showcase, and `allow_conditional` is not consent to it. The
  restriction sits at the front of the chain, so a mesh made from a generated picture
  inherits it.
- **`scripts/blender_agent.py`** — lets a local model build and light a scene in Blender by
  calling a fixed set of verbs rather than writing Blender Python, which small models get
  wrong. Each round that changes the scene is rendered and the picture handed back, so the
  model sees its own work.
- **A visual README.** The page now opens on three source images above the models
  generated from them, and carries a 360° turntable of one of them — a still cannot show
  that a result is a real model rather than a flattering angle. Also `social-preview.jpg`,
  the 1280x640 card for when the repo is linked on X, Slack or Discord (upload it under
  *Settings → General → Social preview*; GitHub cannot take it from the tree). 543 KB
  added in total, against a documented budget in `docs/images/README.md`.
- **`pixal3d_generate.py --gss/--gsh`** — guidance strength is now reachable from the
  wrapper, and `--gss` defaults to 10 rather than leaving `trellis-cli` on 7.5. That
  default is what dropped the warrior girl's sword blade entirely; 10 recovers it.
- **`scripts/retopo_repaint.py --resume`** — reuses any stage artifact already sitting
  beside the output instead of recomputing it, so a run that died in compression is not
  charged for the five-minute repaint a second time (measured: 8s → 0.1s on a
  retopologise+compress run). A zero-byte artifact counts as a stage that died mid-write
  rather than one that finished, so the stage that actually failed is the one re-run.
- **Pixal3D as a backend** — `scripts/bootstrap_pixal3d_cpp.sh` builds the C++/GGML runtime
  (raven38/pixal3d.cpp) with Metal and fetches the 8.1 GB single-view Q8_0 weights;
  `scripts/pixal3d_generate.py` runs image → textured GLB; the viewer offers it alongside
  the other backends. One pass, no repaint stage, 5m50s on the moss fox.
- **`scripts/export_decode_highpoly.py`** — turns a cached decode into the high-poly PLY a
  normal bake reads (19,172,397 faces on the Snag, 98% of which `generate.py` discards).
  Welds and repairs winding per component; deliberately does not decimate, because
  fast_simplification shatters these meshes (1,072 components to 215,842).
- **`scripts/compress_glb_textures.py`** — re-encodes a GLB's textures in place, leaving
  geometry untouched. The paint stage writes a 4096² albedo and a 4096² metallic-roughness
  map as uncompressed PNG: 30.5 MB of a 32 MB asset. Snag 32.0 → 4.8 MB, fox 31.3 → 4.4 MB,
  a difference measuring below the renderer's own sampling noise (5.48/255 against 6.00 for
  the same file rendered twice). Default is core-glTF JPEG at 2048; `--format webp` is
  smaller where the destination handles the extension.
- **Finishing runs are recoverable from the browser** — the Finish panel lists every run
  under `output/finish/`, with a download link for one that completed and a Resume button
  for one that stopped part-way. The job registry lives in the server's memory and dies
  with it; the run directories do not, so a run whose browser tab was closed is no longer
  lost. Each directory now holds a `settings.json` written before the first stage, which
  is what makes a resume faithful; one without it is listed but not offered for resume.
- **Real progress during the repaint** — the paint stage's own `step 7/15` output is
  parsed into the progress panel, with a per-stage and overall ETA extrapolated from
  measured pace rather than a constant. The overall bar is weighted by measured stage
  cost (retopology 5%, repaint 92%, compress 3%), so it moves continuously through the
  five minutes that used to show one unchanging row.
- **Finishing jobs in the browser** (`POST /api/finish`) — retopologise, repaint and
  compress an asset the viewer already has, with SSE progress and the result and record
  fetched by URL. Refuses to start while a generation is running; every setting is
  bounds-checked before it reaches a subprocess argument.
- **`scripts/retopo_repaint.py`** — runs retopologise → repaint → compress as one command,
  keeping every intermediate and writing a JSON record of the settings used, so assets
  finished in a batch are comparable. Emits `I2L_STAGE::` progress lines.

### Changed
- **Generation timings no longer read as hardware-neutral advice.** "10 steps is enough"
  and "1024 is slowest" were written on one Mac; on a fast GPU the extra step costs under
  a second and the advice inverts. The hints now give the mechanism rather than the
  verdict, and the "timings are from one machine, share yours" line is on the Generate 3D
  tab as well as Generate Image — it was only on the faster of the two steps.

### Fixed
- **A generated image's background came back as geometry.** Pixal3D was handed pictures
  that had never been cut out, so it reconstructed the backdrop as mesh: the flat grey
  studio background behind a low-poly fox returned as two enormous white sheets either
  side of its head, welded to the model. Two faults, one behind the other. `has_alpha()`
  decided "already matted" from the file's *mode*, and Qwen-Image writes RGBA whose alpha
  is opaque noise (219-255, nothing transparent, corners included) -- so background
  removal was skipped on every image the new Generate Image tab produces. Behind that, the
  un-matted branch built a command line `trellis-cli` rejects outright (`--pixal3d-weights`
  requires `--sv-image`), which had never been noticed because the first fault meant it had
  never once run. `has_alpha` now inspects the channel rather than the mode, and the
  subject is cut out with u2net before generation, with `--matte` / `--no-matte` to
  override. Asking `trellis-cli` to matte instead was measured and does nothing: it makes
  the same mode-based mistake, and the mesh came back with identical extents and face
  count.
- **Tests and the code they test now share one copy of each module.** `viewer/` and
  `scripts/` are not on Python's path, so test files hand-loaded their modules with
  `importlib` — and every hand-load makes a *new* copy. Where production code imported the
  same name, the test and the code under test held two different objects, so a
  monkeypatch reached nothing. `tests/conftest.py` puts both directories on the path, the
  two exposed files (`download_api`, `backend_catalog`) use a plain `import`, and
  `tests/test_no_module_forks.py` fails if a test ever hand-loads a name production code
  imports. Files whose module nobody else imports are untouched: a private copy cannot
  diverge from anyone.
- **One catalogue of backends, not two.** The Generate tab kept its own list and the
  Setup & Status page kept another, and they had drifted: Stable Fast 3D and the dgrauet
  Hunyuan route were missing from the catalogue entirely, the Xiong route was spelled two
  ways, and asking the readiness endpoint about the image route answered "unknown
  backend" for something the other page lists. `backend_catalog.py` is now the single
  registry every route is looked up in, and a backend that has a live probe of its own
  layers that detail on top rather than replacing it. Routes the viewer cannot install for
  you (SF3D's shell bootstrap, the Tencent-licensed Hunyuan shape clone) say so and print
  the command, instead of offering a button that throws on click.
- **A test that had stopped testing anything.** `tests/test_backend_catalog.py` loaded a
  second copy of the catalogue module under the same name, so a monkeypatch in one test
  file landed on a different object than the code under test held. The "an unsupported
  machine is refused before anything downloads" guard silently passed without refusing
  anything, visible only when the two files ran in a non-alphabetical order.
- **The Setup & Status page now says when a backend cannot run on your machine**, instead
  of offering a Set up button that failed with a raw `[WinError 2] The system cannot find
  the file specified` (reported from Windows, after a successful Hugging Face login).
  Support is declared per backend, so the NVIDIA routes will switch themselves on by
  naming the platform rather than by unpicking a macOS check. The viewer also refuses such
  a download server-side, so nothing is fetched before the failure.
- **Virtual environment paths are resolved per platform** (`.venv/bin/python` against
  `.venv\Scripts\python.exe`), and a command that is missing is now explained — "run
  `uv sync` in ..." — rather than surfacing the operating system's error number.
- **`pixal3d_generate.py` could not run on a relative path.** `trellis-cli` is launched from
  its own tree so it can find its Metal library, so a relative input or output resolved
  against *that* directory and the run died immediately with `can't fopen`. Both paths are
  resolved before the command is built.
- **A finished Finish run left the browser with no GLB.** The worker's own
  `I2L_STAGE::done` marker reached the browser as a `phase: "done"` event carrying no
  artifact URLs. The page treated it as the job's completion, closed its event stream on
  it, and so never received the real completion event — the only one with `result_url` —
  leaving a download link pointing at `undefined` while the finished asset sat complete
  in `output/finish/`. The worker's marker is now swallowed: only the job API, the one
  thing that knows the URLs, may end a run.
- **The last stage in a progress panel never ticked.** A stage was only marked done when
  a *later* stage started, and the last stage has none, so it sat on "estimating…" for
  good. A terminal event now completes the whole list (and marks the running stage failed
  on an error). Affected Generate as well as Finish.
- **The Finish progress bar never filled.** Its fill was styled by `#generate-overall-bar`
  alone, an id the Finish panel's identically structured bar does not have; the rule is
  now `.progress-track > div`.
- **Stages with no sub-progress claimed to be estimating.** Retopology and compression
  report no percentage of their own, and the panel rendered that as `· ~estimating…`,
  which reads as a stall. They now read `running`.
- **Normal bakes came out as rainbow confetti, and now do not.** The decode is non-manifold,
  so winding repair cannot converge and roughly half the rays returned the hit normal
  reversed — 48.9% of hits more than 90° from the low-poly normal, upper quartile 164°. A
  tangent-space normal cannot point into the surface, so `blender_bake_normals.py` negates
  any texel that does (`--keep-sign` opts out) and reports the fraction, which reads as the
  source's winding quality. Negative-Z texels went from 48.1% to 0.1%.
- `blender_bake_normals.py` no longer ties `max_ray_distance` to the cage extrusion, shade-
  smooths the bake source, and takes `--device`.
- **Retopology face targets were silently doubled.** The Decimate ratio was computed against
  `len(mesh.polygons)`, but COLLAPSE decimation applies its ratio to *triangles* and the
  voxel remesh before it emits *quads*. Asking for 40,000 faces produced 79,991; asking for
  20,000 produced 39,361. Now computed against the triangle count: 40,000 lands at 39,987.
  Face counts recorded before this fix are roughly twice what was requested.
- `blender_retopo_bake.py` welds by position before doing anything else, and accepts a voxel
  fraction of `0` to skip the remesh. A glTF mesh arrives split along every UV seam and
  measures as broken until welded — the shipped Snag reads 237,359 non-manifold edges as
  loaded and 2,671 welded, the same file.

### Removed
- **The repository was slimmed from 244 MB to 8.5 MB and its history rewritten.** This is
  an image → 3D pipeline people clone and run, and 96% of what it carried was not that:
  a promo-video project with its own brief, bug notes, audio masters and renders; 90 MB of
  backend-comparison meshes; screenshots from working sessions; per-creature rigs and
  animations; and 49 run manifests pointing at source art the repository does not contain,
  so none of them could run for anyone else.

  All of it still exists for us — `videos/`, `assets_to_test/`, `manifests/*.json` and
  `characters/<name>/` are git-ignored rather than deleted. Per-creature rigs and
  animations moved into `characters/<name>/` alongside their own tests, so `scripts/` and
  `tests/` now describe the pipeline and nothing else.

  **Two consequences worth knowing.** The history was rewritten with `git-filter-repo` and
  force-pushed, so anyone holding an existing clone or fork needs a fresh clone — an old
  copy cannot be reconciled with the rewritten history. And **entries further down this
  file reference files that are no longer in the repository**; they were accurate when
  written, and nothing in the pipeline depends on them.

### Fixed
- **`blender_retopo_bake.py` silently shipped meshes it had not retopologised.** Blender's
  QuadriFlow declines with a *warning* rather than an exception when it will not run, so the
  `try/except` never fired, the operator left the mesh untouched, and the script wrote the
  intermediate voxel mesh while printing an "out faces" line as though it had worked. On one
  asset that produced 1,324,656 triangles from a request for 20,000 -- 4.7x **larger** than
  the input. It now verifies the face count actually moved, falls back to collapse
  decimation, and fails loudly if nothing reduced the mesh.

  QuadriFlow refuses every mesh this pipeline produces, and its error message is a red
  herring. Ruled out by measurement: manifoldness (zero non-manifold edges and vertices
  after the voxel remesh), inconsistent normals, component count (refused on a single
  separated component), and size (refused at 58k faces). It accepts a primitive sphere.
- Ignore `hunyuan_mlx/*/outputs/`. The paint stage writes its results beside its own code,
  64 MB on the first run, into a repository deliberately cut to 8.5 MB.
- Expose the reduced mesh's surface response as arguments to `blender_retopo_bake.py`
  (`metallic`, `roughness`, `ior`). Only base colour is baked, so the source's
  metallic-roughness *map* does not survive and the material would otherwise ship
  mathematically flat, which reads as dead plastic under any light. The right values depend
  on whether the artwork is wet bark, dry stone or painted metal, so they are tuned per
  asset rather than fixed; the defaults are a neutral organic surface.
- Add `--clay` to `scripts/render_glb_comparison.py`, which strips materials and renders
  neutral grey. Texture and geometry fail in different ways, and a broken UV map makes a
  sound mesh look ruined, so a shape comparison has to take the paint off.

### Fixed
- **Filter degenerate decode faces on the CPU instead of on Metal.** Boolean-mask indexing
  a multi-million-row tensor on MPS returned a garbage index -- observed as
  `index -1097849984 is out of bounds: 0, range 0 to 7419814` while dropping 426 bad faces
  from a 7.4M-face decode. Metal work is queued, so the fault surfaced later at the first
  synchronisation and killed a run whose sampling had already finished. The gather is cheap
  at this size and the result is identical. The fault has not reproduced, so this is a
  precaution against the most likely trigger rather than a confirmed fix.

### Added
- Add an `mlx` sparse-attention backend for TRELLIS.2 on Apple Silicon
  (`scripts/patch_trellis_mlx_attention.py` plus `image_to_3dlab/mlx_attention.py`),
  selected with `--sparse-attn-backend mlx`.

  TRELLIS.2-4B has a head dimension of 128. PyTorch's MPS backend has no fused attention
  kernel, and the vendored Metal kernel supports head dimensions only through 64, so the
  model falls back to unfused SDPA. Measured at the real Stage-3 shape (9,801 tokens,
  12 heads, head dim 128), **attention is 93.2% of sampling time**.

  On a full 1024-cascade Storm Ram run against a recorded baseline with identical seed and
  parameters, sampling went from **1760.7s to 963.6s (1.83x) at fp32**, and to **552.2s
  (3.19x) at fp16**. Two incidental findings: fp16 on torch MPS SDPA is *slower* than fp32,
  so half precision is not a lever on the old path; and the MLX-vs-torch fp32 difference is
  ~1e-3 on unit-scale inputs, arising from MLX's arithmetic on Metal rather than from the
  fused kernel.

  The change is additive. The existing `sdpa` path is untouched and remains the default,
  and the new backend defaults to fp32 so it changes speed without changing precision.
  `I2L_MLX_ATTN_DTYPE=fp16` opts into the faster, lower-precision path.

  Requires `mlx` in the vendor venv:
  `uv pip install --python vendor/trellis-space-mac/.venv/bin/python mlx`.

### Added
- Expose the sparse-attention backend in the web UI's TRELLIS panel
  (`sparse_attn_backend`, validated to `sdpa` or `mlx`, passed straight through to the
  wrapper). It defaults to `sdpa` because `mlx` needs
  `scripts/patch_trellis_mlx_attention.py` applied to the vendored checkout and mlx
  installed in its venv, and a default that fails on a fresh clone is worse than one that
  is merely slower.

### Added
- Offer attention precision as part of the web UI's backend choice: `sdpa`, `mlx`
  (fp32) or `mlx-fp16`. Precision is a property of the fused MLX kernel, so it belongs
  to the same control rather than a second one -- fp16 on the stock `sdpa` path is
  measurably *slower* than fp32 and would be a meaningless combination to offer. The
  chosen precision is pinned into the job's environment rather than inherited, so two
  runs that look identical in the UI cannot compute different things.

### Added
- Surface the MLX attention backend in the browser: a readiness check
  (`mlx_attention_status`) reports whether the vendored checkout carries the dispatch
  branch and whether mlx is installed in its venv, the Setup card names whichever step is
  missing, and the backend's options are disabled until both are satisfied rather than
  left to crash a run partway through. Readiness is advisory: the default `sdpa` path
  needs none of it, so an unready MLX never blocks generation.
- Document the attention backends in the in-app Credits & Info tab and
  `docs/info_and_credits.md`, including Apple MLX's attribution and a Speed section giving
  the measured 34.3 / 22.4 / 14.3 minute comparison and its caveats.

### Fixed
- Record the attention precision in the run manifest (`sparse_attn_dtype`). It travels by
  environment variable rather than by flag, so two runs that computed different things
  produced identical provenance records and a comparison made later could not be
  interpreted. It is `null` for non-MLX backends rather than a default, because a
  plausible-looking value would be a lie in a provenance record.

### Added
- Add `scripts/render_glb_comparison.py`: render several GLBs from one fixed camera,
  headlessly, and lay them out as a single comparison image for documentation. It never
  touches a running Blender session, and it crops every panel with one shared box, because
  per-panel crops rescale subjects independently and manufacture differences between assets
  that are actually identical. Also adds `docs/images/` with a size and naming convention,
  since this repository is deliberately slim.

### Fixed
- Correct the attention-backend claims in the web UI and the Credits & Info tab. They
  advertised a fixed speedup, which is true at 1024 and false at 512: attention cost grows
  with the square of the token count, and at 512 the stock path is already fast enough that
  the fused kernel's advantage is cancelled by the cost of moving tensors into MLX and back
  (measured 176s against 184s, inside noise). The guidance now says where the option is
  worth choosing, and records that the choice does not change the output.

### Fixed
- Release MLX's reserved Metal memory at the sampling/decode boundary, and report how much
  was held. Three 1024 runs failed during decode with MLX resident in the process, each
  with a different symptom -- a garbage negative index, an out-of-range hashmap lookup, and
  a sparse tensor size mismatch. Varied corruption-shaped failures fit memory pressure
  better than one logic bug, and re-decoding the same cached latents in a fresh process has
  succeeded every time. MLX keeps a buffer cache separate from torch's, which stays claimed
  after sampling while decode -- the most memory-hungry stage -- runs without that headroom.
  **This is a hypothesis under test rather than a confirmed fix**, which is why it prints
  what it released instead of acting silently.
- Gate the MLX attention tests per test rather than at module level. A module-level skip
  was silently disabling the pure packing-maths tests in any interpreter without torch and
  mlx, which is the one the suite normally runs under: ten tests reported as skipped when
  six of them needed neither library.

### Added
- Document a second, independent colour effect in TRELLIS.2: at `1024_cascade` an asset can
  come out markedly desaturated compared with the same asset at `512`, and the effect
  follows the pipeline type rather than the seed (two seeds per setting, clean split). Each
  pipeline type selects a *different texture flow model*, so changing resolution changes
  which model paints the asset rather than only how finely it samples. Recorded in
  `docs/trellis2-flat-illustration-colour-drift.md` with a four-panel comparison.

### Added
- Test a third-party report that PyTorch's MPS attention silently returns garbage above
  ~18,000 tokens, and record that **it does not reproduce here**. Measured against a CPU
  reference, torch MPS tracks it to ~1.5e-07 up to 32,768 key/value tokens chunked, and up
  to 12,288 unchunked, with no cliff. The write-up states what that does not establish: the
  unchunked path could not be tested past 12,288 because the score tensor exceeds 16 GiB,
  and it was measured on one torch version. It also notes why this repository may be immune
  — the `sdpa` branch already chunks the query axis for memory reasons — and that MLX's
  fused kernel never materialises the score tensor at all.

### Fixed
- Correct the record on the decode faults. Releasing MLX's Metal cache before decode was
  committed as a hypothesis under test; instrumenting the boundary refuted it, showing MLX
  holding 0.31 GB with a 0.17 GB peak against a decode needing tens of gigabytes. The call
  stays because it is cheap and correct, but it is **not** a fix. The documentation now says
  the cause is unknown, and names the untested control: every clean decode so far was either
  a small mesh or a from-latents run, so the backend is perfectly confounded with sampling
  and decoding in one process at scale.

### Added
- Add `blender_quadruped_pipeline.py`: staged Rigify binding with alignment checks,
  reference-pose capture, profile-tuned walk/trot and standing transitions, audit
  reports, and a documented LLM-assisted tuning workflow. Visible meshes are not remeshed.
- Document the accepted fox trot, rejected neck-deformation experiments and
  portability requirements in [the reusable quadruped gait plan](docs/reusable-gait-quadruped-trot.md).
- **A reusable quadruped gait for the Rigify `basic_quadruped` metarig**:
  `scripts/quadruped_gait.py` holds the maths as pure functions and
  `scripts/blender_quadruped_walk.py` drives Blender. `--gait walk|trot|scamper` with
  cadence, stride, lift, bob, roll and tail motion all derived from *the rig's own*
  proportions -- the ram and the fox are within 5% in height but have inverted limb
  segments, so absolutes copied between creatures over-reach the IK and skate the feet.
  Rotation axes are calibrated by probing each chain rather than assumed, because Rigify
  bone rolls differ between chains and a wrong guess still prints plausible numbers.

  Authored cycles **audit themselves** against the failures this pipeline has actually
  shipped, each bound carrying the measured number that justifies it: a welded body
  (0.00 motion), high-stepping (8.72% of body height), over-striding (3.3x), feet that
  skate (planted 6 frames of 33), and a loop that pops. Bounds scale with the gait, so a
  scamper is not failed for lifting more than a walk.

  Two relationships hold the result together, both measured on the accepted reference
  walk and confirmed independently on a second animal: **foot lift is 0.27x stride** --
  set independently it drifted to 1.18 and the gait marched on the spot -- and lateral
  body roll is **0.35x the vertical bob**, since matching the two puts a hip swing at
  stride frequency that reinforces with the tail into a disco strut.

  Full findings, including the fox's 94.3%-extension foreleg and what it forbids, are in
  `docs/quadruped-gait-2026-09-20.md`.
- **`scripts/blender_bind_rig.py` binds a mesh to an armature headlessly**, driving the
  existing voxel-proxy weight transfer on a saved `.blend` rather than over the live GUI
  socket, where a remesh of a few hundred thousand vertices blocks Blender's handler long
  enough to wedge the session. It applies object scale before solving: `voxel_size` on the
  Remesh modifier is measured in *local* space while `mesh.dimensions` is world space, so
  a mesh scaled 1.5 silently got a proxy 1.5x coarser than requested -- coarse enough to
  fuse a quadruped's legs and bleed weights between them. Mismatched mesh and armature
  scales also distort every later deformation.

  With `--generate-rigify` it runs Rigify generation first (reusing `blender_rebind`'s
  `regenerate_rigify`) and binds to the generated rig's `DEF-` bones instead of to the
  metarig, which is what makes the result posable from the IK/FK controls rather than by
  dragging deform bones. Scale is applied to the metarig *before* generation, since a rig
  generated from a scaled metarig is born scaled and applying scale afterwards has to
  fight the constraints, drivers and widget sizes generation just created. Rigify's `WGT-`
  control widgets are excluded from mesh selection.

### Fixed
- **Bone heat weighting failed on every bone at once when the voxel proxy had loose
  islands.** A voxel remesh of a generated decode routinely leaves a few orphan specks
  floating off the body -- one moss fox produced 13 isolated 8-vertex cubes. Bone heat
  solves a single linear system across the whole surface, so an island with no bone inside
  it makes that system singular: Blender reported "failed to find solution for one or more
  bones" and left *all* 34 vertex groups empty, not just the islands'. `transfer_weights`
  now reduces the throwaway proxy to its largest connected island first, which took that
  fox from 0 of 34 groups weighted to 34 of 34 with no unweighted vertices.

### Added
- **`scripts/README.md` indexes every tool in `scripts/`, and a test keeps it honest.**
  Ninety-odd scripts had no index, so the only way to find out whether a tool already
  existed was to read the directory listing and guess from filenames. The new registry
  groups them by what you are trying to do — generate, pre-flight, repair the mesh,
  texture and material, measure and judge, Blender staging, Blender geometry, rig and
  animate, vendor patches.

  It is generated from the scripts' own docstrings rather than written beside them,
  because a hand-maintained index of that size is wrong within a month and a wrong
  index is worse than none. `tests/test_scripts_registry.py` fails if a script is
  missing from the registry, if the registry names a script that no longer exists, or
  if a summary has drifted from its docstring — so a new script is not finished until
  it is listed. It honours `.gitignore`, so deliberately local tools stay unlisted.

- **`scripts/paint_eyes.py` repaints a generated head's eyes at a usable resolution.**
  No image-to-3D backend models eyes; they paint them into the same atlas that carries
  the whole body, and eyes are small, so they get almost nothing. A clay render of the
  moss fox's head shows a smooth muzzle with a faint mound where each eye belongs, and
  its 1024x1024 atlas spends about a 25x25 patch on each one — no iris edge, no pupil,
  no highlight, and the two sides do not match, because the generator hallucinated each
  independently. Every backend here fails this way; the fox is just where it was measured.

  The script gives each eye its own planar UV projection and a small dedicated material,
  so an eye gets ~300 texels across without growing the shared atlas. The patch starts as
  a resample of the original texture, so the fur around the eye and the boundary with the
  atlas material are unchanged; only the eye is painted over it. Placement is measured,
  not guessed: image moments fit the dark almond the generator painted, so the new eye
  lands where the old one was and stays consistent with the eyelid shading around it.
  That fit is also what makes it work on an unfamiliar creature — the only per-asset
  input is a rough point inside each eye. The roughness map is painted too, so the eye
  is wet and catches a real specular highlight rather than a baked white dot.

  Everything about the eye is a knob (`--iris "#6f9ec4"`, `--pupil-scale`, `--iris-scale`,
  `--sclera`, `--forward`), one iris colour derives its own rim and limbal ring, and a
  material whose roughness is a plain value rather than a packed map is handled by
  synthesising the map. It keeps the original UVs in a backup layer, so `--revert` undoes
  the whole edit and the style can be re-tuned without reimporting, and `--export` writes
  a GLB with that working layer left out.

- **A runnable manifest template.** `manifests/example-trellis2.json` is a copy-and-edit
  starting point and the only tracked manifest, with `manifests/README.md` explaining why
  the rest are ignored. It also documents the detail that is easiest to get wrong: paths
  inside a manifest resolve relative to the manifest file, not the working directory.
- **`docs/browser-workshop.md` is linked from the README.** It is the product and
  architecture boundary for the browser workshop — upload a creature image, generate a 3D
  asset, make it deformable with a known rig, paint it, author an animation, export a GLB
  — and nothing pointed at it.

### Changed
- `blender_joint_markers.send` takes an optional read timeout; it was hard-coded to 300s.


### Added
- **A local, non-blocking TinyCLIP advisor for TRELLIS.2 inputs.** The Generate page now
  warns about flat/vector-style artwork before an expensive run and scores a selected
  image with the pinned MIT-licensed TinyCLIP ViT-8M/16 checkpoint. Conservative
  thresholds catch both known near-black flat-dog inputs while leaving ambiguous images
  as uncertain. The advisor never alters the source or disables generation; manual visual
  inspection remains the fallback.
- **TRELLIS.2 flat-illustration input guidance and investigation.** Controlled MPS/CUDA,
  colour, style, resolution, and material-stage tests traced the near-black dog outputs to
  an input-dependent upstream material-generation failure, strongest on flat/vector art
  without recognizable 3D lighting cues—not to the Metal port. The guide documents the
  current user recommendation, evidence, regression set, and next product steps.
- **Ram headbutt and Rigify pose curves.** A headbutt/charge clip for the custom
  quadruped rig (horns as the weapon, jaw shut, front legs as landing gear that fold
  back at impact), plus walk/trot and headbutt curves retargeted onto a
  Rigify-generated quadruped. The Rigify headbutt drives only the `spine_fk` chain:
  `head`/`neck` pose bones exist on the Basic Quadruped metarig but move zero deform
  bones, so posing them is dead motion.
- **`--hind-lead-l` / `--hind-lead-r` on the walk cycle.** Swing amplitude is
  symmetric, so more forward reach always bought an equally bigger backward kick.
  These add a static per-side bias after the cosine, shifting a leg's swing range
  forward without changing its span.
- **RigNet inference on Apple Silicon**, via a patch to the vendored checkout plus
  glue that drives its five-network pipeline on our own model ids. Spike is paused,
  not concluded — see `docs/progress/2026-08-21-rignet-spike.md`.
- **Reusable Blender scene helpers** for the dungeon-stage lane: append a rigged
  character into the live scene, inspect a scene or unopened `.blend`, frame an orbit
  camera, and bake a named Action's frame sequence at the locked stage angle.

### Fixed
- **TRELLIS recovery checkpoints now exist before decoding starts.** Upstream
  `pipeline.run(return_latent=True)` still decoded before returning its latents, so a
  decoder crash could erase an hour-long sampling run even with Debug enabled. The
  wrapper now postpones that built-in decode, checkpoints the sampled latents first, and
  performs one decode instead of two. Failed web-UI runs retain the checkpoint even when
  Debug is off; successful non-debug runs remove it after the GLB has been written.
- **An image with alpha is not necessarily an image that was cut out.** The TRELLIS
  wrapper gated on "does any pixel have alpha < 255", which two transparent letterbox
  bars satisfy while the subject still sits on an opaque backdrop. `preprocess_image`
  keeps every opaque pixel, so the backdrop was reconstructed as geometry: a ~45-minute
  run at resolution 1024 ending in a slab behind the subject. The wrapper now also
  measures the outer border ring and refuses an uncut image up front, naming the
  measurement and offering `--allow-uncut` for a subject that genuinely reaches the
  frame edge. Across this repo's own assets the split is total — every real cutout
  scores 0.0%, the one uncut image scored 39%.
- **The web UI now rejects an uncut image at upload**, before a job is created, with the
  same measurement in the message. It imports the wrapper's helper rather than restating
  the rule, because the original bug came from the UI and the wrapper each keeping their
  own idea of "has alpha". If the check cannot run (no numpy in the server interpreter) the
  upload proceeds and the wrapper refuses it at run start instead.
- **A failed generation now says why in the browser.** The error banner reported
  `generator exited with code 1` while the real explanation -- an alpha refusal, a missing
  weight, a traceback -- sat unread in the log tail. The job now walks back past the
  progress chatter and surfaces the generator's own last words, keeping the exit code as a
  separate field.
- **Quadruped joint markers were mirrored, and four were missing.** Every `*_L`
  marker sat at x<0.5 and every `*_R` at x>0.5, so the rig's left leg was the
  character's right — caught by eye on the Tempest Ram. `blender_build_rig.py` also
  referenced four `*_toe` markers the table never defined, crashing the rig build the
  first time the pipeline ran end to end on a non-fox character. The hind mid-leg
  joint is now `stifle` rather than `knee`, matching the front limb's naming, and the
  armature is `QuadRig` rather than `FoxRig`.
- **`rigify_walk_pose.sample()` accepted degenerate frame counts**, raising
  `ZeroDivisionError` at zero and returning two frames of nonsense at one. It now
  raises `ValueError`, matching both sibling pose modules.

### Added
- **Rig Review room with deform/fit skeleton separation.** Inspect tapered deform bones,
  search their hierarchy, lower mesh opacity, toggle x-ray rendering, and optionally load a
  fingerprint-verified `.rig.json` fit skeleton mapped in armature-local coordinates. Select
  and drag fit joints in the viewport, edit precise positions, mirror paired changes,
  undo/reset corrections, and download the revised sidecar for Blender rebind. A matching
  prepared `.blend` can be submitted directly to a queued headless Blender rebind; progress
  covers Rigify regeneration, voxel weight transfer, and export, then the replacement GLB
  is loaded automatically with downloadable artifacts.
- **Animate room for rigged GLB/GLTF inspection.** Load a bound character, inspect its
  bone/skinned-mesh/clip inventory, toggle the skeleton, play or scrub embedded animation
  clips, switch back to the bind pose, and control loop playback in the browser.
- **Click-to-inspect deform bones in Animate.** Always-visible joint markers can be selected
  without mistaking an orbit drag for a click; the inspector shows hierarchy plus immutable
  bind and live pose transforms while clips play.
- **Generate-page jobs now survive the server dying.** All job state (subprocess handle,
  event log) lived only in the web server's process memory, so if `viewer/serve.py` itself
  crashed or was closed mid-run — which happened twice on 2026-08-20, once as a silent
  death and once as a false "stuck" alarm that turned out to be a slow-but-healthy run —
  there was nothing on disk to say a job was in flight, and its detached subprocess
  (`start_new_session=True`, so Cancel can `killpg` it independently) could be left running
  as an untracked ghost. Each job now writes `<job-dir>/pid` the moment its subprocess
  starts; on the next server startup, `_reconcile_orphaned_jobs` finds any leftover pid
  files, kills whichever processes are still alive, and annotates that job's `run.log`
  either way so it stops trailing off silently. A clean shutdown (Ctrl-C, `kill`) now also
  kills the active job's process group before exiting, via new `SIGTERM`/`SIGINT` handlers
  in `serve.py` — previously only `SIGINT` was even caught, and neither one touched the
  child.

### Changed
- **Xiong's Hunyuan3D-MLX shape+paint port moved from `vendor/hunyuan-mlx-paint`
  (git-ignored) into this repo's tracked tree at `hunyuan_mlx/`.** It's MIT-licensed code,
  so cloning this repo alone now gets it; only `weights/` (git-ignored) needs a separate
  download, via the new `hunyuan_mlx/download_weights.py` (Hugging Face). The two patch
  scripts that used to reapply fixes to the git-ignored vendor copy
  (`scripts/patch_hunyuan_xiong_shape_deps.py`,
  `scripts/patch_hunyuan_paint_occlusion_fill.py`) are retired — their fixes are just part
  of the tracked source now. dgrauet's shape stage (`vendor/hunyuan-mlx`, used by the
  hybrid backend) stays vendored on purpose: it's Tencent-licensed *code*, not just
  weights, and a fresh A/B against Xiong's 2.0 shape stage (2026-08-19) confirmed it's
  still the cleanest shape available, so the hybrid backend is kept.
- **`hunyuan-mlx-xiong` Generate-page backend now exposes model choice** (2.1 / 2.0 /
  2.0-turbo, default 2.0) instead of hardcoding 2.1. Benchmarked 2026-08-19: 2.0 is
  fastest-to-clean-result and Xiong's own recommended pick; 2.1 was never Xiong's
  recommendation (weaker DINOv2-large conditioner). See `docs/hunyuan-mlx-recipes.md`.

### Fixed
- **Setup panel showed all Hunyuan3D-MLX (Xiong, full pipeline) shape weights as missing,
  even when downloaded.** `_hunyuan_xiong_readiness()`'s `weights` field was a flat
  `{name: bool}` dict; the frontend indexes into it expecting `{label, present, human}`
  objects (the shape every other backend uses). A JS boolean has no `.present`/`.label`
  property, so the panel always took the "missing" branch and rendered the model name as
  the literal string `"undefined"`. Confirmed on this repo's real weights: all three
  models (2.1, 2.0, 2.0-turbo — 13.7 GB / 4.6 GB / 4.6 GB) were actually on disk the whole
  time.
- **Generate mode's alpha-transparency check silently blamed the image when Pillow wasn't
  installed.** `image_has_transparent_alpha()`'s bare `except Exception` caught a missing
  Pillow import the same as a genuinely opaque image, so on any interpreter without Pillow
  every upload failed the check — "no transparent alpha foreground" — regardless of
  whether the image had real transparency. Confirmed on `leather_satchel.png`: alpha range
  0–255, but the server's own interpreter had no PIL at all. Now raises a clear,
  actionable error instead of a wrong 422. Quick start updated to set up a small venv with
  Pillow for exactly this reason — a bare `pip install Pillow` outside a venv refuses to
  run at all on Homebrew Python.
- **Generate page showed no progress at all during Hunyuan's shape stage.**
  `_hunyuan_parse_line` only recognized paint-stage print lines plus a single
  `"shape generated"` completion marker for the *entire* shape stage — the shape
  pipeline's own `[denoise] i/n`, `[vae] grid...`, `[mesh]...` progress lines were logged
  as raw text but never turned into progress events, so the browser sat at 0% for the
  whole shape stage (seconds to tens of minutes depending on model/settings) before
  jumping straight to 100%. Found via a real web-UI test run. Now maps shape-stage denoise
  steps, VAE decode, and mesh extraction to incremental `phase: "shape"` progress.
- **Two "patchy" weight-wiring workarounds in Hunyuan's paint stage, closed properly**
  now that the code is ours to edit rather than an untouchable vendored blob. (1) The
  `weights/dinov2-giant` symlink is gone — `run_paint_pbr.py` and
  `test_pbr_parity.py` now load DINOv2 directly from where it actually ships
  (`weights/hunyuan3d-paintpbr-v2-1/dinov2/`). (2) RealESRGAN super-res weights
  (`weights/realesrgan/rrdbnet.npz`) had no documented source or reproducible conversion;
  `hunyuan_mlx/paint/scripts/convert_realesrgan.py` now fetches the official
  `xinntao/Real-ESRGAN` release and converts it — verified bit-identical to the
  previously-undocumented file already in place.
- **Hunyuan paint-stage texture tear on concave geometry** (inner thigh, armpit, ear
  folds) — present on both Hunyuan backends since they share the same paint code. The old
  `MeshRender.inpaint()` filled camera-occluded texels by grabbing the nearest
  already-painted texel in flat 2D UV-atlas space; xatlas packs unrelated 3D regions next
  to each other on that flat sheet, so occluded creases got filled with an unrelated
  chart's color. Root-caused by measuring true camera occlusion directly (7.8% of surface
  texels invisible from all 6 fixed views, clustered into ~7 localized regions — a real
  occlusion signature, not rasterizer noise). Fixed via `MeshRender.inpaint_occlusion_aware()`,
  which fills occluded-but-in-chart texels from their nearest neighbor in 3D surface space
  instead. Verified end-to-end on a real asset.

### Added
- **New Generate-page backend: Hunyuan3D-MLX (Xiong, full pipeline)**, alongside the existing
  dgrauet-shape + Xiong-paint hybrid (now labeled explicitly as such in the dropdown so the
  two aren't confused). New `scripts/hunyuan_mlx_xiong_generate.py` chains ZimengXiong's own
  shape stage (`vendor/hunyuan-mlx-paint/python/shape`, a separate venv/weights from the
  hybrid's dgrauet shape stage) into the same paint stage the hybrid already uses — one
  author, one repo, end to end. Exposes shape-stage quantization (`quantize=8` by default)
  since ZimengXiong's shape stage runs full-precision by default, which measured ~48 minutes
  for one shape-only run versus dgrauet's ~5 minutes; the quantized default is unbenchmarked
  for speed as of this writing. Details and caveats in `docs/info_and_credits.md` and the
  Generate page's Credits & Info tab.
- **`docs/info_and_credits.md`** — an elaborated, editable Markdown counterpart to the
  in-app Credits & Info tab.
- **`docs/progress/`** — a home for targeted, curated writeups going forward, as opposed to
  the raw investigation logs (see Changed, below).
- **Generate page now drives all three backends** (TRELLIS.2 clean port, SF3D, Hunyuan3D-MLX)
  instead of only TRELLIS. `viewer/generate_api.py` gained a `BackendSpec` registry
  (interpreter, wrapper, settings validation, progress parsing, and readiness are all
  per-backend) so the job runner, SSE progress stream, and setup-status check dispatch by
  backend id instead of being hardcoded to one. New `scripts/hunyuan_mlx_generate.py` chains
  dgrauet's shape stage, a `fast_simplification` remesh, and ZimengXiong's paint stage
  (bridging their two separate venvs) into one CLI, mirroring `trellis_space_generate.py`'s
  shape — the exact recipe (octree_resolution=512, ≤500k-face decimation) validated
  end-to-end on 2026-08-18. The paint stage's seed is now configurable (`PAINT_SEED` env var)
  instead of hardcoded. Job output folders are now named `<image>__<backend>__<timestamp>`
  (or a user-supplied label) instead of an opaque UUID, so a batch of generate-page runs
  stays legible without manual renaming. The ComfyUI Hunyuan path was evaluated and dropped —
  all three "Mac ComfyUI" candidates found still ship Tencent's unmodified CUDA-only
  `custom_rasterizer`, which cannot build on macOS at all.
- **`scripts/mark_asset.py`** — an append-only register of human verdicts on generated
  assets (`output/verdicts.jsonl`). The provenance sidecar records source art, settings and
  output but never whether the result was any good, so a render that looked right could not
  be traced back to the GLB that produced it. Keyed by content hash because the interesting
  derived assets have no sidecar and get renamed; snapshots the forensic measurements beside
  the verdict so it accumulates into the fine-tuning dataset described in
  `docs/training-trellis.md`; and records whether the judgement was made backface-culled,
  since a double-sided verdict cannot distinguish a solid mesh from a hollow one.
- **`scripts/restore_pbr_material.py`** — re-attaches the metallicRoughness map that
  `--material-mode matte` orphaned, on assets already on disk. `matte` only ever rewrote the
  GLB's JSON chunk, so the 3072² map is still in every file we shipped, merely unreferenced;
  restoring it is a JSON edit rather than a regeneration. Also restores `metallicFactor: 1.0`
  (in glTF the factor multiplies the texture — restoring the map while leaving the factor at
  0.0 changes nothing) and turns `doubleSided` off to match the reference. Verified on the
  moss fox: the orphaned texture has an all-zero red channel and G/B distributions matching
  the Hugging Face reference's own MR map.
- **`scripts/glb_forensics.py`** — dumps what a GLB actually contains (PBR channels present,
  `doubleSided`, texture sizes, boundary vs non-manifold edges, winding, signed volume,
  edge-length CV) so a reference asset from a hosted demo can be diffed against ours
  instead of judged by eye. Reads the glTF JSON chunk directly rather than through a mesh
  library, because loaders normalise materials — the very thing being inspected.
- **`docs/hunyuan-eval-2026-08-13.md`** — Hunyuan3D evaluated from first principles, with
  every claim graded MEASURED / READ / CLAIMED. Records that upstream Hunyuan3D has been
  unmaintained since October 2025, that the "CUDA-blocked paint stage" was a build-system
  problem, and that a dev's April port notes are pinned to a diffusers release that is now
  two versions stale with the two most output-affecting fixes coupled to it.

### Changed
- **The old `docs/` tree (60 files: `docs/legacy/` plus every dated session-investigation
  doc) is no longer tracked.** It was our own working notes, not something a user of this
  repo needs, and it had accumulated broken cross-references as things moved. It now lives
  in an untracked, gitignored `journal/` folder (still on disk locally, still in git history
  before this commit — nothing was deleted, only untracked). `docs/` is being rebuilt as a
  smaller, curated, tracked folder going forward (see Added, above); `CLAUDE.md` and
  `README.md` had their now-dead `docs/...` links removed or replaced with inline summaries.
- **`viewer/` model panes now use image-based studio lighting instead of a 3-point rig.**
  The three directional lights (borrowed from `scripts/blender_stage.py`'s diagnostic rig)
  gave asymmetric, harshly-shadowed results that didn't match how Blender's Material
  Preview/LookDev viewport actually lights an object — that viewport uses a studio HDRI
  environment map, not lamps. Added `vendor/environments/RoomEnvironment.js` (ported from
  three.js's own example) and bake it per-renderer with `PMREMGenerator` into
  `scene.environment`, with only a faint hemisphere light left for ambient fill.
- **`--material-mode` now defaults to `pbr`, not `matte`.** `matte` discarded TRELLIS's
  metallic-roughness map and pinned the factors flat, so every organic asset shipped with no
  specular response under any light. Measuring our maps against the Hugging Face reference
  shows they match closely — moss fox roughness 0.765 / metallic 0.412 against the
  reference's 0.784 / 0.384, Flicker 0.396 / 0.000 against 0.404 / 0.004 — so TRELLIS was
  producing exactly what the reference implementation ships and we were deleting it on
  export. Judged backface-culled on Flicker: eye reflections return and the body gains
  surface variation. `matte` remains available.
- `restore_pbr_material.py --roughness-scale` multiplies the roughness map for subjects that
  still read duller than their source art.

### Fixed
- **`hunyuan-mlx-xiong`'s remesh step crashed on any mesh over the 300k-face decimation
  target** (`scripts/patch_hunyuan_xiong_shape_deps.py`). `run_remesh()`'s
  `import fast_simplification` had never actually succeeded — the package isn't in vendor's
  own `pyproject.toml` (upstream never decimates) and nothing installed it into
  `vendor/hunyuan-mlx-paint/python/shape/.venv`, the venv the wrapper is invoked with. Went
  unnoticed because no prior run had crossed the threshold. Re-apply after every bootstrap;
  `vendor/` is git-ignored.
- **Clean TRELLIS.2 port now produces GLBs end-to-end on Apple Silicon.** The decode→GLB
  bake was blocked by cumesh Metal simplify crashing on ~20M-face meshes. The clean-port
  wrapper (`vendor/upstream-audit-worktree/scripts/trellis_space_generate.py`) now CPU
  pre-caps the decoded mesh with `fast_simplification` — in a subprocess (the C extension
  crashes in any process that imported o_voxel's Metal/OpenCV deps), with verify-and-retry
  (its output is nondeterministically corrupt above ~20M input faces) and a post-filter for
  the residual corrupt indices that segfaulted mtlbvh's BVH build — hands `to_glb` CPU
  tensors, frees the 4B pipeline before the bake, and caches the decoded mesh so
  `--from-decode` re-bakes without the model or a re-decode. First assets: Lucian,
  controller, Flicker (Flicker geometrically matches the HF demo control). See
  `docs/MPS-BAKE-FIXES-2026-08-15.md`.
- **`viewer/serve.py` imports `generate_api` robustly.** The sibling import only resolved
  when run as a script; importlib-loaded by the test suite it broke collection.
- **The 200,000-face cap that was destroying 94% of every decode**
  (`scripts/patch_trellis_face_cap.py`). The Mac port pre-simplified the decoded mesh —
  ~3.2 million triangles — down to 200k with a crude decimator *before* o_voxel's
  postprocess, so hole filling, non-manifold repair, simplification, UV unwrapping and the
  texture bake all ran on wreckage. This was the cause of the crazed, cracked surfaces. It
  also made `bake_target_faces` **inert above 200k**: 300,000 and 3,000,000 both produced
  ~197k faces. Lifting it gives 290,662 faces, no crash, and no crazing. Re-apply after
  every bootstrap; `vendor/` is git-ignored.
- **Meshes shipped inside-out** (`scripts/fix_winding.py`, wired into the TRELLIS backend
  via `TrellisOptions.fix_winding`). Generated assets had inconsistent face winding and
  frequently negative signed volume (-0.02369 on Flicker). glTF materials are double-sided
  by default so previews looked fine, but backface-culled — as every game engine renders —
  the asset was hollow. This also means previously reported "see-through hole" and tear
  percentages were substantially counting flipped faces, not missing geometry.

### Changed
- **`docs/self-inflicted-damage.md` is the new entry point** for mesh-quality work. It
  documents both defects above, how the official TRELLIS.2 HuggingFace demo exposed them as
  a control group, and which earlier conclusions are withdrawn — notably "painted markings
  become geometry" (the demo carves no grooves from the same artwork) and "do not raise
  `bake_target_faces`". `docs/baseline.md` carries a banner: its method stands, its numbers
  were measured on damaged meshes.

### Added
- **A source-vs-render comparison** (`scripts/compare_to_source.py`). Renders an asset from
  a camera matched to its source image and lays out source / textured / culled grey /
  silhouette overlay. Every other metric here measures the mesh against itself and so
  cannot see a dead texture or a thin marking. Angles are fixed per subject: Flicker 130,
  Snag 95, fox 210. See `docs/baseline.md`.
- **`soften_markings.py --protect`** — a mask of regions to leave alone. Softening treats
  every dark region as flat paint, which is wrong for darkness that is *shading of real
  geometry*: lightening Flicker's ear hollows made the generator build a membrane that
  tore. With the ears protected, see-through holes fall from 2.67% to 1.07% of body area
  across eight angles, with no angle worse than baseline.
- **Marking projection** (`scripts/project_markings.py`). Paints the source's markings back
  onto a generated texture after they have been softened out of the conditioning image.
  Samples per texel from interpolated projected coordinates, derives the mask by comparing
  the two conditioning images, and transfers the marking as a ratio so the artwork's own
  lighting is not baked in.
- **Re-unwrap and retopology bakes** (`scripts/blender_reunwrap_bake.py`,
  `scripts/blender_retopo_bake.py`). Both work; both are negative results, kept so the
  measurements are not repeated.

### Changed
- **The tear metric is a diagnostic, not a gate.** It cannot see a dead texture, a missing
  sheen or a thin marking, and Flicker's score halved while the mesh visibly got worse.
  Judge with the four-panel comparison instead. `docs/finishing.md` carries a banner.
- **`docs/baseline.md` is the current state of Flicker, Snag and the fox**, all measured the
  same way on 2026-08-12, and supersedes older per-experiment notes where they disagree.

### Fixed
- **The Snag's flat eye was self-inflicted.** `material_mode: matte` strips metalness
  entirely, so a wet eyeball has no material to sit on; grading cannot restore it. Restore
  gloss with the existing eye mask first, then grade.
- **Most of the Snag's apparent tearing is flipped faces**, not missing geometry —
  Recalculate Outside removes nearly all of it.

### Added
- **A tear metric that gates post-processing** (`scripts/ribbon_metric.py`). The share of
  faces touching an open edge: 0% is closed, 1-3% is a surface with tears, and the
  thorn-knot Snag measures **40.9%** — a mesh of ribbons two or three triangles wide, which
  no repair can fix. Measured across the library to set the gate empirically: Flicker 3.1%
  (the asset judged best by eye), moss fox 14.7%, Snag 40.9%. **Necessary but not
  sufficient** — both SF3D assets score a perfect 0.0% and are unusable, so it may reject
  an asset but never accept one.
- **A finishing layer for generated assets** (`scripts/surface_detail.py`,
  `scripts/blender_bake_ao.py`, `scripts/feature_mask.py`). Generated assets arrive with no
  surface at all: TRELLIS emits one flat roughness for the whole subject. This derives a
  normal and roughness map from the albedo, bakes contact-scale ambient occlusion from the
  geometry, and can mask a single feature — an eye — to make it glossy. See
  `docs/finishing.md`.
- **Feature masking from a render** — locate a feature in a rendered image, raycast back
  onto the mesh, and rasterise the hit faces' UVs into a mask. Colour cannot do this: after
  grading, a hue threshold for the Snag's eye shatters into 155 fragments.
- `scripts/visibility_cull.py` — deletes faces never observed from outside. Works as
  specified and does **not** fix the shattering, for a reason worth keeping: anything
  visible in a render is by definition seen by the cull.
- `scripts/soften_markings.py` — reduces the contrast of flat painted markings in a
  conditioning image, protecting genuinely dark features such as eyes.
- `scripts/lift_lightness.py` — brightens an albedo without shifting hue or saturation.
  Prefer fixing the lighting; this is the second choice.
- `docs/finishing.md`, plus a "How to use this repo" section in the README covering all
  seven pipeline steps and a proposed schema-v2 `finishing` manifest block.
- `docs/second-opinion-snag-mesh.md` and `docs/handoff-to-worklings-coder.md` — two
  independent reviews of the shattered mesh and the evidence exchanged with them.

### Fixed
- The visibility cull no longer destroys the material. It had replaced the mesh's materials
  with the face-ID shader and exported without restoring them, shipping correct UVs and no
  albedo.
- `lift_lightness` scales linear RGB rather than LAB's L channel. The first version claimed
  to preserve hue and saturation while doing the opposite — holding a/b fixed while raising
  L desaturates, measured at 13% loss. A test caught it.

### Changed
- **The recipe is per-subject and human-judged.** Bark wants matte with strong derived
  relief; glazed ceramic wants gloss and *no* relief, because an albedo-derived normal map
  turns painted markings into dents. Ambient occlusion is the only step that transferred
  between subjects unchanged — it is measured from geometry, while normal and roughness are
  inferred from paint.
- **The albedo transform is not constant across subjects**, so there is no single global
  inverse. The Snag's highlights are crushed; Flicker's shadows are. Grade strength is
  chosen per subject off a rendered lineup.


### Fixed
- Documented that the see-through holes on detailed subjects are **zero-thickness
  sheets, not tears**, and that a Blender Solidify pass closes every one of them:
  pangolin 97.82 → 0.00, moss fox 126.58 → 0.00, monolith 44.78 → 0.00 (hole perimeter
  relative to the mesh diagonal). Costs roughly 4x the faces. This supersedes the
  art-direction rule recorded earlier the same day, which said detailed surfaces should
  be avoided; they need thickening, not avoiding. See `docs/open-questions.md` §1d.

### Added
- Provenance now records `software.pipeline_revision` — this repository's commit and
  whether the working tree was dirty — alongside the existing `backend_revision`. The
  patches that change TRELLIS's behaviour live in this repo, so the backend SHA alone
  never identified the code that produced an asset. Two runs with identical recorded
  parameters could behave differently with nothing in the sidecar to show it: the
  clockwork pangolin generated 2026-08-02 declares `bake_target_faces: 200000`, but the
  commit that made that value take effect on Metal landed five days later.
- Repository guide (`CLAUDE.md`) with layout, commit conventions, and changelog rules.
- `docs/` folder with an index and an architecture overview.
- This changelog.
- TRELLIS material normalization: exported GLBs are rewritten to render as an
  opaque, matte surface (`alphaMode` → `OPAQUE`, `metallicFactor` → 0, the
  metallic-roughness texture dropped), fixing the transparent/mirror-shard look
  while leaving geometry and the baked albedo untouched. On by default; opt out
  with `--trellis-raw-material` (or `"normalize_material": false` in a manifest).
  Recorded in provenance as `material_normalized`.
- TRELLIS material mode (`--trellis-material-mode {matte,pbr}`, or `"material_mode"`
  in a manifest). Both modes force `alphaMode` to `OPAQUE`; `matte` (default) also
  drops metalness for organic subjects, while `pbr` keeps the baked
  metallic-roughness so genuinely metallic subjects (brass, chrome) keep their
  sheen. Recorded in provenance as `material_mode`.
- Blender preview script `--env {dark,studio}` option. `dark` (default) is the
  near-black world that flatters matte assets; `studio` lifts the world and enables
  ray-traced reflections so metallic (`pbr`) assets preview with real sheen.

- `scripts/colour_match_albedo.py`, which grades a generated GLB's baked albedo
  toward the colour of its source concept art. TRELLIS renders the moss fox a cool
  grass green where the concept is a warm yellow-olive (the source leads red over
  green by +17, the bake by -20). The correction runs in CIE LAB and touches only
  the a/b chroma channels, leaving lightness alone, so hue moves without flattening
  the cream-versus-green structure — the concept art is lit and the albedo is not,
  so their lightness legitimately differs. `--strength` scales the correction.

- `scripts/remove_loose_parts.py`, which drops disconnected junk from a generated
  mesh while preserving UVs and the baked texture. On the hero fox it removes 688
  components totalling 5,604 faces, taking connected components from 226 to 3.
- `scripts/classify_thickness.py`, which measures local thickness by ray casting.
  Recorded as a **failed** approach to deriving solid-vs-foliage labels without a
  painted mask: on the moss fox the tail measures thicker than the legs, so no
  threshold separates them. Kept for the negative result.
- `scripts/blender_render_asset.py --culled` and `--recalc-normals`. `--culled`
  renders plain grey with backface culling — what SceneKit and RealityKit actually
  show, where a textured `doubleSided` render hides holes entirely.
- Brute-force UV packing, on by default. `scripts/patch_ovoxel_pack_options.py`
  teaches `o_voxel.postprocess.to_glb` to forward `xatlas_pack_charts_kwargs` (which
  `cumesh`'s `uv_unwrap` already accepted), and `scripts/patch_trellis_quality.py`
  adds `--uv-brute-force-packing` / `--no-uv-brute-force-packing`. Measured on the
  hero fox through the real Metal path, atlas coverage goes 52.90% → 58.76% for one
  extra second on 101k faces — no geometry change, no regeneration. The generator
  inspects `to_glb`'s signature first, so an unpatched or reinstalled `o_voxel`
  warns and packs the old way rather than failing at bake time.

### Fixed
- **Hole filling no longer destroys the texture.** `scripts/fill_holes.py` welded by
  position and exported the welded mesh, collapsing the vertices glTF splits at every
  UV seam, so its output had no UVs and no material. It now welds only to locate
  boundaries and appends patches against the original vertex indices, leaving existing
  geometry and the baked texture untouched. Its own boundary-edge report is also fixed;
  counting on raw indices measured UV islands, not geometry.
- `bake_target_faces` is now honoured on the Metal bake path. The patch that
  introduced the option only rewrote the CPU fallback's budget line, so every
  Metal-accelerated run (that is, every run on Apple Silicon) silently pinned the
  mesh at a hardcoded 200,000 faces and ignored the manifest. The 200,000 remains
  as a ceiling — it guards against an `mtlbvh` crash on large meshes — so only
  lower requests are honoured.
- Blender preview script (`scripts/blender_render_asset.py`) no longer double-rotates
  imported glTF assets (the importer already converts Y-up to Z-up), which had laid
  meshes face-down, and now clears the default startup Cube/Light/Camera so they
  cannot occlude the asset or hijack the active camera.
- Blender preview script now starts each render from a clean slate, removing every
  object and collection left in a long-lived session (by an earlier render or other
  tooling, regardless of naming) so nothing interpenetrates or occludes the new asset.

## [0.1.0] - 2026-08-02

### Added
- CLI (`pipeline.py`) with three backends: SF3D (`--fast`), Hunyuan3D via ComfyUI
  (`--quality`), and TRELLIS.2 (`--trellis`).
- Manifest-driven runs (schema v1) with pre-generation license policy validation.
- Provenance sidecars recording input/output hashes, license classification,
  component licenses, package versions, and backend revision.
- License-class output foldering and the TRELLIS BRIA-disable guardrail.
- Bootstrap and patch scripts for the vendored backends; Blender render helper.
- pytest coverage for provenance and the ComfyUI client.
