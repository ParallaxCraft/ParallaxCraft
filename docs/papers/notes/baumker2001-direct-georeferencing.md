# Bäumker, Heimes, New calibration and computing method for direct georeferencing of image and scanner data using the position and angular data of an hybrid inertial navigation system (OEEPE Workshop on Integrated Sensor Orientation, 2001)

- **DOI:** none · **Link:** https://www.eurosdr.net/sites/default/files/uploaded_files/eurosdr_publication_ndeg_43.pdf (workshop volume, OEEPE Official Publication 43, Heipke, Jacobsen, Wegmann (eds.), Hannover; the paper is on pp. 197 to 212; some bibliographies date the volume 2002) · **Open copy:** the same volume
- **Areas:** georef · **Used by:** `plans/fv/sparse.md` §5.6 (observations row: camera angles and lever-arm offsets, M8) · **Reference facts:** SB-125, SB-126 (the reference app's angle and lever-arm handling, as context)
- **Reference code:** none known.

## What it does

Defines how the attitude angles of an inertial navigation system (INS, aviation convention) become the camera rotation of a photogrammetric block, and how to calibrate the small mounting rotation (misalignment, boresight) between the INS body frame and the camera. The calibration is an adjustment against a test flight with a bundle-adjusted block.

## Method

1. Frames: body b (x forward, y right, z down), navigation n (north, east, down), earth-fixed e, photogrammetric image B and terrain E. Vectors move between them by orthogonal matrices; the INS angles roll φ, pitch θ and heading ψ give C^n_b = R_z(ψ) R_y(θ) R_x(φ) (order: roll first). Two fixed axis-flip matrices relate b to B and n to E, because the photogrammetric axes point differently.
2. Lever arm: an offset measured in the body frame, r^b, is rotated to r^n = C^n_b r^b before it is added to the positions.
3. For each exposure, the matrix from image to terrain system is built from the INS angles and the geographic position (a tangent-plane terrain frame with the origin at the block centre is recommended, to avoid meridian convergence and earth-curvature corrections), then the photogrammetric angles (ω, φ, κ, with the order of rotations of the adjustment program) are extracted from its elements.
4. Misalignment: the camera sees a body frame b* rotated slightly from b by small angles (e_x, e_y, e_z); as they are small (the paper says below about 3°), a differential rotation matrix I + [e]ₓ is inserted in the chain. For accuracy better than 0.1° it must be calibrated.
5. Calibration: fly the camera-plus-INS over a test area with surveyed control, adjust the block photogrammetrically to get ω, φ, κ per photo, then solve for the three constants e from all photos: each of the nine matrix elements of "photogrammetric rotation = INS chain with misalignment" gives one equation per photo; the stacked normal equations give e, and the residuals give a quality figure.

## What we take

M8 adds camera-angle and lever-arm observations to the adjustment (`plans/fv/sparse.md` §5.6). From this paper we take the chain of frames and the lever-arm rule (offset in the body frame, rotated to the navigation frame), and the idea of a small constant boresight rotation as an estimated parameter. We depart on two points: an angle observation is a residual on the rotation group, not three Euler residuals, so there is no singularity (the plan notes that the reference app uses one residual per Euler angle, SB-125); and the misalignment is estimated inside the bundle adjustment, not in a separate step after it.

## Pitfalls

- Angle conventions differ between INS vendors, adjustment programs (BLUH, PATB) and the reference app; the order and sign must be an explicit, tested input.
- The small-angle form of the misalignment matrix is an approximation; for larger angles use the exact rotation.
- Meridian convergence and earth curvature must be handled whenever the terrain frame is a map projection.
