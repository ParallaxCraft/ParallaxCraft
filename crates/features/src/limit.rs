//! The feature limit: "at most N features per image", exact, by a capped equal grid quota
//! (plans/fv/sparse.md §5.2 row "Even spread of points"; Brown, Szeliski, Winder 2005 for the
//! idea of an even spread).
//!
//! For a limit N ≥ 1: g × g cells with g = max(1, ⌊√(N ÷ 8)⌋); a key point at (x, y) of a
//! w × h image is in cell (⌊x·g ÷ w⌋, ⌊y·g ÷ h⌋), clamped. When the image has at most N key
//! points, all are kept. Else the largest equal quota q whose capped sum Σ min(q, count) does
//! not pass N is given to every cell, and the rest goes one key point at a time to the cells
//! that still have key points, in row-major cell order, repeated until N is reached. Inside a
//! cell the highest responses are kept, with the lower feature id first on equal responses. A
//! limit of 0 keeps all key points.

/// The default limit of an image (plans/fv/sparse.md §5.2, Proposal): `per_mpx` key points per
/// megapixel of the full image (a step setting, default [`DEFAULT_PER_MPX`]), rounded down, at
/// least [`DEFAULT_FLOOR`], at most [`DEFAULT_CAP`].
pub fn default_limit(width: u32, height: u32, per_mpx: u64) -> u64 {
    let pixels = u128::from(width) * u128::from(height);
    let n = pixels * u128::from(per_mpx) / 1_000_000;
    u64::try_from(n).unwrap_or(u64::MAX).clamp(DEFAULT_FLOOR, DEFAULT_CAP)
}

/// The default rate of the default limit: key points per megapixel.
pub const DEFAULT_PER_MPX: u64 = 1_000;

/// The floor of the default limit: it binds below 8 MP. Measured on `synthetic-ring24` at full
/// size (pxc-dt93): 4,000 key points a photo of 1.9 MP left the camera centres 1.5 times as far
/// from the truth as 8,000; more than 8,000 gave nothing further.
pub const DEFAULT_FLOOR: u64 = 8_000;
/// The stated fixed cap of the default limit.
pub const DEFAULT_CAP: u64 = 40_000;

/// The grid size of a limit.
pub fn grid_size(limit: u64) -> u64 {
    // ⌊√(N ÷ 8)⌋ in integers.
    let target = limit / 8;
    let mut g = (target as f64).sqrt() as u64;
    while g * g > target {
        g -= 1;
    }
    while (g + 1) * (g + 1) <= target {
        g += 1;
    }
    g.max(1)
}

/// The indices of the key points to keep, ascending. `points` holds (x, y, response) by
/// feature id.
pub fn select(points: &[(f32, f32, f32)], width: u32, height: u32, limit: u64) -> Vec<usize> {
    let n = points.len();
    if limit == 0 || n as u64 <= limit {
        return (0..n).collect();
    }
    let g = grid_size(limit) as usize;
    let cell = |v: f32, size: u32| -> usize {
        if v.is_nan() || v <= 0.0 {
            return 0;
        }
        let c = (f64::from(v) * g as f64 / f64::from(size.max(1))).floor() as usize;
        c.min(g - 1)
    };
    let mut cells: Vec<Vec<usize>> = vec![Vec::new(); g * g];
    for (id, &(x, y, _)) in points.iter().enumerate() {
        cells[cell(y, height) * g + cell(x, width)].push(id);
    }
    for c in &mut cells {
        // Highest response first; the lower feature id first on a tie.
        c.sort_by(|a, b| points[*b].2.total_cmp(&points[*a].2).then(a.cmp(b)));
    }
    let capped = |q: usize| -> u64 { cells.iter().map(|c| c.len().min(q) as u64).sum() };
    let largest = cells.iter().map(Vec::len).max().unwrap_or(0);
    // The largest q in 0..=largest with capped(q) ≤ limit (capped is non-decreasing).
    let (mut lo, mut hi) = (0usize, largest);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if capped(mid) <= limit { lo = mid } else { hi = mid - 1 }
    }
    let mut take: Vec<usize> = cells.iter().map(|c| c.len().min(lo)).collect();
    let mut rest = limit - capped(lo);
    while rest > 0 {
        let mut gave = false;
        for (t, c) in take.iter_mut().zip(&cells) {
            if rest == 0 {
                break;
            }
            if *t < c.len() {
                *t += 1;
                rest -= 1;
                gave = true;
            }
        }
        if !gave {
            break;
        }
    }
    let mut kept: Vec<usize> = cells.iter().zip(&take).flat_map(|(c, t)| c[..*t].iter().copied()).collect();
    kept.sort_unstable();
    kept
}
