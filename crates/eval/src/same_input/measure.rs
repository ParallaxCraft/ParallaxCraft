//! The geometry measures of the same-input rows: nearest points and nearest surface points by
//! a uniform grid, distances in a given unit, and shares within a distance.

use std::collections::HashMap;

use nalgebra::{Matrix3, Vector3};

type V = Vector3<f64>;

/// A uniform grid of buckets over points or triangles: each item is in every bucket its box
/// touches. A query looks only in the buckets within `reach` of the point.
#[derive(Debug)]
pub struct Grid {
    cell: f64,
    buckets: HashMap<[i64; 3], Vec<u32>>,
}

impl Grid {
    fn key(&self, p: &V) -> [i64; 3] {
        [(p.x / self.cell).floor() as i64, (p.y / self.cell).floor() as i64, (p.z / self.cell).floor() as i64]
    }

    fn insert_box(&mut self, lo: &V, hi: &V, item: u32) {
        let (a, b) = (self.key(lo), self.key(hi));
        for x in a[0]..=b[0] {
            for y in a[1]..=b[1] {
                for z in a[2]..=b[2] {
                    self.buckets.entry([x, y, z]).or_default().push(item);
                }
            }
        }
    }

    /// The items of the buckets within `reach` of `p`.
    fn near(&self, p: &V, reach: f64, mut each: impl FnMut(u32)) {
        let (a, b) = (self.key(&(p - V::repeat(reach))), self.key(&(p + V::repeat(reach))));
        for x in a[0]..=b[0] {
            for y in a[1]..=b[1] {
                for z in a[2]..=b[2] {
                    for i in self.buckets.get(&[x, y, z]).into_iter().flatten() {
                        each(*i);
                    }
                }
            }
        }
    }
}

/// Points for nearest-point queries.
#[derive(Debug)]
pub struct Points {
    points: Vec<V>,
    grid: Grid,
}

impl Points {
    pub fn new(points: impl IntoIterator<Item = [f64; 3]>, cell: f64) -> Self {
        let points: Vec<V> = points.into_iter().map(V::from).collect();
        let mut grid = Grid { cell, buckets: HashMap::new() };
        for (i, p) in points.iter().enumerate() {
            grid.insert_box(p, p, i as u32);
        }
        Self { points, grid }
    }

    /// The distance to the nearest point, when one is within `reach`.
    pub fn nearest(&self, p: [f64; 3], reach: f64) -> Option<f64> {
        let p = V::from(p);
        let mut best = f64::INFINITY;
        self.grid.near(&p, reach, |i| best = best.min((self.points[i as usize] - p).norm()));
        (best <= reach).then_some(best)
    }
}

/// A triangle mesh for nearest-surface queries.
#[derive(Debug)]
pub struct Mesh {
    positions: Vec<V>,
    faces: Vec<[u32; 3]>,
    grid: Grid,
}

impl Mesh {
    pub fn new(positions: &[[f64; 3]], faces: &[[u32; 3]], cell: f64) -> Self {
        let positions: Vec<V> = positions.iter().map(|p| V::from(*p)).collect();
        let mut grid = Grid { cell, buckets: HashMap::new() };
        for (i, f) in faces.iter().enumerate() {
            let t = f.map(|k| positions[k as usize]);
            let lo = t[0].inf(&t[1]).inf(&t[2]);
            let hi = t[0].sup(&t[1]).sup(&t[2]);
            grid.insert_box(&lo, &hi, i as u32);
        }
        Self { positions, faces: faces.to_vec(), grid }
    }

    /// The distance to the nearest surface point, when one is within `reach`.
    pub fn nearest(&self, p: [f64; 3], reach: f64) -> Option<f64> {
        self.nearest_face(p, reach).map(|(d, _)| d)
    }

    /// The distance to the nearest surface point and its face, when one is within `reach`.
    pub fn nearest_face(&self, p: [f64; 3], reach: f64) -> Option<(f64, u32)> {
        let p = V::from(p);
        let (mut best, mut face) = (f64::INFINITY, 0);
        self.grid.near(&p, reach, |i| {
            let t = self.faces[i as usize].map(|k| self.positions[k as usize]);
            let d = (crate::surface::closest(&t, &p) - p).norm();
            if d < best {
                (best, face) = (d, i);
            }
        });
        (best <= reach).then_some((best, face))
    }

    /// The plane of the surface near `p`, by area: fitted to the surface within `radius` of the
    /// surface point nearest `p`, faces cut to pieces of at most `step`. None when no surface lies
    /// within `reach`, or when less than half a disc of `radius` does (an edge, a speck: no plane).
    pub fn fit(&self, p: [f64; 3], reach: f64, radius: f64, step: f64) -> Option<Fit> {
        let (_, face) = self.nearest_face(p, reach)?;
        let p = V::from(p);
        let corners = |i: u32| self.faces[i as usize].map(|k| self.positions[k as usize]);
        let foot = crate::surface::closest(&corners(face), &p);
        // A face is in every bucket it touches: each counts once.
        let mut near = Vec::new();
        self.grid.near(&foot, radius, |i| near.push(i));
        near.sort_unstable();
        near.dedup();
        let (mut area, mut first, mut second) = (0.0, V::zeros(), Matrix3::zeros());
        let mut pieces: Vec<[V; 3]> = near.into_iter().map(|i| corners(i).map(|c| c - foot)).collect();
        while let Some([a, b, c]) = pieces.pop() {
            let centre = (a + b + c) / 3.0;
            let size = (a - centre).norm().max((b - centre).norm()).max((c - centre).norm());
            if centre.norm() > radius + size {
                continue;
            }
            if (b - a).norm().max((c - b).norm()).max((a - c).norm()) > step {
                let (ab, bc, ca) = ((a + b) / 2.0, (b + c) / 2.0, (c + a) / 2.0);
                pieces.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]);
            } else if centre.norm() <= radius {
                let w = 0.5 * (b - a).cross(&(c - a)).norm();
                area += w;
                first += centre * w;
                second += centre * centre.transpose() * w;
            }
        }
        if area < 0.5 * std::f64::consts::PI * radius * radius {
            return None;
        }
        let mean = first / area;
        let eigen = (second / area - mean * mean.transpose()).symmetric_eigen();
        let normal: V = eigen.eigenvectors.column(eigen.eigenvalues.imin()).into();
        Some(Fit { distance: (p - foot - mean).dot(&normal), normal })
    }
}

/// The plane of a surface near a point ([`Mesh::fit`]): the point's signed distance to it along
/// its unit normal, whose sign is free.
#[derive(Debug, Clone, Copy)]
pub struct Fit {
    pub distance: f64,
    pub normal: V,
}

/// The depth of a mesh's nearest surface at each pixel centre of a `width × height` raster, row by
/// row (0 where no face covers the pixel): `project` takes a point to its pixel `(u, v)` (pixel
/// centres on whole numbers) and its depth, or `None` behind the camera; a face with a vertex
/// behind the camera is left out. Depth is interpolated as 1/z, which is linear in the image.
pub fn render(
    positions: &[[f64; 3]],
    faces: &[[u32; 3]],
    width: usize,
    height: usize,
    project: impl Fn(&V) -> Option<(f64, f64, f64)>,
) -> Vec<f32> {
    let projected: Vec<Option<(f64, f64, f64)>> = positions.iter().map(|p| project(&V::from(*p))).collect();
    let mut z = vec![f32::INFINITY; width * height];
    for f in faces {
        let [Some(a), Some(b), Some(c)] = f.map(|k| projected[k as usize]) else { continue };
        let area = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
        if area.abs() < 1e-12 {
            continue;
        }
        let x0 = a.0.min(b.0).min(c.0).ceil().max(0.0);
        let x1 = a.0.max(b.0).max(c.0).floor().min(width as f64 - 1.0);
        let y0 = a.1.min(b.1).min(c.1).ceil().max(0.0);
        let y1 = a.1.max(b.1).max(c.1).floor().min(height as f64 - 1.0);
        if x0 > x1 || y0 > y1 {
            continue;
        }
        for y in y0 as usize..=y1 as usize {
            for x in x0 as usize..=x1 as usize {
                let (u, v) = (x as f64, y as f64);
                let wa = ((b.0 - u) * (c.1 - v) - (b.1 - v) * (c.0 - u)) / area;
                let wb = ((c.0 - u) * (a.1 - v) - (c.1 - v) * (a.0 - u)) / area;
                let wc = 1.0 - wa - wb;
                if wa < -1e-9 || wb < -1e-9 || wc < -1e-9 {
                    continue;
                }
                let d = (1.0 / (wa / a.2 + wb / b.2 + wc / c.2)) as f32;
                let o = &mut z[y * width + x];
                if d < *o {
                    *o = d;
                }
            }
        }
    }
    for d in &mut z {
        if !d.is_finite() {
            *d = 0.0;
        }
    }
    z
}

/// The area of a mesh.
pub fn area(positions: &[[f64; 3]], faces: &[[u32; 3]]) -> f64 {
    faces
        .iter()
        .map(|f| {
            let [a, b, c] = f.map(|k| V::from(positions[k as usize]));
            0.5 * (b - a).cross(&(c - a)).norm()
        })
        .sum()
}

/// `n` points spread evenly over the area of a mesh: the k-th lies where the running area of the
/// faces, in their order, passes (k + 1/2) / n of the whole, at the k-th place of a fixed
/// low-discrepancy sequence in that face (Roberts' R2). A share of them is a share of the area,
/// however the mesh splits it into faces: a reduced mesh has few vertices where it is flat. None
/// for a mesh without area.
pub fn even_points(positions: &[[f64; 3]], faces: &[[u32; 3]], n: usize) -> Vec<[f64; 3]> {
    let step = area(positions, faces) / n.max(1) as f64;
    let mut out = Vec::with_capacity(n);
    if !(step.is_finite() && step > 0.0) {
        return out;
    }
    let mut passed = 0.0;
    for f in faces {
        let [a, b, c] = f.map(|k| V::from(positions[k as usize]));
        passed += 0.5 * (b - a).cross(&(c - a)).norm();
        while out.len() < n && (out.len() as f64 + 0.5) * step < passed {
            let k = out.len() as f64;
            let u = (0.5 + k * 0.754_877_666_246_692_8).fract();
            let v = (0.5 + k * 0.569_840_290_998_053_3).fract();
            let (u, v) = if u + v > 1.0 { (1.0 - u, 1.0 - v) } else { (u, v) };
            out.push((a + (b - a) * u + (c - a) * v).into());
        }
    }
    out
}

/// The mean edge length of a mesh.
pub fn mean_edge(positions: &[[f64; 3]], faces: &[[u32; 3]]) -> f64 {
    let mut sum = 0.0;
    for f in faces {
        let [a, b, c] = f.map(|k| V::from(positions[k as usize]));
        sum += (b - a).norm() + (c - b).norm() + (a - c).norm();
    }
    sum / (3 * faces.len().max(1)) as f64
}

/// The connected parts of a mesh: faces joined through shared edges only (the count of our
/// surface products).
pub fn parts(faces: &[[u32; 3]]) -> usize {
    part_sizes(faces).len()
}

/// The faces of each connected part (joined through shared edges), largest first.
pub fn part_sizes(faces: &[[u32; 3]]) -> Vec<u64> {
    let mut size: HashMap<u32, u64> = HashMap::new();
    for root in part_roots(faces) {
        *size.entry(root).or_default() += 1;
    }
    let mut sizes: Vec<u64> = size.into_values().collect();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    sizes
}

/// The area of each connected part (joined through shared edges), largest first.
pub fn part_areas(positions: &[[f64; 3]], faces: &[[u32; 3]]) -> Vec<f64> {
    let mut sum: HashMap<u32, f64> = HashMap::new();
    for (root, f) in part_roots(faces).into_iter().zip(faces) {
        *sum.entry(root).or_default() += area(positions, std::slice::from_ref(f));
    }
    let mut areas: Vec<f64> = sum.into_values().collect();
    areas.sort_unstable_by(|a, b| b.total_cmp(a));
    areas
}

/// The part of each face: one face of its part, the same for every face of the part.
fn part_roots(faces: &[[u32; 3]]) -> Vec<u32> {
    fn find(p: &mut [u32], mut x: u32) -> u32 {
        while p[x as usize] != x {
            p[x as usize] = p[p[x as usize] as usize];
            x = p[x as usize];
        }
        x
    }
    let mut parent: Vec<u32> = (0..faces.len() as u32).collect();
    let mut edge: HashMap<(u32, u32), u32> = HashMap::with_capacity(faces.len() * 3 / 2);
    for (f, t) in faces.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if let Some(g) = edge.insert((a.min(b), a.max(b)), f as u32) {
                let (x, y) = (find(&mut parent, f as u32), find(&mut parent, g));
                parent[x as usize] = y;
            }
        }
    }
    (0..faces.len() as u32).map(|f| find(&mut parent, f)).collect()
}

/// Distances of the queries within `reach`, in `unit`: the median, the 90 % value, and the share
/// of queries within `within` units (a query with nothing within `reach` counts as outside).
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub struct Spread {
    pub median: f64,
    pub p90: f64,
    pub within: f64,
    pub queries: u64,
}

pub fn spread(distances: &[Option<f64>], unit: f64, within: f64) -> Spread {
    let mut d: Vec<f64> = distances.iter().map(|d| d.map_or(f64::INFINITY, |d| d / unit)).collect();
    d.sort_by(f64::total_cmp);
    let at = |q: f64| d.get(((d.len() as f64 - 1.0) * q).round() as usize).copied().unwrap_or(f64::NAN);
    Spread {
        median: at(0.5),
        p90: at(0.9),
        within: d.iter().filter(|x| **x <= within).count() as f64 / d.len().max(1) as f64,
        queries: d.len() as u64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The share of a surface near another does not depend on how its faces split it: a plate
    /// whose left quarter counts as near, as 4 faces, and with 800 of its 840 faces on that
    /// quarter. The share of the vertices does.
    #[test]
    fn even_points_share_the_area_whatever_the_faces() {
        let plate = |columns: &[f64], rows: usize| {
            let mut positions = Vec::new();
            for x in columns {
                positions.extend((0..=rows).map(|r| [*x, r as f64 / rows as f64, 0.0]));
            }
            let mut faces = Vec::new();
            for c in 0..columns.len() - 1 {
                for r in 0..rows {
                    let i = (c * (rows + 1) + r) as u32;
                    let j = i + rows as u32 + 1;
                    faces.extend([[i, j, i + 1], [j, j + 1, i + 1]]);
                }
            }
            (positions, faces)
        };
        let coarse = plate(&[0.0, 1.0, 4.0], 1);
        let columns: Vec<f64> = (0..=20).map(|k| f64::from(k) / 20.0).chain([4.0]).collect();
        let fine = plate(&columns, 20);
        let near = |p: &[[f64; 3]]| p.iter().filter(|p| p[0] <= 1.0).count() as f64 / p.len() as f64;
        for (positions, faces) in [&coarse, &fine] {
            let points = even_points(positions, faces, 10_000);
            assert_eq!(points.len(), 10_000);
            assert!((near(&points) - 0.25).abs() < 1e-3, "{}", near(&points));
        }
        assert!(near(&fine.0) > 0.9 && near(&coarse.0) < 0.7);
        assert!(even_points(&[[0.0; 3]; 3], &[[0, 1, 2]], 10).is_empty());
    }

    /// The grid finds what a search of every item finds, for queries whose nearest item lies in
    /// another bucket than the query (the reach crosses bucket borders), and nothing past `reach`.
    #[test]
    fn grid_search_equals_brute_force() {
        let mut seed = 7u64;
        let mut next = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let positions: Vec<[f64; 3]> = (0..60).map(|_| [next(), next(), next() * 0.2]).collect();
        let faces: Vec<[u32; 3]> = (0..40).map(|i| [i, i + 7, i + 13]).collect();
        let mesh = Mesh::new(&positions, &faces, 0.05);
        let points = Points::new(positions.iter().copied(), 0.05);
        for _ in 0..200 {
            let q = [next(), next(), next() * 0.3];
            let reach = 0.12;
            let brute = faces
                .iter()
                .map(|f| {
                    let t = f.map(|k| V::from(positions[k as usize]));
                    (crate::surface::closest(&t, &V::from(q)) - V::from(q)).norm()
                })
                .fold(f64::INFINITY, f64::min);
            assert_eq!(mesh.nearest(q, reach), (brute <= reach).then_some(brute));
            let brute =
                positions.iter().map(|p| (V::from(*p) - V::from(q)).norm()).fold(f64::INFINITY, f64::min);
            assert_eq!(points.nearest(q, reach), (brute <= reach).then_some(brute));
        }
    }
}
