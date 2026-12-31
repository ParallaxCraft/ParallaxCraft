//! The reduced camera system as an operator, never formed (plans/fv/sparse.md §5.6 "The large
//! problem"; Agarwal et al. 2010 §4; Wu et al. 2011), and the preconditioned conjugate gradients
//! that solve it (Saad 2003, §9.2).
//!
//! The reduced system of one damped linearisation is `S = Uλ − E Vλ⁻¹ Eᵀ`: `Uλ` the camera and
//! sensor blocks of the normal matrix with the damping, `Vλ` the damped point blocks, `E` the
//! blocks that couple a point to a camera or a sensor ([`crate::lm::Normal`]). A product `S x`
//! takes, per point, `Eᵀ x` of its blocks and a solve with the Cholesky factor of its damped
//! block (factored once per damping value: triangular solves, no inverse), then per node the
//! sum of `E` times those point values; with `Uλ x` beside it. The right-hand side
//! (`−g + E Vλ⁻¹ g_p`) and the preconditioner come from the same linearisation, the same damping
//! and the same blocks. The preconditioner of the solves is the two-level one of
//! [`crate::precond`] ([`Operator::strengthen`]); block Jacobi (the diagonal blocks of `S`, each
//! a Cholesky factor) stands in where that one does not factor. A shared sensor is a node of its
//! own: it is never eliminated as if it belonged to one camera.
//!
//! Every sum runs in a stated order that does not depend on the threads (D24): a point sums its
//! blocks in block order; a node sums its points in point order, in chunks of a stated number of
//! points, the chunks in chunk order; the dot products of the iteration run on one thread in
//! index order.
//!
//! Memory: per point its factor (6 values) and one 3-vector of the product; per node its
//! diagonal block and its factor (at most 13 × 13 each); per pair of a point and a node its
//! index (8 bytes); the vectors of the iteration (five of the reduced size). No matrix of the
//! reduced size is held.

use nalgebra::{DVector, Matrix3, Vector3};
use rayon::prelude::*;

use crate::lm::Normal;
use crate::precond::{Plan, Preconditioner};
use crate::problem::{Layout, Problem};

/// The pairs of a node summed by one task (each node's pairs in point order). No result
/// depends on it.
const GATHER_CHUNK: usize = if cfg!(test) { 7 } else { 4096 };
/// The points of one task of the point pass.
const POINT_TASK: usize = if cfg!(test) { 5 } else { 4096 };

/// A node of the reduced system: a camera with unknowns or a sensor with free terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Node {
    Camera(usize),
    Sensor(usize),
}

/// The nodes of the reduced system of one layout and, per node, its point blocks. The same for
/// every linearisation of a solve.
pub(crate) struct Nodes {
    pub node: Vec<Node>,
    /// Per node: its first reduced unknown and its width.
    pub offset: Vec<usize>,
    pub width: Vec<usize>,
    /// Per camera node: its pose unknowns, the first of its width.
    pub pose_width: Vec<usize>,
    /// The camera nodes come first: this many.
    pub cameras: usize,
    /// The reduced unknowns of the camera nodes: `0..camera_unknowns` (the sensors' terms
    /// follow, [`Layout`]).
    pub camera_unknowns: usize,
    /// Per node: (point, global block index) of each of its blocks, by point.
    pub pairs: Vec<Vec<(u32, u32)>>,
    /// The work items of a gather: (node, first pair, end pair).
    items: Vec<(usize, usize, usize)>,
    /// Per sensor: its camera nodes' cameras, in camera order.
    pub sensor_cameras: Vec<Vec<usize>>,
    /// Per camera: its sensor.
    camera_sensor: Vec<usize>,
    /// Per sensor: its node (`usize::MAX`: no free term).
    sensor_node: Vec<usize>,
    /// The groups of the preconditioner, made at its first use.
    pub plan: std::sync::OnceLock<Plan>,
}

impl Nodes {
    pub(crate) fn new(problem: &Problem, layout: &Layout) -> Self {
        let mut node = Vec::new();
        let mut offset = Vec::new();
        let mut width = Vec::new();
        let mut pose_width = Vec::new();
        let mut node_of_offset = vec![usize::MAX; layout.reduced];
        let mut sensor_cameras = vec![Vec::new(); problem.sensors.len()];
        for (j, cam) in problem.cameras.iter().enumerate() {
            if layout.camera_width[j] > 0 {
                node_of_offset[layout.camera_offset[j]] = node.len();
                node.push(Node::Camera(j));
                offset.push(layout.camera_offset[j]);
                width.push(layout.camera_width[j]);
                pose_width.push(layout.pose_width[j]);
                sensor_cameras[cam.sensor].push(j);
            }
        }
        let cameras = node.len();
        for (s, free) in layout.sensor_free.iter().enumerate() {
            if !free.is_empty() {
                node_of_offset[layout.sensor_offset[s]] = node.len();
                node.push(Node::Sensor(s));
                offset.push(layout.sensor_offset[s]);
                width.push(free.len());
            }
        }
        let pb = &layout.point_blocks;
        let mut pairs: Vec<Vec<(u32, u32)>> = vec![Vec::new(); node.len()];
        for p in 0..pb.start.len() - 1 {
            for b in pb.of(p) {
                let n = node_of_offset[pb.offset[b] as usize];
                if n != usize::MAX {
                    pairs[n].push((p as u32, b as u32));
                }
            }
        }
        let mut items = Vec::new();
        for (n, list) in pairs.iter().enumerate() {
            let mut at = 0;
            loop {
                let end = (at + GATHER_CHUNK).min(list.len());
                items.push((n, at, end));
                if end == list.len() {
                    break;
                }
                at = end;
            }
        }
        // The layout puts every camera's unknowns before the sensors' terms.
        let camera_unknowns = layout.sensor_offset.first().copied().unwrap_or(layout.reduced);
        let camera_sensor = problem.cameras.iter().map(|c| c.sensor).collect();
        let mut sensor_node = vec![usize::MAX; problem.sensors.len()];
        for (n, kind) in node.iter().enumerate() {
            if let Node::Sensor(s) = *kind {
                sensor_node[s] = n;
            }
        }
        Self {
            node,
            offset,
            width,
            pose_width,
            cameras,
            camera_unknowns,
            pairs,
            items,
            sensor_cameras,
            camera_sensor,
            sensor_node,
            plan: std::sync::OnceLock::new(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.node.len()
    }

    /// The node of the sensor of a camera node; `None` for a sensor node, and for a sensor
    /// without a free term.
    pub(crate) fn sensor_of(&self, n: usize) -> Option<usize> {
        match self.node[n] {
            Node::Camera(j) => Some(self.sensor_node[self.camera_sensor[j]]).filter(|&s| s != usize::MAX),
            Node::Sensor(_) => None,
        }
    }

    /// The entries of the block of `U` of a node with itself, undamped.
    pub(crate) fn own_block<'n>(
        &self,
        normal: &'n Normal,
        n: usize,
    ) -> Box<dyn Fn(usize, usize) -> f64 + 'n> {
        match self.node[n] {
            Node::Camera(j) => {
                let m = &normal.cam[j];
                Box::new(move |r, q| m[(r, q)])
            }
            Node::Sensor(s) => {
                let m = &normal.sensor[s];
                Box::new(move |r, q| m[(r, q)])
            }
        }
    }
}

/// The Cholesky factor of a symmetric positive definite 3 × 3 block: `l00, l10, l11, l20, l21,
/// l22`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Chol3([f64; 6]);

impl Chol3 {
    pub(crate) fn new(m: &Matrix3<f64>) -> Option<Self> {
        let d0 = m[(0, 0)];
        if !(d0 > 0.0 && d0.is_finite()) {
            return None;
        }
        let l00 = d0.sqrt();
        let l10 = m[(1, 0)] / l00;
        let l20 = m[(2, 0)] / l00;
        let d1 = m[(1, 1)] - l10 * l10;
        if !(d1 > 0.0 && d1.is_finite()) {
            return None;
        }
        let l11 = d1.sqrt();
        let l21 = (m[(2, 1)] - l20 * l10) / l11;
        let d2 = m[(2, 2)] - l20 * l20 - l21 * l21;
        if !(d2 > 0.0 && d2.is_finite()) {
            return None;
        }
        Some(Self([l00, l10, l11, l20, l21, d2.sqrt()]))
    }

    /// `L⁻¹ b`.
    #[inline]
    pub(crate) fn lower(&self, b: &Vector3<f64>) -> Vector3<f64> {
        let [l00, l10, l11, l20, l21, l22] = self.0;
        let y0 = b.x / l00;
        let y1 = (b.y - l10 * y0) / l11;
        let y2 = (b.z - l20 * y0 - l21 * y1) / l22;
        Vector3::new(y0, y1, y2)
    }

    /// `(L Lᵀ)⁻¹ b`.
    #[inline]
    pub(crate) fn solve(&self, b: &Vector3<f64>) -> Vector3<f64> {
        let [l00, l10, l11, l20, l21, l22] = self.0;
        let y = self.lower(b);
        let x2 = y.z / l22;
        let x1 = (y.y - l21 * x2) / l11;
        let x0 = (y.x - l10 * x1 - l20 * x2) / l00;
        Vector3::new(x0, x1, x2)
    }

    /// `L⁻¹ b` of the first `w` columns of `b` in place (`b[k][q]`: entry `k` of column `q`).
    #[inline]
    pub(crate) fn lower_columns(&self, b: &mut [[f64; 13]; 3], w: usize) {
        let [l00, l10, l11, l20, l21, l22] = self.0;
        let [b0, b1, b2] = b;
        for ((x, y), z) in b0.iter_mut().zip(b1).zip(b2).take(w) {
            *x /= l00;
            *y = (*y - l10 * *x) / l11;
            *z = (*z - l20 * *x - l21 * *y) / l22;
        }
    }
}

/// In-place Cholesky of a row-major `w × w` block (lower triangle); `false` when it is not
/// positive definite.
pub(crate) fn chol_block(m: &mut [f64], w: usize) -> bool {
    for j in 0..w {
        let mut d = m[j * w + j];
        for k in 0..j {
            d -= m[j * w + k] * m[j * w + k];
        }
        if !(d > 0.0 && d.is_finite()) {
            return false;
        }
        let d = d.sqrt();
        m[j * w + j] = d;
        for i in j + 1..w {
            let mut s = m[i * w + j];
            for k in 0..j {
                s -= m[i * w + k] * m[j * w + k];
            }
            m[i * w + j] = s / d;
        }
    }
    true
}

/// `y ← L⁻¹ y` with a factored block (lower, row-major `w × w`).
pub(crate) fn lower_solve(l: &[f64], w: usize, y: &mut [f64]) {
    for r in 0..w {
        let mut s = y[r];
        for m in 0..r {
            s -= l[r * w + m] * y[m];
        }
        y[r] = s / l[r * w + r];
    }
}

/// `y ← L⁻ᵀ y` with a factored block.
pub(crate) fn upper_solve(l: &[f64], w: usize, y: &mut [f64]) {
    for r in (0..w).rev() {
        let mut s = y[r];
        for m in r + 1..w {
            s -= l[m * w + r] * y[m];
        }
        y[r] = s / l[r * w + r];
    }
}

/// Why the operator of a linearisation cannot be formed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unformed {
    /// The (damped) block of this point is not positive definite.
    Point(usize),
    /// The diagonal block of this node of the reduced system is not positive definite.
    Node(usize),
}

/// The reduced system of one linearisation at one damping value.
pub(crate) struct Operator<'a> {
    pub layout: &'a Layout,
    pub normal: &'a Normal,
    nodes: &'a Nodes,
    /// The damping added to each reduced unknown (`λ` times its damping diagonal; zero
    /// undamped).
    pub damp: Vec<f64>,
    /// Per point: the factor of its damped block (`None`: no observation).
    pub factors: Vec<Option<Chol3>>,
    /// Per node: its diagonal block of `S` (row-major, full) and that block's factor.
    pub diagonal: Vec<Vec<f64>>,
    factor: Vec<Vec<f64>>,
    /// The two-level preconditioner ([`Self::strengthen`]); `None`: block Jacobi.
    strong: Option<Preconditioner<'a>>,
}

/// The damping of an operator: `lambda` times the damping diagonals of the reduced unknowns
/// and of the points.
pub(crate) struct Damping<'d> {
    pub lambda: f64,
    pub reduced: &'d DVector<f64>,
    pub points: &'d [Vector3<f64>],
}

impl<'a> Operator<'a> {
    /// The operator at the given damping; `None` for the undamped system.
    pub(crate) fn new(
        (layout, normal, nodes): (&'a Layout, &'a Normal, &'a Nodes),
        damping: Option<Damping<'_>>,
    ) -> Result<Self, Unformed> {
        let points = normal.v.len();
        let damp: Vec<f64> = match &damping {
            Some(d) => d.reduced.iter().map(|r| d.lambda * r).collect(),
            None => vec![0.0; layout.reduced],
        };
        let factors: Vec<Result<Option<Chol3>, usize>> = (0..points)
            .into_par_iter()
            .with_min_len(POINT_TASK)
            .map(|p| {
                if layout.by_point.of(p).is_empty() {
                    return Ok(None);
                }
                let v = match &damping {
                    Some(d) => normal.v[p] + Matrix3::from_diagonal(&(d.points[p] * d.lambda)),
                    None => normal.v[p],
                };
                Chol3::new(&v).map(Some).ok_or(p)
            })
            .collect();
        let factors: Vec<Option<Chol3>> =
            factors.into_iter().collect::<Result<_, usize>>().map_err(Unformed::Point)?;
        let mut op = Self {
            layout,
            normal,
            nodes,
            damp,
            factors,
            diagonal: Vec::new(),
            factor: Vec::new(),
            strong: None,
        };
        op.diagonal = op.diagonal_blocks();
        let factored: Vec<Option<Vec<f64>>> = op
            .diagonal
            .par_iter()
            .zip(&nodes.width)
            .map(|(d, &w)| {
                let mut f = d.clone();
                chol_block(&mut f, w).then_some(f)
            })
            .collect();
        let mut factor = Vec::with_capacity(factored.len());
        for (n, f) in factored.into_iter().enumerate() {
            factor.push(f.ok_or(Unformed::Node(n))?);
        }
        op.factor = factor;
        Ok(op)
    }

    /// Gives the operator its two-level preconditioner ([`crate::precond`]), with `cameras_only`
    /// the one of its camera block alone (then only [`Self::apply_cameras`] is solved with it);
    /// block Jacobi stays where it does not factor.
    pub(crate) fn strengthen(&mut self, problem: &Problem, cameras_only: bool) {
        let plan = self.nodes.plan.get_or_init(|| Plan::new(self.layout, self.nodes));
        self.strong = Preconditioner::new(plan, self, problem, cameras_only);
    }

    /// `λ` with `D⁻¹ ⪯ λ M⁻¹` for the two-level preconditioner `M` of the system it was made for
    /// ([`Preconditioner::bound`]); `None` with block Jacobi.
    pub(crate) fn strong_bound(&self) -> Option<f64> {
        self.strong.as_ref().map(|s| s.bound)
    }

    /// The diagonal block of each node of `S`: its block of `U` with the damping, less
    /// `Σ E Vλ⁻¹ Eᵀ` of its points (full, row-major).
    fn diagonal_blocks(&self) -> Vec<Vec<f64>> {
        let (nodes, normal) = (self.nodes, self.normal);
        let parts: Vec<Vec<f64>> = nodes
            .items
            .par_iter()
            .map(|&(n, a, b)| {
                let w = nodes.width[n];
                let mut m = vec![0.0; w * w];
                for &(p, gb) in &nodes.pairs[n][a..b] {
                    let Some(f) = &self.factors[p as usize] else { continue };
                    let (e, rows) = self.block(gb as usize);
                    // F = L⁻¹ Eᵀ (3 × rows); the block is FᵀF.
                    let mut cols = [Vector3::zeros(); 13];
                    for (r, c) in cols.iter_mut().enumerate().take(rows) {
                        *c = f.lower(&Vector3::new(e[r], e[rows + r], e[2 * rows + r]));
                    }
                    for r in 0..rows {
                        for q in 0..=r {
                            m[r * w + q] += cols[r].dot(&cols[q]);
                        }
                    }
                }
                m
            })
            .collect();
        let mut out: Vec<Vec<f64>> = nodes.width.iter().map(|&w| vec![0.0; w * w]).collect();
        // The chunks of a node in chunk order.
        let mut sums: Vec<Vec<f64>> = nodes.width.iter().map(|&w| vec![0.0; w * w]).collect();
        for (&(n, _, _), part) in nodes.items.iter().zip(parts) {
            for (a, b) in sums[n].iter_mut().zip(part) {
                *a += b;
            }
        }
        for (n, (o, s)) in out.iter_mut().zip(&sums).enumerate() {
            let w = nodes.width[n];
            let own = nodes.own_block(normal, n);
            for r in 0..w {
                for q in 0..=r {
                    let v = own(r, q) - s[r * w + q];
                    o[r * w + q] = v;
                    o[q * w + r] = v;
                }
                o[r * w + r] += self.damp[nodes.offset[n] + r];
            }
        }
        out
    }

    /// The values and rows of the E block of global index `gb`.
    #[inline]
    fn block(&self, gb: usize) -> (&[f64], usize) {
        let pb = &self.layout.point_blocks;
        let rows = pb.rows[gb] as usize;
        let at = pb.values_at[gb];
        (&self.normal.e[at..at + 3 * rows], rows)
    }

    /// The size of the reduced system.
    pub(crate) fn len(&self) -> usize {
        self.layout.reduced
    }

    /// Per point `u_p = Vλ_p⁻¹ (Σ E_bᵀ x_b + extra_p)`; the sensor blocks are skipped when
    /// `cameras_only`.
    fn point_pass(
        &self,
        x: &[f64],
        extra: Option<&[Vector3<f64>]>,
        cameras_only: bool,
        u: &mut [Vector3<f64>],
    ) {
        let pb = &self.layout.point_blocks;
        let limit = if cameras_only { self.nodes.camera_unknowns } else { usize::MAX };
        u.par_iter_mut().with_min_len(POINT_TASK).enumerate().for_each(|(p, up)| {
            let Some(f) = &self.factors[p] else {
                *up = Vector3::zeros();
                return;
            };
            let mut t = extra.map_or_else(Vector3::zeros, |e| e[p]);
            for b in pb.of(p) {
                let o = pb.offset[b] as usize;
                if o >= limit {
                    continue;
                }
                let (e, rows) = self.block(b);
                let xb = &x[o..o + rows];
                for (r, xr) in xb.iter().enumerate() {
                    t.x += e[r] * xr;
                    t.y += e[rows + r] * xr;
                    t.z += e[2 * rows + r] * xr;
                }
            }
            *up = f.solve(&t);
        });
    }

    /// `y_n += sign × Σ E u_p` over the pairs of every node (only camera nodes when
    /// `cameras_only`).
    fn gather(&self, u: &[Vector3<f64>], sign: f64, cameras_only: bool, y: &mut [f64]) {
        let nodes = self.nodes;
        let parts: Vec<[f64; 13]> = nodes
            .items
            .par_iter()
            .map(|&(n, a, b)| {
                let mut acc = [0.0f64; 13];
                if cameras_only && n >= nodes.cameras {
                    return acc;
                }
                for &(p, gb) in &nodes.pairs[n][a..b] {
                    let (e, rows) = self.block(gb as usize);
                    let up = &u[p as usize];
                    for (r, v) in acc.iter_mut().enumerate().take(rows) {
                        *v += e[r] * up.x + e[rows + r] * up.y + e[2 * rows + r] * up.z;
                    }
                }
                acc
            })
            .collect();
        for (&(n, _, _), part) in nodes.items.iter().zip(&parts) {
            let o = nodes.offset[n];
            for (r, v) in part.iter().enumerate().take(nodes.width[n]) {
                y[o + r] += sign * v;
            }
        }
    }

    /// `y = Uλ x` (only the camera rows and columns when `cameras_only`).
    fn apply_u(&self, x: &[f64], cameras_only: bool, y: &mut [f64]) {
        let (nodes, normal, layout) = (self.nodes, self.normal, self.layout);
        let limit = if cameras_only { nodes.cameras } else { nodes.len() };
        let rows: Vec<[f64; 13]> = (0..limit)
            .into_par_iter()
            .map(|n| {
                let mut out = [0.0f64; 13];
                let w = nodes.width[n];
                let o = nodes.offset[n];
                match nodes.node[n] {
                    Node::Camera(j) => {
                        let m = &normal.cam[j];
                        for (r, v) in out.iter_mut().enumerate().take(w) {
                            for q in 0..w {
                                *v += m[(r, q)] * x[o + q];
                            }
                        }
                        let s = nodes.camera_sensor[j];
                        let ws = layout.sensor_free[s].len();
                        if ws > 0 && !cameras_only {
                            let os = layout.sensor_offset[s];
                            let c = &normal.cam_sensor[j];
                            for (r, v) in out.iter_mut().enumerate().take(w) {
                                for q in 0..ws {
                                    *v += c[(r, q)] * x[os + q];
                                }
                            }
                        }
                    }
                    Node::Sensor(s) => {
                        let m = &normal.sensor[s];
                        for (r, v) in out.iter_mut().enumerate().take(w) {
                            for q in 0..w {
                                *v += m[(r, q)] * x[o + q];
                            }
                        }
                        for &j in &nodes.sensor_cameras[s] {
                            let (oc, wc) = (layout.camera_offset[j], layout.camera_width[j]);
                            let c = &normal.cam_sensor[j];
                            for (r, v) in out.iter_mut().enumerate().take(w) {
                                for q in 0..wc {
                                    *v += c[(q, r)] * x[oc + q];
                                }
                            }
                        }
                    }
                }
                for (r, v) in out.iter_mut().enumerate().take(w) {
                    *v += self.damp[o + r] * x[o + r];
                }
                out
            })
            .collect();
        for v in y.iter_mut() {
            *v = 0.0;
        }
        for (n, row) in rows.iter().enumerate() {
            let o = nodes.offset[n];
            y[o..o + nodes.width[n]].copy_from_slice(&row[..nodes.width[n]]);
        }
    }

    /// `y = S x`; `u` holds one 3-vector per point (scratch).
    pub(crate) fn apply(&self, x: &[f64], y: &mut [f64], u: &mut [Vector3<f64>]) {
        self.apply_u(x, false, y);
        self.point_pass(x, None, false, u);
        self.gather(u, -1.0, false, y);
    }

    /// `y = S_cc x` of the camera block (the sensor terms held): `x` and `y` of the full
    /// reduced size, the sensor entries of `x` ignored and of `y` zero.
    pub(crate) fn apply_cameras(&self, x: &[f64], y: &mut [f64], u: &mut [Vector3<f64>]) {
        self.apply_u(x, true, y);
        self.point_pass(x, None, true, u);
        self.gather(u, -1.0, true, y);
    }

    /// The right-hand side `−g + E Vλ⁻¹ g_p`.
    pub(crate) fn rhs(&self, u: &mut [Vector3<f64>]) -> Vec<f64> {
        let mut b: Vec<f64> = self.normal.g.iter().map(|g| -g).collect();
        let zero = vec![0.0; self.layout.reduced];
        self.point_pass(&zero, Some(&self.normal.gp), false, u);
        self.gather(u, 1.0, false, &mut b);
        b
    }

    /// The point steps of a reduced step: `Vλ_p⁻¹ (−g_p − Σ E_bᵀ x_b)`.
    pub(crate) fn points_back(&self, red: &[f64]) -> Vec<Vector3<f64>> {
        let mut u = vec![Vector3::zeros(); self.factors.len()];
        let neg: Vec<f64> = red.iter().map(|v| -v).collect();
        let minus_gp: Vec<Vector3<f64>> = self.normal.gp.iter().map(|g| -g).collect();
        self.point_pass(&neg, Some(&minus_gp), false, &mut u);
        u
    }

    /// `z = M⁻¹ r` with the two-level preconditioner, or block Jacobi without it (camera nodes
    /// only when `cameras_only`; the other entries zero).
    pub(crate) fn precondition(&self, r: &[f64], z: &mut [f64], cameras_only: bool) {
        let nodes = self.nodes;
        if let Some(strong) = &self.strong {
            return strong.apply(nodes, r, z, cameras_only);
        }
        for v in z.iter_mut() {
            *v = 0.0;
        }
        let limit = if cameras_only { nodes.cameras } else { nodes.len() };
        for n in 0..limit {
            let (o, w) = (nodes.offset[n], nodes.width[n]);
            let y = &mut z[o..o + w];
            y.copy_from_slice(&r[o..o + w]);
            lower_solve(&self.factor[n], w, y);
            upper_solve(&self.factor[n], w, y);
        }
    }

    pub(crate) fn nodes(&self) -> &Nodes {
        self.nodes
    }

    pub(crate) fn points(&self) -> usize {
        self.factors.len()
    }
}

/// `aᵀb`, summed in index order on one thread.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// How an inner solve ended (plans/fv/sparse.md §5.6: a target, a cap, finite-value checks and
/// a stagnation rule; reaching the cap is not convergence).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InnerEnd {
    /// The relative residual reached the target.
    Converged,
    /// The cap of iterations was reached first.
    IterationLimit,
    /// The residual made no new low for the stated number of iterations.
    Stagnated,
    /// A search direction of zero or negative curvature: the system is not positive definite.
    NonPositiveCurvature,
    /// A value of the iteration was not finite.
    NotFinite,
}

impl InnerEnd {
    /// A failed inner solve gives no step.
    pub fn failed(self) -> bool {
        matches!(self, InnerEnd::NonPositiveCurvature | InnerEnd::NotFinite)
    }
}

/// What one inner solve did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inner {
    pub end: InnerEnd,
    pub iterations: usize,
    /// The relative residual at the end, in the norm of the preconditioner's inverse:
    /// `√(rᵀM⁻¹r / bᵀM⁻¹b)` (scale-free: the same in every scaling of the unknowns).
    pub relative: f64,
}

/// The stated values of an inner solve.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PcgLimits {
    /// The relative residual target.
    pub target: f64,
    pub max_iterations: usize,
    /// Iterations with no new low of the residual that end the solve as stagnated, at least
    /// (also at least the iterations that reached the lowest so far).
    pub stagnation: usize,
}

/// Preconditioned conjugate gradients from zero for `A x = b` (Saad 2003, Algorithm 9.1), with
/// `apply(x, y)`: `y = A x`, and `precondition(r, z)`: `z = M⁻¹ r`. Gives the last iterate: in
/// exact arithmetic the error in the norm of `A` falls at every step, so it is also the best.
pub(crate) fn pcg(
    mut apply: impl FnMut(&[f64], &mut [f64]),
    precondition: impl Fn(&[f64], &mut [f64]),
    b: &[f64],
    limits: PcgLimits,
) -> (Vec<f64>, Inner) {
    let n = b.len();
    let mut x = vec![0.0; n];
    let mut r = b.to_vec();
    let mut z = vec![0.0; n];
    precondition(&r, &mut z);
    let mut rz = dot(&r, &z);
    let rz0 = rz;
    let end = |end, iterations, rz: f64| Inner { end, iterations, relative: (rz / rz0).max(0.0).sqrt() };
    if !rz0.is_finite() {
        return (x, Inner { end: InnerEnd::NotFinite, iterations: 0, relative: f64::INFINITY });
    }
    if rz0 <= 0.0 {
        // b = 0 (or M⁻¹ not positive on it): x = 0 solves it.
        return (x, Inner { end: InnerEnd::Converged, iterations: 0, relative: 0.0 });
    }
    let target = limits.target * limits.target * rz0;
    let mut p = z.clone();
    let mut q = vec![0.0; n];
    // The lowest residual so far, the iteration that reached it, and the iterations since.
    let (mut best, mut best_at, mut since_best) = (rz, 0usize, 0usize);
    for k in 1..=limits.max_iterations {
        apply(&p, &mut q);
        let pq = dot(&p, &q);
        if !pq.is_finite() {
            return (x, end(InnerEnd::NotFinite, k, rz));
        }
        if pq <= 0.0 {
            return (x, end(InnerEnd::NonPositiveCurvature, k, rz));
        }
        let alpha = rz / pq;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * q[i];
        }
        precondition(&r, &mut z);
        let rz_new = dot(&r, &z);
        if !rz_new.is_finite() {
            return (x, end(InnerEnd::NotFinite, k, rz));
        }
        if rz_new <= target {
            return (x, end(InnerEnd::Converged, k, rz_new));
        }
        // The residual of conjugate gradients does not fall at every step (the error in the
        // norm of `A` does): on an ill-conditioned system it can rise for long stretches and then
        // fall again. So a solve stagnates only when it has gone without a new low for as many
        // iterations as it took to reach its lowest, and at least for the stated window
        // (pxc-773z: a fixed window of 50 ended 159 of 200 inner solves of a corridor of 300
        // images early).
        if rz_new < best {
            (best, best_at, since_best) = (rz_new, k, 0);
        } else {
            since_best += 1;
            if since_best >= limits.stagnation.max(best_at) {
                return (x, end(InnerEnd::Stagnated, k, rz_new));
            }
        }
        let beta = rz_new / rz;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }
    (x, end(InnerEnd::IterationLimit, limits.max_iterations, rz))
}
