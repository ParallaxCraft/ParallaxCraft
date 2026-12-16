// Kernel 3 of the C5 depth maps on the GPU (parallaxcraft-mvs, gpu/mod.rs; plans/speed.md §S4):
// the filter's evidence. For each valid sample of the reference estimate (map 0) and each planned
// neighbour estimate (maps 1 to n), the geometric evidence test of `filter::filter` (maps.wgsl)
// with its reprojection in the reference view, and the triangulation angle of a supporting view.
// Out per sample: support bits | contradiction bits << 16, and the bits of the supporting views
// whose angle counts. The vote (integer weights summed in neighbour order), small-region removal
// and the levels stay on the CPU.

struct Query {
    view: vec4<f32>,     // fx, fy, skew, cx of the reference view
    view2: vec4<f32>,    // cy, the reprojection bound in pixels, cos of the smallest angle that counts, 0
    size: vec4<u32>,     // width, height, planned neighbours, 0
}

struct Pass {
    row0: u32,
    rows: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> query: Query;
@group(0) @binding(1) var<uniform> pc: Pass;
@group(0) @binding(2) var<storage, read_write> votes: array<vec2<u32>>;

@compute @workgroup_size(8, 8, 1)
fn evidence(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = pc.row0 + id.y;
    if (x >= query.size.x || id.y >= pc.rows || y >= query.size.y) {
        return;
    }
    let i = y * query.size.x + x;
    votes[i] = vec2<u32>(0u, 0u);
    let s = map_sample(0u, i32(x), i32(y));
    if (!s.ok) {
        return;
    }
    let radius = map_radius(0u, i32(x), i32(y), s.point);
    var support = 0u;
    var contradiction = 0u;
    var angle = 0u;
    for (var j = 0u; j < query.size.z; j++) {
        let m = j + 1u;
        let mv = maps[m];
        if (mv.size.z == 0u) {
            continue;
        }
        let r = mat3x3<f32>(mv.r0.xyz, mv.r1.xyz, mv.r2.xyz);   // columns: the rows of R, so this is Rᵀ
        let t = vec3<f32>(mv.r0.w, mv.r1.w, mv.r2.w);
        let xj = s.point * r + t;      // R·x + t (a vector times a matrix: the product with Rᵀᵀ)
        let nj = s.normal * r;
        let e = map_evidence(m, xj, nj, radius);
        if (e.kind == AGREE) {
            // The measured point back in the reference view, within the bound of the pixel.
            let back = r * (e.measured.point - t);
            var near = false;
            if (back.z > 0.0) {
                let bx = back.x / back.z;
                let by = back.y / back.z;
                let u = query.view.w + query.view.x * bx + query.view.z * by;
                let v = query.view2.x + query.view.y * by;
                let du = u - f32(x);
                let dv = v - f32(y);
                near = sqrt(du * du + dv * dv) <= query.view2.y;
            }
            if (e.normal_ok && near) {
                support = support | (1u << j);
                // The neighbour centre in the reference frame is −Rᵀ·t.
                let centre = -(r * t);
                let a = s.point;
                let b = s.point - centre;
                let na = length(a);
                let nb = length(b);
                if (na > 0.0 && nb > 0.0 && abs(dot(a, b)) / (na * nb) <= query.view2.z) {
                    angle = angle | (1u << j);
                }
            } else {
                contradiction = contradiction | (1u << j);
            }
        } else if (e.kind == SEE_THROUGH) {
            contradiction = contradiction | (1u << j);
        }
    }
    votes[i] = vec2<u32>(support | (contradiction << 16u), angle);
}
