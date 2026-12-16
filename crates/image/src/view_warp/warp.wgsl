// The warp of an 8-bit photo through a pinhole view (parallaxcraft-image, view_warp/gpu.rs):
// the rules of `warp::warp_rows` (centre rule, footprint subdivided by the Jacobian and each
// sub-pixel mapped itself, bilinear reads of usable pixels only, support fraction) with the
// mapping of `PinholeView::source_sample` (the view ray through the physical frame or fisheye
// model, the analytic Jacobian), in f32. The same order of sub-pixels and of the four bilinear
// neighbours as the CPU path. No NaN carries a meaning: validity is its own flag.

struct Params {
    // The photo and the view raster.
    sw: u32,
    sh: u32,
    ow: u32,
    oh: u32,
    // The first output row of this pass, its rows, the model (0 frame, 1 fisheye), and the
    // first output row of the output buffer.
    row0: u32,
    rows: u32,
    model: u32,
    base: u32,
    // The physical calibration: the affine terms, the valid radius (model units), the principal
    // point in pixels, the distortion terms.
    f: f32,
    b1: f32,
    b2: f32,
    radius: f32,
    ppx: f32,
    ppy: f32,
    k1: f32,
    k2: f32,
    k3: f32,
    k4: f32,
    p1: f32,
    p2: f32,
    p3: f32,
    p4: f32,
    pad0: f32,
    pad1: f32,
    // The view: fx, fy, principal point in pixels.
    vfx: f32,
    vfy: f32,
    vppx: f32,
    vppy: f32,
    // The rows of Aᵀ, from the view frame to the physical camera frame.
    at0: vec4<f32>,
    at1: vec4<f32>,
    at2: vec4<f32>,
}

@group(0) @binding(0) var<uniform> p: Params;
// RGBA8, one word per pixel: r | g << 8 | b << 16 | usable << 24.
@group(0) @binding(1) var<storage, read> photo: array<u32>;
// The linear value of each sRGB byte (`warp::srgb_to_linear`).
@group(0) @binding(2) var<storage, read> table: array<f32>;
// Per output pixel: the three linear bands and the support.
@group(0) @binding(3) var<storage, read_write> out_values: array<f32>;
// Per output pixel: 1 valid, 2 low support, 4 subdivided.
@group(0) @binding(4) var<storage, read_write> out_flags: array<u32>;

const MAX_SUBDIVISION: f32 = 16.0;
const SUBDIVIDE_ABOVE: f32 = 1.25;
const MIN_SUPPORT: f32 = 0.5;

// The mapping of one output position.
struct Sample {
    pos: vec2<f32>,
    // ∂(source)/∂(output), rows.
    j0: vec2<f32>,
    j1: vec2<f32>,
    ok: bool,
}

var<private> acc: vec3<f32>;
var<private> usable_weight: f32;

fn sample(x: f32, y: f32) -> Sample {
    var s: Sample;
    s.ok = false;
    let v = vec3<f32>((x - p.vppx) / p.vfx, (y - p.vppy) / p.vfy, 1.0);
    let q = vec3<f32>(dot(p.at0.xyz, v), dot(p.at1.xyz, v), dot(p.at2.xyz, v));
    // The model coordinates and their rows ∂(x, y)/∂(X, Y, Z).
    var mx: f32;
    var my: f32;
    var dx: vec3<f32>;
    var dy: vec3<f32>;
    if (p.model == 0u) {
        if (!(q.z > 0.0)) {
            return s;
        }
        mx = q.x / q.z;
        my = q.y / q.z;
        if (mx * mx + my * my > p.radius * p.radius) {
            return s;
        }
        dx = vec3<f32>(1.0 / q.z, 0.0, -mx / q.z);
        dy = vec3<f32>(0.0, 1.0 / q.z, -my / q.z);
    } else {
        let rho = sqrt(q.x * q.x + q.y * q.y);
        if (rho == 0.0 && q.z == 0.0) {
            return s;
        }
        let theta = atan2(rho, q.z);
        if (theta > p.radius) {
            return s;
        }
        let n2 = rho * rho + q.z * q.z;
        // s = θ/ρ and g = (ds/dρ)/ρ; the series near the axis (wider than the CPU's: f32).
        var sc: f32;
        var g: f32;
        if (q.z > 0.0 && rho < 0.05 * q.z) {
            let u2 = (rho / q.z) * (rho / q.z);
            sc = (1.0 - u2 / 3.0 + u2 * u2 / 5.0 - u2 * u2 * u2 / 7.0) / q.z;
            g = (-2.0 / 3.0 + 4.0 * u2 / 5.0 - 6.0 * u2 * u2 / 7.0) / (q.z * q.z * q.z);
        } else {
            sc = theta / rho;
            g = (q.z / n2 - sc) / (rho * rho);
        }
        mx = sc * q.x;
        my = sc * q.y;
        dx = vec3<f32>(sc + g * q.x * q.x, g * q.x * q.y, -q.x / n2);
        dy = vec3<f32>(g * q.x * q.y, sc + g * q.y * q.y, -q.y / n2);
    }
    // The distortion and its Jacobian (`Lens::distort`).
    let r2 = mx * mx + my * my;
    let radial = 1.0 + r2 * (p.k1 + r2 * (p.k2 + r2 * (p.k3 + r2 * p.k4)));
    let radial_r2 = p.k1 + r2 * (2.0 * p.k2 + r2 * (3.0 * p.k3 + r2 * 4.0 * p.k4));
    let tangential = 1.0 + r2 * (p.p3 + r2 * p.p4);
    let tangential_r2 = p.p3 + 2.0 * r2 * p.p4;
    let tx = p.p1 * (r2 + 2.0 * mx * mx) + 2.0 * p.p2 * mx * my;
    let ty = p.p2 * (r2 + 2.0 * my * my) + 2.0 * p.p1 * mx * my;
    let xd = mx * radial + tangential * tx;
    let yd = my * radial + tangential * ty;
    let dtx_dx = 6.0 * p.p1 * mx + 2.0 * p.p2 * my;
    let dtx_dy = 2.0 * p.p1 * my + 2.0 * p.p2 * mx;
    let dty_dx = 2.0 * p.p2 * mx + 2.0 * p.p1 * my;
    let dty_dy = 6.0 * p.p2 * my + 2.0 * p.p1 * mx;
    let j00 = radial + 2.0 * mx * mx * radial_r2 + 2.0 * mx * tangential_r2 * tx + tangential * dtx_dx;
    let j01 = 2.0 * mx * my * radial_r2 + 2.0 * my * tangential_r2 * tx + tangential * dtx_dy;
    let j10 = 2.0 * mx * my * radial_r2 + 2.0 * mx * tangential_r2 * ty + tangential * dty_dx;
    let j11 = radial + 2.0 * my * my * radial_r2 + 2.0 * my * tangential_r2 * ty + tangential * dty_dy;
    let fx = p.f + p.b1;
    s.pos = vec2<f32>(p.ppx + xd * fx + yd * p.b2, p.ppy + yd * p.f);
    // ∂(u, v)/∂(X, Y, Z), then through ∂(X, Y, Z)/∂(view pixel) = Aᵀ · diag(1/fx, 1/fy).
    let n00 = fx * j00 + p.b2 * j10;
    let n01 = fx * j01 + p.b2 * j11;
    let n10 = p.f * j10;
    let n11 = p.f * j11;
    let r0 = n00 * dx + n01 * dy;
    let r1 = n10 * dx + n11 * dy;
    let c0 = vec3<f32>(p.at0.x, p.at1.x, p.at2.x) / p.vfx;
    let c1 = vec3<f32>(p.at0.y, p.at1.y, p.at2.y) / p.vfy;
    s.j0 = vec2<f32>(dot(r0, c0), dot(r0, c1));
    s.j1 = vec2<f32>(dot(r1, c0), dot(r1, c1));
    s.ok = true;
    return s;
}

// Adds the bilinear sample at q: the usable weight and the weighted values.
fn bilinear(q: vec2<f32>) {
    // Far outside, every neighbour is outside (and no float-to-int conversion overflows).
    if (!(q.x > -2.0 && q.y > -2.0 && q.x < f32(p.sw) + 1.0 && q.y < f32(p.sh) + 1.0)) {
        return;
    }
    let x0 = floor(q.x);
    let y0 = floor(q.y);
    let fx = q.x - x0;
    let fy = q.y - y0;
    let weights = array<f32, 4>((1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy);
    for (var k = 0u; k < 4u; k = k + 1u) {
        let w = weights[k];
        let sx = i32(x0) + i32(k & 1u);
        let sy = i32(y0) + i32(k >> 1u);
        if (w <= 0.0 || sx < 0 || sy < 0 || sx >= i32(p.sw) || sy >= i32(p.sh)) {
            continue;
        }
        let t = photo[u32(sy) * p.sw + u32(sx)];
        if ((t >> 24u) == 0u) {
            continue;
        }
        usable_weight = usable_weight + w;
        acc = acc + w * vec3<f32>(table[t & 255u], table[(t >> 8u) & 255u], table[(t >> 16u) & 255u]);
    }
}

fn subdivision(l: f32) -> f32 {
    if (!(l <= 1.0e6)) {
        return MAX_SUBDIVISION;
    }
    if (l <= SUBDIVIDE_ABOVE) {
        return 1.0;
    }
    return clamp(ceil(l), 1.0, MAX_SUBDIVISION);
}

@compute @workgroup_size(8, 8, 1)
fn warp(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = p.row0 + id.y;
    if (x >= p.ow || id.y >= p.rows || y >= p.oh) {
        return;
    }
    let o = (y - p.base) * p.ow + x;
    out_values[4u * o] = 0.0;
    out_values[4u * o + 1u] = 0.0;
    out_values[4u * o + 2u] = 0.0;
    out_values[4u * o + 3u] = 0.0;
    out_flags[o] = 0u;
    let fxo = f32(x);
    let fyo = f32(y);
    let c = sample(fxo, fyo);
    if (!c.ok) {
        return;
    }
    // The centre rule: the source pixel that holds the position is inside and usable.
    let hx = floor(c.pos.x + 0.5);
    let hy = floor(c.pos.y + 0.5);
    if (!(hx >= 0.0 && hy >= 0.0 && hx < f32(p.sw) && hy < f32(p.sh))) {
        return;
    }
    if ((photo[u32(hy) * p.sw + u32(hx)] >> 24u) == 0u) {
        return;
    }
    let nx = subdivision(length(vec2<f32>(c.j0.x, c.j1.x)));
    let ny = subdivision(length(vec2<f32>(c.j0.y, c.j1.y)));
    var flags = 0u;
    if (nx != 1.0 || ny != 1.0) {
        flags = 4u;
    }
    acc = vec3<f32>(0.0);
    usable_weight = 0.0;
    if (nx == 1.0 && ny == 1.0) {
        bilinear(c.pos);
    } else {
        for (var ky = 0.0; ky < ny; ky = ky + 1.0) {
            let oy = fyo + (ky + 0.5) / ny - 0.5;
            for (var kx = 0.0; kx < nx; kx = kx + 1.0) {
                let ox = fxo + (kx + 0.5) / nx - 0.5;
                let m = sample(ox, oy);
                if (m.ok) {
                    bilinear(m.pos);
                }
            }
        }
    }
    let support = usable_weight / (nx * ny);
    if (usable_weight <= 0.0 || support < MIN_SUPPORT) {
        out_flags[o] = flags | 2u;
        return;
    }
    let v = acc / usable_weight;
    out_values[4u * o] = v.x;
    out_values[4u * o + 1u] = v.y;
    out_values[4u * o + 2u] = v.z;
    out_values[4u * o + 3u] = support;
    out_flags[o] = flags | 1u;
}
