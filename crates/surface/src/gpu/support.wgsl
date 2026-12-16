// The support vote of the candidate patches of C8 on the GPU, the kernel `surface.support`
// (parallaxcraft-surface, gpu/support.rs; plans/speed.md §S4 "C8 surface"): `support::vote` of
// one patch against the filtered map of one physical image. Put after maps.wgsl (bind group 1):
// map m is image m, and its query frame is the voxel offset inside the tile (x_map = R·k + t).
// Each sample of the patch gets the evidence class of the depth stage's test (map_evidence, with
// the voxel size as the radius of a sample and the patch normal); the vote is integer logic on
// the classes.

struct Support {
    sizes: vec4<u32>,    // patches, images, 0, 0
    rules: vec4<f32>,    // the radius of a sample (the voxel size), 0, 0, 0
}

struct Pass {
    first: u32,          // the first patch of the pass
    count: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> vote_rules: Support;
@group(0) @binding(1) var<uniform> pc: Pass;
// Per patch: its first sample and its sample count (0: a patch with no area, no vote).
@group(0) @binding(2) var<storage, read> ranges: array<vec2<u32>>;
// Per patch: its unit normal in the internal frame, towards positive distance.
@group(0) @binding(3) var<storage, read> normals: array<vec4<f32>>;
// The samples: voxel offsets inside the tile.
@group(0) @binding(4) var<storage, read> samples: array<vec4<f32>>;
// Per image: the rows of the rotation internal frame → view frame.
@group(0) @binding(5) var<storage, read> rotations: array<vec4<f32>>;
// Per patch and image (image fastest): NEITHER, SUPPORTS or CONTRADICTS.
@group(0) @binding(6) var<storage, read_write> votes: array<u32>;

const NEITHER: u32 = 0u;
const SUPPORTS: u32 = 1u;
const CONTRADICTS: u32 = 2u;

// Dispatch: (patches of the pass / 64, images, 1).
@compute @workgroup_size(64, 1, 1)
fn vote(@builtin(global_invocation_id) id: vec3<u32>) {
    let m = id.y;
    if (id.x >= pc.count || m >= vote_rules.sizes.y) {
        return;
    }
    let p = pc.first + id.x;
    let range = ranges[p];
    var result = NEITHER;
    let mv = maps[m];
    if (mv.size.z != 0u && range.y > 0u) {
        let n = normals[p].xyz;
        let nm = vec3<f32>(dot(rotations[3u * m].xyz, n), dot(rotations[3u * m + 1u].xyz, n), dot(rotations[3u * m + 2u].xyz, n));
        var support = 0u;
        var contra = 0u;
        for (var i = 0u; i < range.y; i++) {
            let k = samples[range.x + i].xyz;
            let x = vec3<f32>(dot(mv.r0.xyz, k) + mv.r0.w, dot(mv.r1.xyz, k) + mv.r1.w, dot(mv.r2.xyz, k) + mv.r2.w);
            let e = map_evidence(m, x, nm, vote_rules.rules.x);
            if (e.kind == AGREE) {
                if (e.normal_ok) {
                    support += 1u;
                } else {
                    contra += 1u;
                }
            } else if (e.kind == SEE_THROUGH) {
                contra += 1u;
            }
        }
        if (contra > 0u) {
            result = CONTRADICTS;
        } else if (2u * support > range.y) {
            result = SUPPORTS;
        }
    }
    votes[p * vote_rules.sizes.y + m] = result;
}
