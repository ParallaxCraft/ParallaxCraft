// `fusion.group`, second run (gpu/mod.rs): each node writes its groups and their images at the
// places the prefix sum gave it (nodes[i].z, nodes[i].w, global). A node that overflows writes
// nothing: the CPU fills its places.

// Per group: its offset from the node, its weight; its unit normal; node, first entry, images,
// support (global indices); per entry: image | SUPPORTED.
@group(0) @binding(7) var<storage, read_write> gpos: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> gnorm: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> ginfo: array<vec4<u32>>;
@group(0) @binding(10) var<storage, read_write> entries: array<u32>;

fn emit_entry(at: u32, image: u32) {
    entries[at - u.base.z] = image;
}

fn emit_group(at: u32, node: u32, p: vec3<f32>, weight: f32, n: vec3<f32>, first: u32, count: u32) {
    let g = at - u.base.y;
    gpos[g] = vec4<f32>(p, weight);
    gnorm[g] = vec4<f32>(n, 0.0);
    ginfo[g] = vec4<u32>(node, first, count, 0u);
}

@compute @workgroup_size(64)
fn group_write(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= pc.count) {
        return;
    }
    _ = make_groups(pc.first + id.x);
}
