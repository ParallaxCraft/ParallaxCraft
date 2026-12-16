// `fusion.group`, first run (gpu/mod.rs): per node the count of its kept groups and of their
// images, or OVERFLOW; the counts of the nodes made here that the tile owns (`nodes[i].z` is 1:
// this run writes no group, so the node's places are not read) summed (integer sums: no order).

@group(0) @binding(5) var<storage, read_write> counts: array<vec2<u32>>;
// The groups made, the inseparable ones, the outside ones.
@group(0) @binding(6) var<storage, read_write> totals: array<atomic<u32>, 4>;

fn emit_entry(at: u32, image: u32) {}

fn emit_group(at: u32, node: u32, p: vec3<f32>, weight: f32, n: vec3<f32>, first: u32, count: u32) {}

@compute @workgroup_size(64)
fn group_count(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= pc.count) {
        return;
    }
    let i = pc.first + id.x;
    let made = make_groups(i);
    counts[i] = vec2<u32>(made.groups, made.images);
    if (made.groups != OVERFLOW && nodes[i].z != 0u) {
        atomicAdd(&totals[0], made.total);
        atomicAdd(&totals[1], made.inseparable);
        atomicAdd(&totals[2], made.outside);
    }
}
