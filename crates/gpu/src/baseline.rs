//! The baseline device profile (plans/fv/platform.md §3.6 "Baseline tiles", row M0-10): the
//! versioned list of the API limits that the kernels need. The values are written down here,
//! from the defaults of the pinned wgpu (the WebGPU defaults); a test compares them with that
//! wgpu, so a dependency update never changes them silently. A device is opened with exactly
//! these limits, so a kernel that fits on the development GPU fits on every device that meets
//! the profile, and a tile plan made from it is the same on every node.

/// The baseline profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Baseline {
    /// The version of the list: a change of a value or of the list is a new version.
    pub version: u32,
    pub max_buffer_size: u64,
    pub max_storage_buffer_binding_size: u64,
    pub max_uniform_buffer_binding_size: u64,
    pub max_storage_buffers_per_shader_stage: u32,
    pub max_uniform_buffers_per_shader_stage: u32,
    pub max_storage_textures_per_shader_stage: u32,
    pub max_sampled_textures_per_shader_stage: u32,
    pub max_bind_groups: u32,
    pub max_bindings_per_bind_group: u32,
    pub max_texture_dimension_2d: u32,
    pub max_compute_workgroup_storage_size: u32,
    pub max_compute_invocations_per_workgroup: u32,
    pub max_compute_workgroup_size_x: u32,
    pub max_compute_workgroup_size_y: u32,
    pub max_compute_workgroup_size_z: u32,
    pub max_compute_workgroups_per_dimension: u32,
    /// An alignment: a device meets it with this value or a smaller one.
    pub min_storage_buffer_offset_alignment: u32,
    /// An alignment: a device meets it with this value or a smaller one.
    pub min_uniform_buffer_offset_alignment: u32,
}

/// The baseline profile of this build: version 1, the WebGPU defaults of wgpu 30.
pub const BASELINE: Baseline = Baseline {
    version: 1,
    max_buffer_size: 256 << 20,
    max_storage_buffer_binding_size: 128 << 20,
    max_uniform_buffer_binding_size: 64 << 10,
    max_storage_buffers_per_shader_stage: 8,
    max_uniform_buffers_per_shader_stage: 12,
    max_storage_textures_per_shader_stage: 4,
    max_sampled_textures_per_shader_stage: 16,
    max_bind_groups: 4,
    max_bindings_per_bind_group: 1000,
    max_texture_dimension_2d: 8192,
    max_compute_workgroup_storage_size: 16384,
    max_compute_invocations_per_workgroup: 256,
    max_compute_workgroup_size_x: 256,
    max_compute_workgroup_size_y: 256,
    max_compute_workgroup_size_z: 64,
    max_compute_workgroups_per_dimension: 65535,
    min_storage_buffer_offset_alignment: 256,
    min_uniform_buffer_offset_alignment: 256,
};

/// One limit of the list: its name, its value, and whether a device meets it with a smaller
/// value (an alignment) rather than a larger one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limit {
    pub name: &'static str,
    pub value: u64,
    pub smaller_is_better: bool,
}

impl Baseline {
    /// The limits of the list, in a fixed order (for `doctor` and the shortfall check).
    pub fn entries(&self) -> [Limit; 18] {
        let more = |name, value: u64| Limit { name, value, smaller_is_better: false };
        let less = |name, value: u64| Limit { name, value, smaller_is_better: true };
        [
            more("max_buffer_size", self.max_buffer_size),
            more("max_storage_buffer_binding_size", self.max_storage_buffer_binding_size),
            more("max_uniform_buffer_binding_size", self.max_uniform_buffer_binding_size),
            more("max_storage_buffers_per_shader_stage", self.max_storage_buffers_per_shader_stage.into()),
            more("max_uniform_buffers_per_shader_stage", self.max_uniform_buffers_per_shader_stage.into()),
            more("max_storage_textures_per_shader_stage", self.max_storage_textures_per_shader_stage.into()),
            more("max_sampled_textures_per_shader_stage", self.max_sampled_textures_per_shader_stage.into()),
            more("max_bind_groups", self.max_bind_groups.into()),
            more("max_bindings_per_bind_group", self.max_bindings_per_bind_group.into()),
            more("max_texture_dimension_2d", self.max_texture_dimension_2d.into()),
            more("max_compute_workgroup_storage_size", self.max_compute_workgroup_storage_size.into()),
            more("max_compute_invocations_per_workgroup", self.max_compute_invocations_per_workgroup.into()),
            more("max_compute_workgroup_size_x", self.max_compute_workgroup_size_x.into()),
            more("max_compute_workgroup_size_y", self.max_compute_workgroup_size_y.into()),
            more("max_compute_workgroup_size_z", self.max_compute_workgroup_size_z.into()),
            more("max_compute_workgroups_per_dimension", self.max_compute_workgroups_per_dimension.into()),
            less("min_storage_buffer_offset_alignment", self.min_storage_buffer_offset_alignment.into()),
            less("min_uniform_buffer_offset_alignment", self.min_uniform_buffer_offset_alignment.into()),
        ]
    }

    /// The limits of `have` that do not meet this profile, as `name: have < needed` texts.
    pub fn shortfalls(&self, have: &Baseline) -> Vec<String> {
        self.entries()
            .iter()
            .zip(have.entries())
            .filter(
                |(need, got)| {
                    if need.smaller_is_better { got.value > need.value } else { got.value < need.value }
                },
            )
            .map(|(need, got)| {
                format!("{}: {} where the baseline needs {}", need.name, got.value, need.value)
            })
            .collect()
    }
}

#[cfg(feature = "device")]
impl Baseline {
    /// The values of the list in `limits` (a device's or an adapter's).
    pub fn of(limits: &wgpu::Limits) -> Baseline {
        Baseline {
            version: BASELINE.version,
            max_buffer_size: limits.max_buffer_size,
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            max_uniform_buffer_binding_size: limits.max_uniform_buffer_binding_size,
            max_storage_buffers_per_shader_stage: limits.max_storage_buffers_per_shader_stage,
            max_uniform_buffers_per_shader_stage: limits.max_uniform_buffers_per_shader_stage,
            max_storage_textures_per_shader_stage: limits.max_storage_textures_per_shader_stage,
            max_sampled_textures_per_shader_stage: limits.max_sampled_textures_per_shader_stage,
            max_bind_groups: limits.max_bind_groups,
            max_bindings_per_bind_group: limits.max_bindings_per_bind_group,
            max_texture_dimension_2d: limits.max_texture_dimension_2d,
            max_compute_workgroup_storage_size: limits.max_compute_workgroup_storage_size,
            max_compute_invocations_per_workgroup: limits.max_compute_invocations_per_workgroup,
            max_compute_workgroup_size_x: limits.max_compute_workgroup_size_x,
            max_compute_workgroup_size_y: limits.max_compute_workgroup_size_y,
            max_compute_workgroup_size_z: limits.max_compute_workgroup_size_z,
            max_compute_workgroups_per_dimension: limits.max_compute_workgroups_per_dimension,
            min_storage_buffer_offset_alignment: limits.min_storage_buffer_offset_alignment,
            min_uniform_buffer_offset_alignment: limits.min_uniform_buffer_offset_alignment,
        }
    }

    /// The limits a device is opened with: the WebGPU defaults of the pinned wgpu, with the
    /// values of this list.
    pub fn limits(&self) -> wgpu::Limits {
        wgpu::Limits {
            max_buffer_size: self.max_buffer_size,
            max_storage_buffer_binding_size: self.max_storage_buffer_binding_size,
            max_uniform_buffer_binding_size: self.max_uniform_buffer_binding_size,
            max_storage_buffers_per_shader_stage: self.max_storage_buffers_per_shader_stage,
            max_uniform_buffers_per_shader_stage: self.max_uniform_buffers_per_shader_stage,
            max_storage_textures_per_shader_stage: self.max_storage_textures_per_shader_stage,
            max_sampled_textures_per_shader_stage: self.max_sampled_textures_per_shader_stage,
            max_bind_groups: self.max_bind_groups,
            max_bindings_per_bind_group: self.max_bindings_per_bind_group,
            max_texture_dimension_2d: self.max_texture_dimension_2d,
            max_compute_workgroup_storage_size: self.max_compute_workgroup_storage_size,
            max_compute_invocations_per_workgroup: self.max_compute_invocations_per_workgroup,
            max_compute_workgroup_size_x: self.max_compute_workgroup_size_x,
            max_compute_workgroup_size_y: self.max_compute_workgroup_size_y,
            max_compute_workgroup_size_z: self.max_compute_workgroup_size_z,
            max_compute_workgroups_per_dimension: self.max_compute_workgroups_per_dimension,
            min_storage_buffer_offset_alignment: self.min_storage_buffer_offset_alignment,
            min_uniform_buffer_offset_alignment: self.min_uniform_buffer_offset_alignment,
            ..wgpu::Limits::defaults()
        }
    }
}

#[cfg(all(test, feature = "device"))]
mod tests {
    use super::*;

    /// The written-down list is the WebGPU defaults of the pinned wgpu: an update of wgpu that
    /// changes one fails here, and the list gets a new version by hand, never silently.
    #[test]
    fn the_baseline_is_the_pinned_wgpu_defaults() {
        assert_eq!(Baseline::of(&wgpu::Limits::defaults()), BASELINE);
        assert_eq!(Baseline::of(&BASELINE.limits()), BASELINE);
    }

    /// A device below the profile is named by its limits; an alignment is met by a smaller
    /// value, a size by a larger one.
    #[test]
    fn a_shortfall_names_the_limit_in_its_direction() {
        let mut have = BASELINE;
        have.min_storage_buffer_offset_alignment = 64;
        have.max_buffer_size = 1 << 40;
        assert!(BASELINE.shortfalls(&have).is_empty());
        have.max_storage_buffer_binding_size = 64 << 20;
        have.min_uniform_buffer_offset_alignment = 512;
        let short = BASELINE.shortfalls(&have);
        assert_eq!(short.len(), 2, "{short:?}");
        assert!(short[0].starts_with("max_storage_buffer_binding_size"));
        assert!(short[1].starts_with("min_uniform_buffer_offset_alignment"));
    }
}
