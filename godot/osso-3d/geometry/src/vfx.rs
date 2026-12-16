//! CPU geometry packing and accounting for particle and ribbon VFX.
//! Coordinates are in caller units; callers own materials, shaders and policies.

use glam::{Affine3A, Mat3A, Vec2, Vec3, Vec4};

use crate::scene::Bounds;

/// Floats per particle instance in the shared 20-float MultiMesh layout:
/// 12 transform, 4 colour and 4 custom (cell/UV) values.
pub const INSTANCE_FLOATS: usize = 20;

/// Packs one particle instance in column-major order. The third transform
/// column holds `tex_pos[0]` in x/y and `fade` in z.
pub fn pack_instance(
    center: Vec3,
    axis_x: Vec3,
    axis_y: Vec3,
    color: Vec4,
    cell_offset: Vec2,
    tex_pos: [Vec2; 2],
    fade: f32,
) -> [f32; INSTANCE_FLOATS] {
    let z = Vec3::new(tex_pos[0].x, tex_pos[0].y, fade);
    [
        axis_x.x,
        axis_y.x,
        z.x,
        center.x,
        axis_x.y,
        axis_y.y,
        z.y,
        center.y,
        axis_x.z,
        axis_y.z,
        z.z,
        center.z,
        color.x,
        color.y,
        color.z,
        color.w,
        cell_offset.x,
        cell_offset.y,
        tex_pos[1].x,
        tex_pos[1].y,
    ]
}

/// Packs `values` as little-endian bytes.
pub fn pack_f32_le(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Mean of the translations stored at `offset` in each
/// `INSTANCE_FLOATS`-strided record. An empty slice yields zero.
pub fn packed_centroid(values: &[f32], offset: usize) -> Vec3 {
    values
        .as_chunks::<INSTANCE_FLOATS>()
        .0
        .iter()
        .fold(Vec3::ZERO, |sum, at| {
            sum + Vec3::new(at[offset], at[offset + 4], at[offset + 8])
        })
        / (values.len() / INSTANCE_FLOATS).max(1) as f32
}

/// Mean of `points`; an empty slice yields zero.
pub fn centroid(points: &[Vec3]) -> Vec3 {
    points.iter().copied().sum::<Vec3>() / points.len().max(1) as f32
}

/// Builds an affine transform from the three basis columns and a translation.
pub fn affine_from_axes(x_axis: Vec3, y_axis: Vec3, z_axis: Vec3, translation: Vec3) -> Affine3A {
    Affine3A {
        matrix3: Mat3A::from_cols(x_axis, y_axis, z_axis),
        translation,
    }
}

/// Extracts the XYZ part of a homogeneous column.
pub fn vec3_of(column: Vec4) -> Vec3 {
    Vec3::new(column.x, column.y, column.z)
}

/// One ribbon-strip vertex in caller terms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StripVertex {
    pub position: Vec3,
    pub uv: Vec2,
    pub color: Vec4,
}

/// Triangle capacity for `vertex_count`, rounded up to a power of two
/// triangles times three vertices.
pub fn padded_capacity(vertex_count: usize) -> usize {
    vertex_count.div_ceil(3).next_power_of_two() * 3
}

/// Pads `vertices` by repeating the last vertex up to `capacity` entries.
/// An empty slice stays empty.
pub fn pad_to_capacity(vertices: &[StripVertex], capacity: usize) -> Vec<StripVertex> {
    let Some(last) = vertices.last().copied() else {
        return Vec::new();
    };
    vertices
        .iter()
        .copied()
        .chain(std::iter::repeat(last))
        .take(capacity)
        .collect()
}

/// Bounds of `vertices`; an empty slice yields the zero bounds.
pub fn strip_bounds(vertices: &[StripVertex]) -> Bounds {
    vertices.iter().fold(
        Bounds {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        },
        |bounds, vertex| {
            bounds.include(Bounds {
                min: vertex.position,
                max: vertex.position,
            })
        },
    )
}

/// Packs strip positions as native-endian bytes, in slice order.
pub fn pack_positions(vertices: &[StripVertex]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vertices.len() * 12);
    for vertex in vertices {
        for value in vertex.position.to_array() {
            bytes.extend_from_slice(&value.to_ne_bytes());
        }
    }
    bytes
}

/// Packs strip attributes in Godot's uncompressed attribute order: RGBA8
/// colour (clamped to 0..=255) followed by two native-endian UV floats.
pub fn pack_attributes(vertices: &[StripVertex]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vertices.len() * 12);
    for vertex in vertices {
        for value in vertex.color.to_array() {
            bytes.push((value * 255.0).clamp(0.0, 255.0) as u8);
        }
        for value in vertex.uv.to_array() {
            bytes.extend_from_slice(&value.to_ne_bytes());
        }
    }
    bytes
}

/// Counts and reservations for a pooled instance buffer. Callers supply the
/// packing of each batch; this type only owns the room arithmetic.
#[derive(Debug, Default)]
pub struct InstanceBuffer {
    buffer: Vec<f32>,
    count: usize,
    reserved: usize,
    allocated: usize,
    uploaded: usize,
}

impl InstanceBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Raises the reservation, capped at `cap`.
    pub fn reserve(&mut self, capacity: usize, cap: usize) {
        self.reserved = (self.reserved + capacity).min(cap);
    }

    pub fn capacity(&self) -> usize {
        self.reserved
    }

    pub fn count(&self) -> usize {
        self.count
    }

    /// Instances last handed to a consumer.
    pub fn uploaded(&self) -> usize {
        self.uploaded
    }

    pub fn buffer(&self) -> &[f32] {
        &self.buffer
    }

    /// Appends packed batches until the reservation is full; returns how many
    /// instances were added. `pack` runs once per accepted instance.
    pub fn push_packed(
        &mut self,
        packed: impl IntoIterator<Item = [f32; INSTANCE_FLOATS]>,
    ) -> usize {
        let room = self.reserved - self.count;
        let mut added = 0;
        for instance in packed.into_iter().take(room) {
            self.buffer.extend_from_slice(&instance);
            self.count += 1;
            added += 1;
        }
        added
    }

    /// Starts a new frame: clears the packed instances and count.
    pub fn begin_frame(&mut self) {
        self.buffer.clear();
        self.count = 0;
    }

    /// True when nothing was drawn and nothing was previously uploaded.
    pub fn is_idle(&self) -> bool {
        self.count == 0 && self.uploaded == 0
    }

    /// Grow-only allocation needed for this frame: the next power of two at
    /// or above `count`, capped at the reservation; `None` when the current
    /// allocation already covers `count`.
    pub fn allocation_for(&self, count: usize) -> Option<usize> {
        (count > self.allocated).then(|| count.next_power_of_two().min(self.reserved))
    }

    /// Records `allocation` (from [`Self::allocation_for`]) and marks the
    /// frame's `count` as uploaded.
    pub fn finish_frame(&mut self, allocation: Option<usize>, count: usize) {
        if let Some(allocation) = allocation {
            self.allocated = allocation;
        }
        self.uploaded = count;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn instance(center: Vec3) -> [f32; INSTANCE_FLOATS] {
        pack_instance(
            center,
            Vec3::X,
            Vec3::Y,
            Vec4::splat(1.0),
            Vec2::ZERO,
            [Vec2::ZERO, Vec2::ZERO],
            1.0,
        )
    }

    #[test]
    fn pack_instance_keeps_column_major_layout() {
        let packed = pack_instance(
            Vec3::new(11.0, 12.0, 13.0),
            Vec3::new(1.0, 2.0, 3.0),
            Vec3::new(4.0, 5.0, 6.0),
            Vec4::new(14.0, 15.0, 16.0, 17.0),
            Vec2::new(18.0, 19.0),
            [Vec2::new(20.0, 21.0), Vec2::new(22.0, 23.0)],
            0.5,
        );
        let expected = [
            1.0, 4.0, 20.0, 11.0, 2.0, 5.0, 21.0, 12.0, 3.0, 6.0, 0.5, 13.0, 14.0, 15.0, 16.0,
            17.0, 18.0, 19.0, 22.0, 23.0,
        ];
        assert_eq!(packed.map(f32::to_bits), expected.map(f32::to_bits));
    }

    #[test]
    fn pack_f32_le_writes_little_endian_bytes() {
        assert_eq!(pack_f32_le(&[1.0, -0.5]), [0, 0, 128, 63, 0, 0, 0, 191]);
        assert!(pack_f32_le(&[]).is_empty());
    }

    #[test]
    fn packed_centroid_averages_record_translations() {
        let mut values = Vec::new();
        for center in [Vec3::new(0.0, 2.0, 4.0), Vec3::new(3.0, 5.0, 7.0)] {
            values.extend_from_slice(&instance(center));
        }
        assert_eq!(packed_centroid(&values, 3), Vec3::new(1.5, 3.5, 5.5));
        assert_eq!(packed_centroid(&[], 3), Vec3::ZERO);
    }

    #[test]
    fn centroid_averages_points_and_handles_empty() {
        assert_eq!(
            centroid(&[Vec3::X, Vec3::new(3.0, 5.0, 7.0)]),
            Vec3::new(2.0, 2.5, 3.5)
        );
        assert_eq!(centroid(&[]), Vec3::ZERO);
    }

    #[test]
    fn affine_from_axes_places_translation_and_columns() {
        let transform = affine_from_axes(
            Vec3::new(1.0, 2.0, 3.0),
            Vec3::new(4.0, 5.0, 6.0),
            Vec3::new(7.0, 8.0, 9.0),
            Vec3::new(10.0, 11.0, 12.0),
        );
        assert_eq!(
            transform.transform_point3(Vec3::ZERO),
            Vec3::new(10.0, 11.0, 12.0)
        );
        assert_eq!(
            vec3_of(transform.matrix3.x_axis.extend(99.0)),
            Vec3::new(1.0, 2.0, 3.0)
        );
    }

    #[test]
    fn padded_capacity_rounds_up_to_power_of_two_triangles() {
        assert_eq!(padded_capacity(0), 0);
        assert_eq!(padded_capacity(1), 3);
        assert_eq!(padded_capacity(3), 3);
        assert_eq!(padded_capacity(4), 6);
        assert_eq!(padded_capacity(7), 12);
    }

    #[test]
    fn pad_to_capacity_repeats_last_vertex() {
        let vertices = [
            StripVertex {
                position: Vec3::X,
                uv: Vec2::ZERO,
                color: Vec4::ONE,
            },
            StripVertex {
                position: Vec3::Y,
                uv: Vec2::ONE,
                color: Vec4::ZERO,
            },
        ];
        assert_eq!(
            pad_to_capacity(&vertices, 4),
            [vertices[0], vertices[1], vertices[1], vertices[1]]
        );
        assert!(pad_to_capacity::<StripVertex>(&[], 4).is_empty());
    }

    #[test]
    fn strip_bounds_spans_positions() {
        let vertices = [
            StripVertex {
                position: Vec3::new(-1.0, 2.0, 0.0),
                uv: Vec2::ZERO,
                color: Vec4::ONE,
            },
            StripVertex {
                position: Vec3::new(3.0, -4.0, 5.0),
                uv: Vec2::ZERO,
                color: Vec4::ONE,
            },
        ];
        assert_eq!(
            strip_bounds(&vertices),
            Bounds {
                min: Vec3::new(-1.0, -4.0, 0.0),
                max: Vec3::new(3.0, 2.0, 5.0),
            }
        );
    }

    #[test]
    fn pack_attributes_clamps_color_and_writes_uv() {
        let vertices = [StripVertex {
            position: Vec3::ZERO,
            uv: Vec2::new(0.25, -0.5),
            color: Vec4::new(2.0, 0.5, -1.0, 1.0),
        }];
        let attributes = pack_attributes(&vertices);
        assert_eq!(&attributes[..4], &[255, 127, 0, 255]);
        assert_eq!(attributes.len(), 12);
        assert_eq!(&attributes[4..8], &0.25f32.to_ne_bytes());
        assert_eq!(&attributes[8..12], &(-0.5f32).to_ne_bytes());
    }

    #[test]
    fn pack_positions_writes_native_bytes_in_order() {
        let vertices = [
            StripVertex {
                position: Vec3::new(1.0, 2.0, 3.0),
                uv: Vec2::ZERO,
                color: Vec4::ONE,
            },
            StripVertex {
                position: Vec3::new(4.0, 5.0, 6.0),
                uv: Vec2::ZERO,
                color: Vec4::ONE,
            },
        ];
        let mut expected = Vec::new();
        for value in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] {
            expected.extend_from_slice(&value.to_ne_bytes());
        }
        assert_eq!(pack_positions(&vertices), expected);
    }

    #[test]
    fn instance_buffer_respects_reservation_and_frames() {
        let mut buffer = InstanceBuffer::new();
        buffer.reserve(2, 4096);
        buffer.reserve(10, 4096);
        assert_eq!(buffer.capacity(), 12);

        let added = buffer.push_packed([instance(Vec3::X), instance(Vec3::Y), instance(Vec3::Z)]);
        assert_eq!(added, 3);
        assert_eq!(buffer.count(), 3);
        assert_eq!(buffer.buffer().len(), 3 * INSTANCE_FLOATS);

        // A second frame refills from empty; the reservation still caps at 12.
        buffer.begin_frame();
        assert_eq!(buffer.count(), 0);
        assert!(!buffer.is_idle());
        assert_eq!(buffer.allocation_for(3), Some(4));
        buffer.finish_frame(Some(4), 3);
        assert_eq!(buffer.uploaded(), 3);
        assert_eq!(buffer.allocation_for(3), None);

        let mut capped = InstanceBuffer::new();
        capped.reserve(100, 4);
        assert_eq!(capped.capacity(), 4);
        let added = capped.push_packed((0..10).map(|_| instance(Vec3::ZERO)));
        assert_eq!(added, 4);
        assert_eq!(capped.count(), 4);
    }
}
