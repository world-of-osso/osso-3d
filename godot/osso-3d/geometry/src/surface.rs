//! One indexed triangle surface: the vertex streams a host turns into a mesh.
//!
//! Streams are plain glam vectors, in caller units. A stream is either present
//! for every vertex or absent; merging surfaces requires equal stream presence.

use glam::{Vec2, Vec3};

/// An indexed triangle surface with optional per-vertex streams.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Surface {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    pub uv2: Vec<Vec2>,
    pub colors: Option<Vec<[f32; 4]>>,
    pub bones: Vec<i32>,
    pub weights: Vec<f32>,
    pub indices: Vec<u32>,
}

impl Surface {
    /// Number of vertices.
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    /// Whether the surface has no indices.
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Whether every stream aligns with the vertex count, the precondition for
    /// merging: normals, UVs, colors when present, and skinning streams when
    /// weighted.
    pub fn streams_aligned(&self) -> bool {
        let vertex_count = self.vertex_count();
        self.normals.len() == vertex_count
            && self.uvs.len() == vertex_count
            && (self.uv2.is_empty() || self.uv2.len() == vertex_count)
            && self
                .colors
                .as_ref()
                .is_none_or(|colors| colors.len() == vertex_count)
            && ((self.weights.is_empty() && self.bones.is_empty())
                || (self.bones.len() == 4 * vertex_count && self.weights.len() == 4 * vertex_count))
    }

    /// Swap the second and third corner of every triangle: counter-clockwise
    /// front faces become clockwise, and vice versa. A trailing partial
    /// triangle is left unchanged.
    pub fn reverse_winding(&mut self) {
        reverse_winding(&mut self.indices);
    }

    /// Append `other`'s triangles after this surface's vertices, rebasing its
    /// indices. Start an empty block with all streams of the first surface.
    pub fn append(&mut self, other: Surface) {
        if self.positions.is_empty() {
            *self = other;
            return;
        }
        let base = self.vertex_count() as u32;
        self.positions.extend(other.positions);
        self.normals.extend(other.normals);
        self.uvs.extend(other.uvs);
        self.uv2.extend(other.uv2);
        match (&mut self.colors, other.colors) {
            (Some(colors), Some(other_colors)) => colors.extend(other_colors),
            _ => self.colors = None,
        }
        self.bones.extend(other.bones);
        self.weights.extend(other.weights);
        self.indices
            .extend(other.indices.into_iter().map(|index| index + base));
    }
}

/// Reverse each triangle of `indices` in place: counter-clockwise winding
/// becomes clockwise. A trailing partial triangle is left unchanged.
pub fn reverse_winding(indices: &mut [u32]) {
    for triangle in indices.as_chunks_mut::<3>().0 {
        triangle.swap(1, 2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle(offset: f32) -> Surface {
        Surface {
            positions: vec![
                Vec3::new(offset, 0.0, 0.0),
                Vec3::new(offset + 1.0, 0.0, 0.0),
                Vec3::new(offset, 0.0, 1.0),
            ],
            normals: vec![Vec3::Y; 3],
            uvs: vec![Vec2::ZERO, Vec2::X, Vec2::Y],
            indices: vec![0, 1, 2],
            ..Default::default()
        }
    }

    #[test]
    fn append_rebases_indices_past_existing_vertices() {
        let mut merged = triangle(0.0);
        merged.append(triangle(10.0));
        assert_eq!(merged.vertex_count(), 6);
        assert_eq!(merged.indices, [0, 1, 2, 3, 4, 5]);
        assert_eq!(merged.positions[3], Vec3::new(10.0, 0.0, 0.0));
        assert_eq!(merged.uvs[4], Vec2::X);
    }

    #[test]
    fn append_keeps_colors_only_when_both_surfaces_have_them() {
        let colored = || {
            let mut surface = triangle(0.0);
            surface.colors = Some(vec![[1.0; 4]; 3]);
            surface
        };
        let mut both = Surface::default();
        both.append(colored());
        both.append(colored());
        assert_eq!(both.colors.as_ref().map(Vec::len), Some(6));

        let mut one = colored();
        one.append(triangle(0.0));
        assert_eq!(one.colors, None);
    }

    #[test]
    fn reversed_winding_swaps_second_and_third_corners() {
        let mut indices = vec![0, 1, 2, 3, 4];
        reverse_winding(&mut indices);
        assert_eq!(
            indices,
            [0, 2, 1, 3, 4],
            "partial trailing triangle is untouched"
        );

        let mut surface = triangle(0.0);
        surface.reverse_winding();
        assert_eq!(surface.indices, [0, 2, 1]);
    }

    #[test]
    fn streams_alignment_requires_one_value_per_vertex() {
        let mut surface = triangle(0.0);
        assert!(surface.streams_aligned());
        surface.colors = Some(vec![[0.0; 4]; 2]);
        assert!(!surface.streams_aligned(), "colors must cover every vertex");
        surface.colors = None;
        surface.weights = vec![1.0; 3];
        assert!(!surface.streams_aligned(), "weights need four per vertex");
    }
}
