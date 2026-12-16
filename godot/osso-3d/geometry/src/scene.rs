use glam::Vec3;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds {
    pub min: Vec3,
    pub max: Vec3,
}

impl Bounds {
    pub fn include(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    /// Keep the horizontal footprint inside the world without changing elevation.
    pub fn clamp_xz(self, position: Vec3, radius: f32) -> Vec3 {
        Vec3::new(
            position.x.clamp(self.min.x + radius, self.max.x - radius),
            position.y,
            position.z.clamp(self.min.z + radius, self.max.z - radius),
        )
    }
}

/// Expand a mesh surface into triangle order. An empty index stream means a triangle list.
pub fn triangle_vertices<T: Copy>(vertices: &[T], indices: &[i32]) -> Vec<T> {
    if indices.is_empty() {
        return vertices.to_vec();
    }
    indices
        .iter()
        .filter_map(|&index| vertices.get(index as usize).copied())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_inside_bounds_keeps_xz_within_bounds_minus_radius() {
        let bounds = Bounds {
            min: Vec3::new(-2.5, 0.0, -2.5),
            max: Vec3::new(2.5, 5.0, 2.5),
        };
        let position = Vec3::new(100.0, 9.0, -100.0);
        assert_eq!(bounds.clamp_xz(position, 0.35), Vec3::new(2.15, 9.0, -2.15));
        let spawn = Vec3::new(0.0, 1.32, -4.32);
        assert_eq!(bounds.clamp_xz(spawn, 0.35), Vec3::new(0.0, 1.32, -2.15));
    }

    #[test]
    fn scene_bounds_span_offset_surfaces() {
        let left = Bounds {
            min: Vec3::NEG_X,
            max: Vec3::Y,
        };
        let right = Bounds {
            min: Vec3::NEG_Y,
            max: Vec3::X,
        };
        assert_eq!(
            left.include(right),
            Bounds {
                min: Vec3::new(-1.0, -1.0, 0.0),
                max: Vec3::new(1.0, 1.0, 0.0)
            }
        );
    }

    #[test]
    fn collision_vertices_keep_indexed_and_unindexed_winding() {
        let points = [Vec3::X, Vec3::Y, Vec3::Z];
        assert_eq!(triangle_vertices(&points, &[]), points);
        assert_eq!(
            triangle_vertices(&points, &[1, 0, 2]),
            [Vec3::Y, Vec3::X, Vec3::Z]
        );
    }
}
