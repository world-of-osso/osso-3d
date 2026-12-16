use glam::{Affine3A, Mat3A};

/// Blend full affine poses without decomposing shear or changing bind pivots.
pub fn blend_affine(from: Affine3A, to: Affine3A, weight: f32) -> Affine3A {
    if weight == 0.0 {
        return from;
    }
    if weight == 1.0 {
        return to;
    }
    Affine3A {
        matrix3: Mat3A::from_cols(
            from.matrix3.x_axis.lerp(to.matrix3.x_axis, weight),
            from.matrix3.y_axis.lerp(to.matrix3.y_axis, weight),
            from.matrix3.z_axis.lerp(to.matrix3.z_axis, weight),
        ),
        translation: from.translation.lerp(to.translation, weight),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn affine_pose_blend_keeps_shear_and_translation() {
        let mut end = Affine3A::from_translation(Vec3::Y * 4.0);
        end.matrix3.x_axis.y = 0.5;
        let start = Affine3A::IDENTITY;
        assert_eq!(blend_affine(start, end, 0.0), start);
        assert_eq!(blend_affine(start, end, 1.0), end);
        let mid = blend_affine(start, end, 0.5);
        assert_eq!(mid.transform_point3(Vec3::X), Vec3::new(1.0, 2.25, 0.0));
    }
}
