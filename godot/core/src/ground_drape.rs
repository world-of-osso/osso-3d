//! Drapery for flat, ground-aligned M2 batches (ground spell effects).
//!
//! A ground spell's M2 sits at the collision floor, so a carpet drawn above that floor hides
//! it. Shadowlands-clients fix this by conforming the flat plan of the effect to the visible
//! surface. This module subdivides such a batch into a small grid, moves every vertex onto
//! the highest visible render surface under it (see [`crate::render_surface`]) and leaves the
//! authored texture coordinates, colours, blend and vertical parts untouched.
//!
//! Nothing here is used by movement, the server or the navmesh.

use glam::{Affine3A, Vec3};
use std::collections::BTreeMap;

/// Target world edge length in yards, specified by the surface-following PLAN item.
pub const DEFAULT_GRID_EDGE: f32 = 0.25;
/// 0.02 yd of world-space lift separates the decal from its receiver while
/// keeping it close to the surface (less than a tenth of the default grid edge).
pub const DRAPE_BIAS: f32 = 0.02;
/// Bound the total generated vertices per batch, without coarsening large quads.
const MAX_GRID_VERTICES: usize = 64 * 1024;

/// A batch as the model stores it, in model space.
pub struct BatchMesh<'a> {
    pub positions: &'a [[f32; 3]],
    pub normals: &'a [[f32; 3]],
    pub uvs: &'a [[f32; 2]],
    /// Second UV set (masks), interpolated like the first when present.
    pub uvs2: Option<&'a [[f32; 2]]>,
    /// Per-vertex colours (RGBA), interpolated like the UVs when present.
    pub colors: Option<&'a [[f32; 4]]>,
    pub indices: &'a [u32],
}

/// The same batch after conforming; model-space positions, interpolated UVs and triangles.
pub struct DrapedBatch {
    pub positions: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub uvs2: Option<Vec<[f32; 2]>>,
    pub colors: Option<Vec<[f32; 4]>>,
    pub indices: Vec<u32>,
    /// Subdivided vertices that found an actual receiver.
    pub dropped: usize,
    /// Subdivided vertices for which no receiver was found.
    pub missing_vertices: usize,
    /// Missing vertices without even a collision floor. The remainder had no visible receiver.
    pub missing_floors: usize,
    /// Signed render height minus collision height, rounded to hundredths of a yard
    /// for reporting only. Neither the bucket size nor the bias affects receiver admission.
    pub receiver_offsets: BTreeMap<i32, usize>,
    /// Triangles removed because at least one vertex had no receiver.
    pub missing_triangles: usize,
    /// Triangles removed because a draped edge spans more than the shared step height.
    pub discarded: usize,
    /// Triangles removed because their normal violates the shared walkable-slope rule.
    pub steep_discarded: usize,
    /// Largest vertical edge span of a kept triangle, in yards.
    pub max_edge_span: f32,
    /// Smallest world up component among the kept triangles' normals.
    pub min_normal_y: f32,
}

impl DrapedBatch {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// Movement supplies all limits; the remaining distances are render precision only.
#[derive(Debug, Clone, Copy)]
pub struct GroundDrape {
    step_up: f32,
    min_normal_y: f32,
}

impl GroundDrape {
    /// Movement policy comes from the host's shared movement implementation.
    pub fn new(step_up: f32, min_normal_y: f32) -> Self {
        assert!(step_up.is_finite() && step_up > 0.0);
        assert!((0.0..=1.0).contains(&min_normal_y));
        Self {
            step_up,
            min_normal_y,
        }
    }

    /// A source batch must be a single horizontal plane, with authored horizontal normals.
    /// The caller selects the lowest such plane in the model; attachment offsets do not
    /// influence this classification. `None` means preserve the authored batch.
    pub fn is_ground_batch(
        &self,
        mesh: &BatchMesh<'_>,
        placement: Affine3A,
        base_plane: f32,
    ) -> bool {
        ground_plane(mesh, placement).is_some_and(|plane| plane == base_plane)
    }

    /// Conform the selected source plane to actual visible receivers within one shared
    /// step height on either side of collision. Missing floors/receivers emit no vertices or triangles.
    /// `None` denotes invalid streams or an exceeded tessellation resource budget.
    pub fn drape_batch(
        &self,
        mesh: &BatchMesh<'_>,
        placement: Affine3A,
        base_plane: f32,
        floor_at: impl Fn(f32, f32) -> Option<f32>,
        mut surface_at: impl FnMut(f32, f32, f32, f32) -> Option<f32>,
    ) -> Option<DrapedBatch> {
        if !self.is_ground_batch(mesh, placement, base_plane) {
            return None;
        }
        let grid = subdivide(mesh, placement, DEFAULT_GRID_EDGE)?;
        let mut projection = Projection::new(&grid);
        let model_from_world = placement.inverse();
        for (index, world) in grid.positions.iter().enumerate() {
            let Some(floor) = floor_at(world.x, world.z).filter(|floor| floor.is_finite()) else {
                projection.batch.missing_floors += 1;
                continue;
            };
            let lower = floor - self.step_up;
            let ceiling = floor + self.step_up;
            let receiver = surface_at(world.x, world.z, ceiling, lower)
                .filter(|height| (lower..=ceiling).contains(height));
            if let Some(height) = receiver {
                let offset = height - floor;
                projection.record_receiver_offset(offset);
                let point = Vec3::new(world.x, height + DRAPE_BIAS, world.z);
                projection.push(index, point, model_from_world);
            }
        }
        Some(projection.finish(self))
    }
}

/// A representational tolerance of one f32 relative epsilon at the authored coordinate
/// scale, not a world-space thickness. The calculation never includes world translation.
fn precision_scale(points: &[[f32; 3]]) -> f32 {
    points.iter().flatten().map(|v| v.abs()).fold(0.0, f32::max) * f32::EPSILON
}

/// Height of the batch's common source plane. Every nondegenerate face and every
/// referenced authored normal must agree with the model's vertical axis.
pub fn ground_plane(mesh: &BatchMesh<'_>, placement: Affine3A) -> Option<f32> {
    let (triangles, remainder) = mesh.indices.as_chunks::<3>();
    if triangles.is_empty() || !remainder.is_empty() {
        return None;
    }
    let up = placement.matrix3.inverse().transpose() * glam::Vec3A::Y;
    if !horizontal_normal(up.into()) {
        return None;
    }
    let first = *mesh.positions.get(mesh.indices[0] as usize)?;
    let height = first[1];
    let tolerance = precision_scale(mesh.positions);
    let mut has_area = false;
    for triangle in triangles {
        let corners = triangle.map(|index| mesh.positions.get(index as usize).copied());
        let [Some(a), Some(b), Some(c)] = corners else {
            return None;
        };
        if [a, b, c]
            .iter()
            .any(|p| !Vec3::from_array(*p).is_finite() || (p[1] - height).abs() > tolerance)
        {
            return None;
        }
        let normal = (Vec3::from_array(b) - Vec3::from_array(a))
            .cross(Vec3::from_array(c) - Vec3::from_array(a));
        if normal.length_squared() > 0.0 {
            if !horizontal_normal(normal)
                || !triangle.iter().all(|&i| {
                    mesh.normals
                        .get(i as usize)
                        .is_some_and(|n| horizontal_normal(Vec3::from_array(*n)))
                })
            {
                return None;
            }
            has_area = true;
        }
    }
    has_area.then_some(height)
}

fn horizontal_normal(normal: Vec3) -> bool {
    let unit = normal.normalize_or_zero();
    unit.y.abs() > 0.0 && unit.x.abs() <= f32::EPSILON && unit.z.abs() <= f32::EPSILON
}

fn world_point(mesh: &BatchMesh<'_>, placement: Affine3A, index: u32) -> Option<Vec3> {
    let position = mesh.positions.get(index as usize)?;
    Some(placement.transform_point3(Vec3::from_array(*position)))
}

/// Keeps only sampled receivers and explicitly remaps their indices. Missing columns
/// have no fabricated position or collision-floor alternative in the resulting mesh.
struct Projection<'a> {
    grid: &'a Tessellated,
    remap: Vec<Option<u32>>,
    world: Vec<Vec3>,
    batch: DrapedBatch,
}

impl<'a> Projection<'a> {
    fn new(grid: &'a Tessellated) -> Self {
        Self {
            grid,
            remap: vec![None; grid.positions.len()],
            world: Vec::new(),
            batch: DrapedBatch {
                positions: Vec::new(),
                uvs: Vec::new(),
                uvs2: grid.uvs2.as_ref().map(|_| Vec::new()),
                colors: grid.colors.as_ref().map(|_| Vec::new()),
                indices: Vec::new(),
                dropped: 0,
                missing_vertices: 0,
                missing_floors: 0,
                receiver_offsets: BTreeMap::new(),
                missing_triangles: 0,
                discarded: 0,
                steep_discarded: 0,
                max_edge_span: 0.0,
                min_normal_y: 1.0,
            },
        }
    }

    fn record_receiver_offset(&mut self, offset: f32) {
        // Histogram-only quantization, in hundredths of a yard.
        let bucket = (offset * 100.0).round() as i32;
        *self.batch.receiver_offsets.entry(bucket).or_default() += 1;
    }

    fn push(&mut self, index: usize, point: Vec3, model_from_world: Affine3A) {
        self.remap[index] = Some(self.world.len() as u32);
        self.world.push(point);
        self.batch
            .positions
            .push(model_from_world.transform_point3(point).to_array());
        self.batch.uvs.push(self.grid.uvs[index]);
        if let (Some(source), Some(target)) = (&self.grid.uvs2, &mut self.batch.uvs2) {
            target.push(source[index]);
        }
        if let (Some(source), Some(target)) = (&self.grid.colors, &mut self.batch.colors) {
            target.push(source[index]);
        }
    }

    fn finish(mut self, drape: &GroundDrape) -> DrapedBatch {
        self.batch.dropped = self.world.len();
        self.batch.missing_vertices = self.grid.positions.len() - self.world.len();
        for triangle in self.grid.indices.as_chunks::<3>().0 {
            self.emit_triangle(*triangle, drape);
        }
        self.batch
    }

    fn emit_triangle(&mut self, triangle: [u32; 3], drape: &GroundDrape) {
        let [Some(a), Some(b), Some(c)] = triangle.map(|i| self.remap[i as usize]) else {
            self.batch.missing_triangles += 1;
            return;
        };
        let [p, q, r] = [a, b, c].map(|i| self.world[i as usize]);
        let span = p.y.max(q.y).max(r.y) - p.y.min(q.y).min(r.y);
        if span > drape.step_up {
            self.batch.discarded += 1;
            return;
        }
        let [u, v, w] = triangle.map(|i| self.grid.positions[i as usize]);
        let winding = (v - u).cross(w - u).y.signum();
        let normal_y = (q - p).cross(r - p).normalize_or_zero().y * winding;
        if normal_y < drape.min_normal_y {
            self.batch.steep_discarded += 1;
            return;
        }
        self.batch.max_edge_span = self.batch.max_edge_span.max(span);
        self.batch.min_normal_y = self.batch.min_normal_y.min(normal_y);
        self.batch.indices.extend_from_slice(&[a, b, c]);
    }
}

/// The tessellated batch, still in world space.
struct Tessellated {
    positions: Vec<Vec3>,
    uvs: Vec<[f32; 2]>,
    uvs2: Option<Vec<[f32; 2]>>,
    colors: Option<Vec<[f32; 4]>>,
    indices: Vec<u32>,
}

/// Splits every triangle into a barycentric grid whose world edges are at most `edge`.
///
/// A triangle is split into `n * n` sub-triangles per edge, so a ground plane's two large
/// triangles become a regular grid. UVs interpolate linearly, keeping the authored mapping.
fn subdivide(mesh: &BatchMesh<'_>, placement: Affine3A, edge: f32) -> Option<Tessellated> {
    // A stream that does not cover every position cannot interpolate every triangle.
    let vertices = mesh.positions.len();
    let uvs2 = mesh.uvs2;
    let colors = mesh.colors;
    if mesh.uvs.len() != vertices
        || uvs2.is_some_and(|stream| stream.len() != vertices)
        || colors.is_some_and(|stream| stream.len() != vertices)
    {
        return None;
    }
    let mut tessellated = Tessellated {
        positions: Vec::new(),
        uvs: Vec::new(),
        uvs2: uvs2.map(|_| Vec::new()),
        colors: colors.map(|_| Vec::new()),
        indices: Vec::new(),
    };
    for triangle in mesh.indices.as_chunks::<3>().0 {
        let corners = [
            world_point(mesh, placement, triangle[0])?,
            world_point(mesh, placement, triangle[1])?,
            world_point(mesh, placement, triangle[2])?,
        ];
        let uv = [
            *mesh.uvs.get(triangle[0] as usize)?,
            *mesh.uvs.get(triangle[1] as usize)?,
            *mesh.uvs.get(triangle[2] as usize)?,
        ];
        let uv2 = match uvs2 {
            Some(uvs) => Some([
                *uvs.get(triangle[0] as usize)?,
                *uvs.get(triangle[1] as usize)?,
                *uvs.get(triangle[2] as usize)?,
            ]),
            None => None,
        };
        let color = match colors {
            Some(colors) => Some([
                *colors.get(triangle[0] as usize)?,
                *colors.get(triangle[1] as usize)?,
                *colors.get(triangle[2] as usize)?,
            ]),
            None => None,
        };
        let longest = (corners[1] - corners[0])
            .length()
            .max((corners[2] - corners[1]).length())
            .max((corners[0] - corners[2]).length());
        let steps = (longest / edge).ceil().max(1.0) as u32;
        let side = u64::from(steps) + 1;
        let vertices = side.saturating_mul(side + 1) / 2;
        if vertices > (MAX_GRID_VERTICES - tessellated.positions.len()) as u64 {
            return None;
        }
        emit_grid(&mut tessellated, corners, uv, uv2, color, steps);
    }
    Some(tessellated)
}

/// Appends one triangle's barycentric grid, deduplicating with a local index grid.
fn emit_grid(
    out: &mut Tessellated,
    corners: [Vec3; 3],
    uv: [[f32; 2]; 3],
    uv2: Option<[[f32; 2]; 3]>,
    color: Option<[[f32; 4]; 3]>,
    steps: u32,
) {
    let base = out.positions.len() as u32;
    let factor = 1.0 / steps as f32;
    let minimum = corners[0].min(corners[1]).min(corners[2]);
    let maximum = corners[0].max(corners[1]).max(corners[2]);
    for row in 0..=steps {
        for column in 0..=(steps - row) {
            let b = row as f32 * factor;
            let c = column as f32 * factor;
            let a = 1.0 - b - c;
            let point = corners[0] * a + corners[1] * b + corners[2] * c;
            // Barycentric rounding can put border samples outside the source bounds,
            // where the surface column query would incorrectly miss the receiver.
            out.positions.push(point.clamp(minimum, maximum));
            out.uvs.push([
                uv[0][0] * a + uv[1][0] * b + uv[2][0] * c,
                uv[0][1] * a + uv[1][1] * b + uv[2][1] * c,
            ]);
            if let (Some(uv2), Some(target)) = (uv2, out.uvs2.as_mut()) {
                target.push([
                    uv2[0][0] * a + uv2[1][0] * b + uv2[2][0] * c,
                    uv2[0][1] * a + uv2[1][1] * b + uv2[2][1] * c,
                ]);
            }
            if let (Some(color), Some(target)) = (color, out.colors.as_mut()) {
                let mut value = [0.0; 4];
                for channel in 0..4 {
                    value[channel] =
                        color[0][channel] * a + color[1][channel] * b + color[2][channel] * c;
                }
                target.push(value);
            }
        }
    }
    // Vertex at (row, column) lives at the start of its row.
    let row_start = |row: u32| row * (2 * steps + 3 - row) / 2;
    // The barycentric grid runs (b, c) with the source corners at (0, 0), (1, 0), (0, 1),
    // so a cell must be emitted as (top, below, top + 1) to keep the source triangle's
    // winding: the opposite order faces away and the drawn surface is culled.
    for row in 0..steps {
        for column in 0..(steps - row) {
            let top = row_start(row) + column;
            let below = row_start(row + 1) + column;
            let is_last = column + 1 == steps - row;
            out.indices
                .extend_from_slice(&[base + top, base + below, base + top + 1]);
            if !is_last {
                out.indices
                    .extend_from_slice(&[base + top + 1, base + below, base + below + 1]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shared::ground::PLAYER_STEP_UP_HEIGHT;

    fn movement_drape() -> GroundDrape {
        GroundDrape::new(
            PLAYER_STEP_UP_HEIGHT,
            shared::ground::min_walkable_normal_y(),
        )
    }

    fn batch<'a>(
        positions: &'a [[f32; 3]],
        uvs: &'a [[f32; 2]],
        indices: &'a [u32],
    ) -> BatchMesh<'a> {
        BatchMesh {
            positions,
            normals: &[[0.0, 1.0, 0.0]; 4],
            uvs,
            uvs2: None,
            colors: None,
            indices,
        }
    }

    /// A 6x6 yd horizontal quad centered at the origin.
    fn ground_quad() -> (Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>) {
        (
            vec![
                [-3.0, 0.0, -3.0],
                [3.0, 0.0, -3.0],
                [3.0, 0.0, 3.0],
                [-3.0, 0.0, 3.0],
            ],
            vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            // Wound upward, as every drawn mesh's front face is in this engine.
            vec![0, 2, 1, 0, 3, 2],
        )
    }

    /// Render steps rising with x, 0.25 yd per 1 yd, starting at x = -3.
    fn stair_surface(x: f32, z: f32, ceiling: f32, floor: f32) -> Option<f32> {
        if !(-3.0..=3.0).contains(&x) || !(-3.0..=3.0).contains(&z) {
            return None;
        }
        let tread = 0.25
            * (0..8)
                .map(|step| (-3.0 + step as f32, 0.25 * (step + 1) as f32))
                .find(|&(start, _)| x >= start && x < start + 1.0)
                .map(|(_, height)| height)?;
        (floor..=ceiling).contains(&tread).then_some(tread)
    }

    #[test]
    fn a_flat_ground_quad_follows_the_render_steps_and_keeps_its_uvs() {
        let (positions, uvs, indices) = ground_quad();
        let mesh = batch(&positions, &uvs, &indices);
        let drape = movement_drape();
        assert!(drape.is_ground_batch(&mesh, Affine3A::IDENTITY, 0.0));
        // The collision floor under each column is the tread the column stands on, so a
        // vertex only ever rises one tread above its own floor.
        let floor_at = |x: f32, _z: f32| stair_surface(x, 0.0, f32::INFINITY, f32::NEG_INFINITY);
        let draped = drape
            .drape_batch(&mesh, Affine3A::IDENTITY, 0.0, floor_at, stair_surface)
            .expect("draped");
        assert_eq!(draped.dropped, draped.positions.len());
        for (vertex, uv) in draped.positions.iter().zip(&draped.uvs) {
            let floor = floor_at(vertex[0], vertex[2]).expect("floor");
            let expected =
                stair_surface(vertex[0], vertex[2], floor + PLAYER_STEP_UP_HEIGHT, floor)
                    .expect("tread");
            assert!(
                (vertex[1] - (expected + DRAPE_BIAS)).abs() < 1e-3,
                "vertex {vertex:?} should sit on tread {expected}"
            );
            assert!((0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]));
        }
        // A 6 yd edge at 0.25 yd spacing keeps the grid close to the requirement.
        for triangle in draped.indices.as_chunks::<3>().0 {
            let corners = [
                Vec3::from_array(draped.positions[triangle[0] as usize]),
                Vec3::from_array(draped.positions[triangle[1] as usize]),
                Vec3::from_array(draped.positions[triangle[2] as usize]),
            ];
            for (a, b) in [
                (corners[0], corners[1]),
                (corners[1], corners[2]),
                (corners[2], corners[0]),
            ] {
                assert!(
                    (a.x - b.x).abs() <= 0.26 && (a.z - b.z).abs() <= 0.26,
                    "edge {a:?} -> {b:?} is longer than the grid"
                );
            }
        }
    }

    #[test]
    fn large_ground_quads_preserve_the_requested_grid_spacing() {
        let (mut positions, uvs, indices) = ground_quad();
        for position in &mut positions {
            position[0] *= 3.0;
            position[2] *= 3.0;
        }
        let mesh = batch(&positions, &uvs, &indices);
        let result = movement_drape()
            .drape_batch(
                &mesh,
                Affine3A::IDENTITY,
                0.0,
                |_, _| Some(0.0),
                |_, _, _, _| Some(0.0),
            )
            .unwrap();
        for triangle in result.indices.as_chunks::<3>().0 {
            let [a, b, c] = triangle.map(|i| Vec3::from_array(result.positions[i as usize]));
            for edge in [a - b, b - c, c - a] {
                assert!(edge.length() <= DEFAULT_GRID_EDGE + 0.001, "{edge:?}");
            }
        }
    }

    #[test]
    fn horizontal_geometry_with_vertical_vertex_normals_is_not_ground() {
        let (positions, uvs, indices) = ground_quad();
        let mut mesh = batch(&positions, &uvs, &indices);
        mesh.normals = &[[1.0, 0.0, 0.0]; 4];
        assert!(!movement_drape().is_ground_batch(&mesh, Affine3A::IDENTITY, 0.0));
    }

    #[test]
    fn a_carpet_edge_adheres_on_both_sides_and_nothing_floats() {
        let (positions, uvs, indices) = ground_quad();
        let mesh = batch(&positions, &uvs, &indices);
        let drape = movement_drape();
        // The carpet is the half x > 0, 0.3 yd above the collision floor.
        let surface = |x: f32, _z: f32, ceiling: f32, floor: f32| {
            let height = if x >= 0.0 { 0.3 } else { 0.0 };
            (floor..=ceiling).contains(&height).then_some(height)
        };
        let draped = drape
            .drape_batch(&mesh, Affine3A::IDENTITY, 0.0, |_, _| Some(0.0), surface)
            .expect("draped");
        let mut below = 0;
        let mut above = 0;
        for vertex in &draped.positions {
            let expected = if vertex[0] >= 0.0 { 0.3 } else { 0.0 } + DRAPE_BIAS;
            assert!((vertex[1] - expected).abs() < 1e-3, "vertex {vertex:?}");
            if vertex[0] > 0.0 {
                above += 1;
            } else {
                below += 1;
            }
        }
        assert!(below > 0 && above > 0);
    }

    #[test]
    fn vertical_and_thick_batches_are_not_ground_batches() {
        let drape = movement_drape();
        let uvs = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        // A vertical quad: a wall effect, not a floor.
        let wall = [
            [0.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [3.0, 3.0, 0.0],
            [3.0, 0.0, 0.0],
        ];
        let indices = [0, 1, 2, 0, 2, 3];
        let mesh = batch(&wall, &uvs, &indices);
        assert!(!drape.is_ground_batch(&mesh, Affine3A::IDENTITY, 0.0));
        // A ground quad lifted far above its placement is not aligned to the ground.
        let (positions, uvs, indices) = ground_quad();
        let lifted: Vec<_> = positions
            .iter()
            .map(|[x, y, z]| [*x, y + 4.0, *z])
            .collect();
        let lifted_mesh = batch(&lifted, &uvs, &indices);
        assert!(!drape.is_ground_batch(&lifted_mesh, Affine3A::IDENTITY, 0.0));
    }

    #[test]
    fn attachment_offset_does_not_change_plane_classification() {
        let (positions, uvs, indices) = ground_quad();
        let mesh = batch(&positions, &uvs, &indices);
        let placement = Affine3A::from_translation(Vec3::new(0.0, 4.0, 0.0));
        let draped = movement_drape()
            .drape_batch(
                &mesh,
                placement,
                0.0,
                |_, _| Some(0.0),
                |_, _, _, _| Some(0.0),
            )
            .unwrap();
        assert!(draped.triangle_count() > 100);
        for vertex in draped.positions {
            assert!(
                (placement.transform_point3(Vec3::from_array(vertex)).y - DRAPE_BIAS).abs() < 1e-4
            );
        }
    }

    #[test]
    fn elevated_plane_above_the_model_base_is_preserved() {
        let (mut positions, uvs, indices) = ground_quad();
        for p in &mut positions {
            p[1] = 0.1;
        }
        let mesh = batch(&positions, &uvs, &indices);
        assert_eq!(ground_plane(&mesh, Affine3A::IDENTITY), Some(0.1));
        assert!(!movement_drape().is_ground_batch(&mesh, Affine3A::IDENTITY, 0.0));
    }

    #[test]
    fn tilted_and_mixed_planes_are_not_ground() {
        let (mut positions, uvs, indices) = ground_quad();
        positions[0][1] = 0.01;
        assert_eq!(
            ground_plane(&batch(&positions, &uvs, &indices), Affine3A::IDENTITY),
            None
        );
        positions[0][1] = 0.0;
        let tilted = Affine3A::from_rotation_x(0.1);
        assert_eq!(
            ground_plane(&batch(&positions, &uvs, &indices), tilted),
            None
        );
    }

    #[test]
    fn no_visible_receiver_produces_no_geometry() {
        let (positions, uvs, indices) = ground_quad();
        let mesh = batch(&positions, &uvs, &indices);
        for receiver in [None, Some(1.5), Some(-PLAYER_STEP_UP_HEIGHT - 0.01)] {
            let draped = movement_drape()
                .drape_batch(
                    &mesh,
                    Affine3A::IDENTITY,
                    0.0,
                    |_, _| Some(0.0),
                    |_, _, _, _| receiver,
                )
                .unwrap();
            assert!(draped.positions.is_empty());
            assert!(draped.indices.is_empty());
            assert!(draped.missing_vertices > 0 && draped.missing_triangles > 0);
        }
    }

    #[test]
    fn receivers_below_collision_use_shared_step_height() {
        let (positions, uvs, indices) = ground_quad();
        let mesh = batch(&positions, &uvs, &indices);
        let floor = 5.0;
        let receiver = floor - PLAYER_STEP_UP_HEIGHT;
        let draped = movement_drape()
            .drape_batch(
                &mesh,
                Affine3A::IDENTITY,
                0.0,
                |_, _| Some(floor),
                |_, _, upper, lower| {
                    assert_eq!(lower, receiver);
                    assert_eq!(upper, floor + PLAYER_STEP_UP_HEIGHT);
                    Some(receiver)
                },
            )
            .unwrap();
        assert!(draped.triangle_count() > 100);
        assert_eq!(draped.missing_vertices, 0);
        assert!(
            draped
                .positions
                .iter()
                .all(|p| (p[1] - receiver - DRAPE_BIAS).abs() <= 1e-6)
        );
        assert_eq!(
            draped.receiver_offsets,
            BTreeMap::from([(
                (-PLAYER_STEP_UP_HEIGHT * 100.0).round() as i32,
                draped.positions.len(),
            )])
        );
    }

    #[test]
    fn collision_ramp_drapes_onto_lower_render_treads() {
        use crate::render_surface::RenderSurface;

        let (positions, uvs, indices) = ground_quad();
        let mesh = batch(&positions, &uvs, &indices);
        // Karazhan's render treads are separated by approximately 0.55 yd. Its
        // collision-only ramp reaches the next lip before the visible tread rises.
        let rise = 0.55;
        let vertices = vec![
            Vec3::new(-4.0, 0.0, -4.0),
            Vec3::new(0.0, 0.0, -4.0),
            Vec3::new(0.0, 0.0, 4.0),
            Vec3::new(-4.0, 0.0, 4.0),
            Vec3::new(0.0, rise, -4.0),
            Vec3::new(4.0, rise, -4.0),
            Vec3::new(4.0, rise, 4.0),
            Vec3::new(0.0, rise, 4.0),
        ];
        let surface =
            RenderSurface::build(vertices, vec![[0, 2, 1], [0, 3, 2], [4, 6, 5], [4, 7, 6]])
                .expect("render treads");
        let draped = movement_drape()
            .drape_batch(
                &mesh,
                Affine3A::IDENTITY,
                0.0,
                |x, _| Some((x + 4.0) * rise / 4.0),
                |x, z, ceiling, floor| surface.highest_upward_below(x, z, ceiling, floor),
            )
            .expect("draped");
        assert_eq!(draped.missing_vertices, 0);
        assert_eq!(draped.missing_triangles, 0);
        assert!(draped.steep_discarded > 0);
        assert!(draped.receiver_offsets.keys().any(|&offset| offset < -30));
        for &[x, y, _] in &draped.positions {
            let tread = if x >= 0.0 { rise } else { 0.0 };
            assert!((y - tread - DRAPE_BIAS).abs() < 1e-5);
        }
        for triangle in draped.indices.as_chunks::<3>().0 {
            let heights = triangle.map(|i| draped.positions[i as usize][1]);
            assert!((heights[0] - heights[1]).abs() < 1e-5);
            assert!((heights[0] - heights[2]).abs() < 1e-5);
        }
    }

    #[test]
    fn missing_collision_floor_never_queries_a_receiver() {
        let (positions, uvs, indices) = ground_quad();
        let mesh = batch(&positions, &uvs, &indices);
        let draped = movement_drape()
            .drape_batch(
                &mesh,
                Affine3A::IDENTITY,
                0.0,
                |_, _| None,
                |_, _, _, _| panic!("no collision floor"),
            )
            .unwrap();
        assert!(draped.indices.is_empty() && draped.positions.is_empty());
        assert!(draped.missing_vertices > 0);
        assert_eq!(draped.missing_floors, draped.missing_vertices);
        assert!(draped.receiver_offsets.is_empty());
    }

    #[test]
    fn partial_receivers_emit_only_hit_vertices_and_preserve_attributes() {
        let (positions, uvs, indices) = ground_quad();
        let colors = [[0.2, 0.4, 0.6, 0.8]; 4];
        let mut mesh = batch(&positions, &uvs, &indices);
        mesh.uvs2 = Some(&uvs);
        mesh.colors = Some(&colors);
        let draped = movement_drape()
            .drape_batch(
                &mesh,
                Affine3A::IDENTITY,
                0.0,
                |_, _| Some(0.0),
                |x, _, _, _| (x >= 0.0).then_some(0.3),
            )
            .unwrap();
        assert!(draped.triangle_count() > 0 && draped.missing_triangles > 0);
        assert!(draped.missing_vertices > 0);
        assert_eq!(draped.uvs, draped.uvs2.unwrap());
        for ((vertex, uv), color) in draped
            .positions
            .iter()
            .zip(&draped.uvs)
            .zip(draped.colors.unwrap())
        {
            assert!(vertex[0] >= 0.0 && (vertex[1] - 0.3 - DRAPE_BIAS).abs() < 1e-4);
            assert!((uv[0] - (vertex[0] + 3.0) / 6.0).abs() < 1e-4);
            assert!(
                color
                    .into_iter()
                    .zip(colors[0])
                    .all(|(a, b)| (a - b).abs() < 1e-5)
            );
        }
    }

    /// A drawn mesh culls its back faces, so every draped triangle must keep the source
    /// triangle's winding; the opposite order rendered as a torn, mostly culled disc.
    #[test]
    fn draped_triangles_keep_the_source_winding() {
        let (positions, uvs, indices) = ground_quad();
        let source = |triangle: &[u32]| {
            let corners = [
                Vec3::from_array(positions[triangle[0] as usize]),
                Vec3::from_array(positions[triangle[1] as usize]),
                Vec3::from_array(positions[triangle[2] as usize]),
            ];
            (corners[1] - corners[0]).cross(corners[2] - corners[0])
        };
        let reference = source(&indices[0..3]);
        assert!(reference.y > 0.0, "the source quad winds upward");
        let mesh = batch(&positions, &uvs, &indices);
        let draped = movement_drape()
            .drape_batch(
                &mesh,
                Affine3A::IDENTITY,
                0.0,
                |_, _| Some(0.0),
                |_, _, _, _| Some(0.0),
            )
            .expect("draped");
        assert!(draped.triangle_count() > 100);
        for triangle in draped.indices.as_chunks::<3>().0 {
            let corners = [
                Vec3::from_array(draped.positions[triangle[0] as usize]),
                Vec3::from_array(draped.positions[triangle[1] as usize]),
                Vec3::from_array(draped.positions[triangle[2] as usize]),
            ];
            let normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
            assert!(
                normal.dot(reference) > 0.0,
                "draped triangle {triangle:?} faces the other way"
            );
        }
    }

    /// A ledge inside one grid cell changes height less than the edge-span limit but tilts
    /// the triangle beyond the movement slope limit, so the normal rule drops it too.
    #[test]
    fn triangles_steeper_than_walkable_slope_are_dropped() {
        let (positions, uvs, indices) = ground_quad();
        let mesh = batch(&positions, &uvs, &indices);
        let drape = movement_drape();
        let floor_at = |x: f32, _z: f32| Some(if x > 0.0 { 0.5 } else { 0.0 });
        let draped = drape
            .drape_batch(&mesh, Affine3A::IDENTITY, 0.0, floor_at, |x, z, _, _| {
                floor_at(x, z)
            })
            .expect("draped");
        assert!(draped.steep_discarded > 0, "no steep triangle was dropped");
        assert!(
            draped.triangle_count() > 0,
            "the flat halves keep their triangles"
        );
        for triangle in draped.indices.as_chunks::<3>().0 {
            let triangle = [triangle[0], triangle[1], triangle[2]];
            let corners = triangle.map(|index| Vec3::from_array(draped.positions[index as usize]));
            let normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
            let normal = normal.normalize_or_zero();
            assert!(
                normal.y.abs() >= shared::ground::min_walkable_normal_y(),
                "kept triangle normal {normal:?}"
            );
        }
    }

    /// Adjacent columns with floors a step apart drape one step apart; a triangle bridging
    /// them would stretch across the riser, so it is dropped.
    #[test]
    fn triangles_whose_draped_edge_spans_more_than_the_rise_limit_are_dropped() {
        let (positions, uvs, indices) = ground_quad();
        let mesh = batch(&positions, &uvs, &indices);
        let drape = movement_drape();
        let floor_at = |x: f32, _z: f32| Some(if x < 0.0 { 0.0 } else { 2.0 });
        let draped = drape
            .drape_batch(&mesh, Affine3A::IDENTITY, 0.0, floor_at, |x, z, _, _| {
                floor_at(x, z)
            })
            .expect("draped");
        assert!(draped.discarded > 0, "no bridging triangle was dropped");
        assert!(
            draped.triangle_count() > 0,
            "the flat halves keep their triangles"
        );
        for triangle in draped.indices.as_chunks::<3>().0 {
            let mut heights = [0.0f32; 3];
            for (height, index) in heights.iter_mut().zip(triangle) {
                *height = draped.positions[*index as usize][1];
            }
            let span = heights.iter().copied().fold(f32::NEG_INFINITY, f32::max)
                - heights.iter().copied().fold(f32::INFINITY, f32::min);
            assert!(
                span <= PLAYER_STEP_UP_HEIGHT,
                "kept triangle spans {span}: {heights:?}"
            );
        }
    }

    #[test]
    fn placement_rotation_is_undone_so_vertices_stay_in_model_space() {
        let (positions, uvs, indices) = ground_quad();
        let mesh = batch(&positions, &uvs, &indices);
        let placement = Affine3A::from_translation(Vec3::new(10.0, 2.0, 0.0))
            * Affine3A::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let drape = movement_drape();
        let draped = drape
            .drape_batch(
                &mesh,
                placement,
                0.0,
                |_, _| Some(2.0),
                |_x, _z, _ceiling, _floor| Some(2.5),
            )
            .expect("draped");
        // The tessellated vertices are new, so the round trip is checked against the
        // authored footprint: the placement puts the 6x6 quad at x 7..13, z -3..3.
        for local in &draped.positions {
            let world = placement.transform_point3(Vec3::from_array(*local));
            assert!((world.y - (2.5 + DRAPE_BIAS)).abs() < 1e-3);
            assert!((6.999..=13.001).contains(&world.x), "world {world:?}");
            assert!((-3.001..=3.001).contains(&world.z), "world {world:?}");
        }
    }
}
