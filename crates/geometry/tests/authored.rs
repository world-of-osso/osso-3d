use glam::{Quat, Vec3};
use osso_3d::collision::{Geometry, validate_collision};
use serde_json::{Value, json};

const FIXTURE: &[u8] = include_bytes!("../../../tests/collision.json");

#[test]
fn authored_shape_trs_round_trip() {
    let scene = validate_collision(FIXTURE, b"abc").unwrap();
    let [b, s, c, m, h, off] = scene.shapes() else {
        panic!("expected six shapes")
    };
    assert!(!off.enabled);
    assert_eq!(b.translation, Vec3::Y);
    let Geometry::Box { size } = b.geometry else {
        panic!("expected box")
    };
    assert_eq!(size, [2., 4., 2.]);
    let corner = b.translation + b.rotation * (Vec3::from(size) * 0.5);
    assert_eq!(corner, Vec3::new(-1., 3., -1.));
    let parent_inverse = Quat::from_xyzw(0., 1., 0., 0.).inverse();
    let local = parent_inverse * (corner - Vec3::new(2., 1., 0.)) / 2. - Vec3::X;
    assert_eq!(local, Vec3::new(0.5, 1., 0.5));
    assert!(matches!(s.geometry, Geometry::Sphere { radius: 1. }));
    assert!(matches!(
        c.geometry,
        Geometry::Capsule {
            radius: 1.,
            height: 6.
        }
    ));
    let Geometry::TriangleMesh { ref vertices, .. } = m.geometry else {
        panic!("expected mesh")
    };
    assert_eq!(vertices[1], [-2., 0., 0.]);
    let Geometry::ConvexHull { ref points } = h.geometry else {
        panic!("expected hull")
    };
    assert_eq!(points[3], [0., 0., -2.]);
}

#[test]
fn authored_rejects_invalid_or_unproved_input() {
    assert!(
        validate_collision(FIXTURE, b"other")
            .unwrap_err()
            .contains("glb_sha256")
    );
    for (path, value, reason) in [
        ("/version", json!(2), "version"),
        ("/unproved", json!(["/actors/0/body"]), "unproved"),
        ("/actors/0/body", json!("dynamic"), "static"),
        ("/actors/0/trs/rotation", json!([0, 0, 0, 0]), "trs"),
        ("/actors/0/shapes/1/id", json!("b"), "duplicate"),
        ("/actors/0/shapes/1/trs/scale", json!([1, 1, 2]), "scale"),
        (
            "/actors/0/shapes/0/geometry/size",
            json!([0, 1, 1]),
            "dimensions",
        ),
        (
            "/actors/0/shapes/1/geometry/radius",
            json!(-1),
            "dimensions",
        ),
        (
            "/actors/0/shapes/2/geometry/height",
            json!(0.5),
            "dimensions",
        ),
        (
            "/actors/0/shapes/3/geometry/indices",
            json!([[0, 1, 3]]),
            "bounds",
        ),
        (
            "/actors/0/shapes/3/geometry/indices",
            json!([[0, 1, 1]]),
            "degenerate",
        ),
        (
            "/actors/0/shapes/4/geometry/points/3",
            json!([1, 1, 0]),
            "volume",
        ),
        (
            "/actors/0/shapes/5/geometry/kind",
            json!("cone"),
            "unknown variant",
        ),
    ] {
        let mut doc: Value = serde_json::from_slice(FIXTURE).unwrap();
        *doc.pointer_mut(path).unwrap() = value;
        let error = validate_collision(doc.to_string().as_bytes(), b"abc").unwrap_err();
        assert!(error.contains(reason), "{path}: {error}");
    }
    let mut doc: Value = serde_json::from_slice(FIXTURE).unwrap();
    doc["actors"][0]["shapes"][0]["layer"] = json!(2);
    assert!(
        validate_collision(doc.to_string().as_bytes(), b"abc")
            .unwrap_err()
            .contains("unknown field")
    );
    doc["actors"][0].as_object_mut().unwrap().remove("body");
    doc["actors"][0]["shapes"][0]
        .as_object_mut()
        .unwrap()
        .remove("layer");
    assert!(
        validate_collision(doc.to_string().as_bytes(), b"abc")
            .unwrap_err()
            .contains("missing field")
    );
}
