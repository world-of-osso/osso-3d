//! Headless physics test host. Never linked into the library.
use godot::{classes::Node3D, prelude::*};
use osso_3d::collision::validate_collision;
use osso_3d_godot::build_authored_collision;
use std::collections::HashMap;

struct TestExtension;
#[gdextension]
unsafe impl ExtensionLibrary for TestExtension {}

#[derive(GodotClass)]
#[class(base=Node3D,init)]
struct CollisionHost {
    base: Base<Node3D>,
}

#[godot_api]
impl CollisionHost {
    #[func]
    fn attach(&mut self, mapped: bool) -> GString {
        let data = include_bytes!("../../../tests/collision.json");
        let scene = validate_collision(data, b"abc").expect("valid synthetic fixture");
        let mut mapping = HashMap::from([("solid", (8, 2))]);
        if mapped {
            mapping.insert("other", (16, 4));
        }
        match build_authored_collision(&mut self.to_gd().upcast::<Node3D>(), &scene, &mapping) {
            Ok(count) => GString::from(count.to_string().as_str()),
            Err(error) => GString::from(error.as_str()),
        }
    }
}
