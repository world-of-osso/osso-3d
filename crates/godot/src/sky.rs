use godot::{
    classes::{Cubemap, Image, image},
    prelude::*,
};
use osso_3d::sky as sky_cubemap_data;

pub type SkyStops = [[f32; 3]; sky_cubemap_data::SKY_DOME_POINT_COUNT];

pub fn update_cubemap(cube: &mut Gd<Cubemap>, stops: SkyStops) -> Result<(), String> {
    crate::rebuild_guard::SKY_CUBEMAP.record(1, || None);
    let pixels = sky_cubemap_data::build_sky_cubemap(&stops);
    let size = sky_cubemap_data::ENV_MAP_SIZE as i32;
    let face_bytes = size as usize * size as usize * 8;
    for (layer, pixels) in pixels.chunks_exact(face_bytes).enumerate() {
        let image = Image::create_from_data(
            size,
            size,
            false,
            image::Format::RGBAH,
            &PackedByteArray::from(pixels),
        )
        .ok_or("Godot rejected authored linear sky cubemap face")?;
        cube.update_layer(&image, layer as i32);
    }
    Ok(())
}

pub fn create_cubemap(stops: SkyStops) -> Result<Gd<Cubemap>, String> {
    crate::rebuild_guard::SKY_CUBEMAP.record(1, || None);
    let pixels = sky_cubemap_data::build_sky_cubemap(&stops);
    let size = sky_cubemap_data::ENV_MAP_SIZE as i32;
    let face_bytes = size as usize * size as usize * 8;
    let mut faces = Array::<Gd<Image>>::new();
    for pixels in pixels.chunks_exact(face_bytes) {
        let image = Image::create_from_data(
            size,
            size,
            false,
            image::Format::RGBAH,
            &PackedByteArray::from(pixels),
        )
        .ok_or("Godot rejected authored linear sky cubemap face")?;
        faces.push(&image);
    }
    let mut cube = Cubemap::new_gd();
    let error = cube.create_from_images(&faces);
    if error != godot::global::Error::OK {
        return Err(format!("Godot rejected authored sky cubemap: {error:?}"));
    }
    Ok(cube)
}
