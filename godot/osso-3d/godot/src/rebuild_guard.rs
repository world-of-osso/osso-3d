//! Renderer rebuild accounting. The host takes snapshots outside measured frames.
use std::{
    backtrace::Backtrace,
    panic::Location,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use godot::{
    classes::{ArrayMesh, RenderingServer, ShaderMaterial},
    obj::NewGd,
    prelude::*,
};

pub static SKY_CUBEMAP: Counter = Counter::new("sky_cubemap");
pub static ENVIRONMENT: Counter = Counter::new("environment");
pub static MATERIAL_REBIND: Counter = Counter::new("material_rebind");
pub static SHADER_BROADCAST: Counter = Counter::new("shader_broadcast");
pub static MESH_BUILD: Counter = Counter::new("mesh_build");
pub static SHADER_MATERIAL: Counter = Counter::new("shader_material");

pub struct Counter {
    pub name: &'static str,
    count: AtomicU64,
    first: Mutex<Option<FirstSite>>,
}

impl Counter {
    pub const fn new(name: &'static str) -> Self {
        Self {
            name,
            count: AtomicU64::new(0),
            first: Mutex::new(None),
        }
    }

    #[track_caller]
    pub fn record(&self, amount: u64, detail: impl FnOnce() -> Option<String>) {
        if self.count.fetch_add(amount, Ordering::Relaxed) != 0 {
            return;
        }
        let location = Location::caller();
        let mut first = self.first.lock().expect("rebuild sites lock");
        first.get_or_insert_with(|| FirstSite {
            location,
            detail: detail(),
            backtrace: Backtrace::force_capture(),
        });
    }

    pub fn take(&self, host: &str) -> (u64, Option<String>) {
        let mut first = self.first.lock().expect("rebuild sites lock");
        let count = self.count.swap(0, Ordering::Relaxed);
        let site = first.take();
        drop(first);
        (count, site.map(|site| site.describe(host)))
    }
}

/// Where a category first counted since the last take. The backtrace is captured
/// unresolved and only symbolized by `take`, outside measured frames.
struct FirstSite {
    location: &'static Location<'static>,
    detail: Option<String>,
    backtrace: Backtrace,
}

impl FirstSite {
    /// `file:line via caller < caller ...`, the nearest extension frames above the site.
    fn describe(&self, host: &str) -> String {
        let trace = self.backtrace.to_string();
        let callers: Vec<&str> = trace
            .lines()
            .filter_map(|line| line.trim().split_once(": "))
            .map(|(_, symbol)| symbol)
            .filter(|symbol| {
                (symbol.contains(host) || symbol.contains("osso_3d_godot::"))
                    && !symbol.contains("rebuild_guard")
            })
            .take(6)
            .collect();
        let mut site = format!("{}:{}", self.location.file(), self.location.line());
        if let Some(detail) = &self.detail {
            site = format!("{site} ({detail})");
        }
        if callers.is_empty() {
            format!(
                "{site} RAW {}",
                trace.lines().take(12).collect::<Vec<_>>().join(" | ")
            )
        } else {
            format!("{site} via {}", callers.join(" < "))
        }
    }
}

#[track_caller]
pub fn new_shader_material() -> Gd<ShaderMaterial> {
    SHADER_MATERIAL.record(1, || None);
    <ShaderMaterial as NewGd>::new_gd()
}

#[track_caller]
pub fn new_array_mesh() -> Gd<ArrayMesh> {
    MESH_BUILD.record(1, || None);
    <ArrayMesh as NewGd>::new_gd()
}

#[track_caller]
pub fn set_global_shader_parameter(server: &mut Gd<RenderingServer>, name: &str, value: &Variant) {
    SHADER_BROADCAST.record(1, || None);
    server.global_shader_parameter_set(name, value);
}

#[cfg(test)]
mod tests {
    use super::Counter;

    #[test]
    fn snapshot_counts_all_work_and_keeps_only_the_first_site_until_reset() {
        let counter = Counter::new("mesh");
        counter.record(2, || Some("first surface".into()));
        counter.record(1, || panic!("only the first call needs a label"));
        let (count, site) = counter.take("osso_3d_godot::");
        assert_eq!(count, 3);
        assert!(site.unwrap().contains("first surface"));
        assert_eq!(counter.take("osso_3d_godot::"), (0, None));
    }
}
