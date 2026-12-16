//! The host owns asset identity, storage and decoding, including companion files.

pub trait AssetSource<Key: ?Sized> {
    fn read(&self, key: &Key) -> Result<Vec<u8>, String>;
}

impl<Key: ?Sized, F: Fn(&Key) -> Result<Vec<u8>, String>> AssetSource<Key> for F {
    fn read(&self, key: &Key) -> Result<Vec<u8>, String> {
        self(key)
    }
}

pub trait FormatAdapter<Output> {
    fn decode(&self, data: &[u8]) -> Result<Output, String>;
}

impl<Output, F: Fn(&[u8]) -> Result<Output, String>> FormatAdapter<Output> for F {
    fn decode(&self, data: &[u8]) -> Result<Output, String> {
        self(data)
    }
}

pub fn load<Key: ?Sized, Output>(
    source: impl AssetSource<Key>,
    key: &Key,
    format: impl FormatAdapter<Output>,
) -> Result<Output, String> {
    let data = source.read(key)?;
    format.decode(&data)
}

#[cfg(test)]
mod tests {
    use super::load;

    #[test]
    fn decode_only_available_assets_and_propagate_failures() {
        let read = |id: &u32| match id {
            1 => Ok(vec![128]),
            2 => Ok(vec![]),
            _ => Err(format!("Missing {id}")),
        };
        let pixel = |bytes: &[u8]| bytes.first().copied().ok_or_else(|| "Empty image".into());
        assert_eq!(load(read, &1, pixel), Ok(128));
        assert_eq!(load(read, &2, pixel), Err("Empty image".into()));
        assert_eq!(load(read, &3, pixel), Err("Missing 3".into()));
    }
}
