use crate::core::Size;
pub use crate::graphics::Image;

#[derive(Debug)]
pub struct BatchItem {
    pub image: Image,
    pub raster_size: Size,
}

#[derive(Debug, Default)]
pub struct Batch;

impl Batch {
    pub fn push(&mut self, _image: BatchItem) {}

    pub fn clear(&mut self) {}

    pub fn is_empty(&self) -> bool {
        true
    }

    pub fn append(&mut self, _batch: &mut Self) {}
}
