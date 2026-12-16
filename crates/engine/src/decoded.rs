//! The last decoded product of one kind, kept for the next query of the in-process client
//! (pxc-583k). A paged reader (the 3D view, the orientation review) asks for the same product
//! page after page; each query opens the project again (a millisecond), but decoding a whole
//! surface or orientation for each page cost seconds on a large set. A product is named by the
//! hash of its content and never changes, so a decoded copy under the same name is the same
//! product: the slot needs no other check. The project check (is it published there?) still runs
//! on every query.
//!
//! One slot a kind: the memory held is one product, the one being read; a new name replaces it,
//! and a reader that has read its last page lets it go ([`LastDecoded::forget`]).

use std::sync::{Arc, Mutex, PoisonError};

use parallaxcraft_types::ContentHash;

pub(crate) struct LastDecoded<T> {
    slot: Mutex<Option<(ContentHash, Arc<T>)>>,
}

impl<T> LastDecoded<T> {
    pub(crate) const fn new() -> Self {
        Self { slot: Mutex::new(None) }
    }

    /// The decoded product `name`: the kept one, or `decode`'s, which then replaces it. The slot is
    /// held while decoding, so two readers of one product decode it once.
    pub(crate) fn get<E>(
        &self,
        name: &ContentHash,
        decode: impl FnOnce() -> Result<T, E>,
    ) -> Result<Arc<T>, E> {
        let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((kept, value)) = slot.as_ref()
            && kept == name
        {
            return Ok(value.clone());
        }
        // Let the old product go before the new one is decoded: never two at once.
        *slot = None;
        let value = Arc::new(decode()?);
        *slot = Some((*name, value.clone()));
        Ok(value)
    }

    /// Lets the product `name` go when it is the kept one.
    pub(crate) fn forget(&self, name: &ContentHash) {
        let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        if slot.as_ref().is_some_and(|(kept, _)| kept == name) {
            *slot = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A second read of one name decodes nothing; another name replaces it; a failed decode keeps
    /// nothing; after `forget` the name is decoded again.
    #[test]
    fn decodes_each_name_once_while_kept() {
        let cache = LastDecoded::<u32>::new();
        let (a, b) = (ContentHash::from_bytes([1; 32]), ContentHash::from_bytes([2; 32]));
        let mut decodes = 0;
        let mut get = |name: &ContentHash, v: u32| {
            *cache
                .get(name, || {
                    decodes += 1;
                    Ok::<_, ()>(v)
                })
                .unwrap()
        };
        assert_eq!(get(&a, 1), 1);
        assert_eq!(get(&a, 9), 1);
        assert_eq!(get(&b, 2), 2);
        assert_eq!(get(&a, 3), 3);
        assert_eq!(decodes, 3);
        assert!(cache.get(&b, || Err::<u32, _>("damaged")).is_err());
        assert_eq!(*cache.get(&a, || Ok::<_, ()>(4)).unwrap(), 4, "a failed decode keeps nothing");
        cache.forget(&b);
        assert_eq!(*cache.get(&a, || Ok::<_, ()>(5)).unwrap(), 4, "forget of another name keeps it");
        cache.forget(&a);
        assert_eq!(*cache.get(&a, || Ok::<_, ()>(6)).unwrap(), 6);
    }
}
