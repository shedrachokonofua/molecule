use std::ops;

use super::RwLock;

#[derive(Debug)]
pub struct RwLockReadGuard<'lock, T> {
    lock: &'lock RwLock<T>,
}

impl<'lock, T> RwLockReadGuard<'lock, T> {
    pub(crate) fn new(lock: &'lock RwLock<T>) -> Self {
        Self { lock }
    }
}

impl<T> ops::Deref for RwLockReadGuard<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.lock.inner
    }
}
