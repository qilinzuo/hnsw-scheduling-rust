use crate::{QueryStats, VectorId};
use std::collections::HashSet;

/// Caller-owned visited storage for sequential queries, across any indexes.
/// A query clears its marks but retains allocation. Drop the workspace to release
/// that memory. Simultaneous queries require distinct mutable workspaces.
#[derive(Debug, Default)]
pub struct SearchWorkspace {
    pub(crate) visited: HashSet<VectorId>,
    pub(crate) stats: QueryStats,
    pub(crate) dense: DenseVisited,
}

impl SearchWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    /// Reserve space for at least this many distinct IDs, not a search limit.
    /// Allocation and capacity errors follow HashSet::with_capacity behavior.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            visited: HashSet::with_capacity(capacity),
            stats: QueryStats::default(),
            dense: DenseVisited::default(),
        }
    }

    /// Research-only generation marks for IDs in 0..slots; other IDs use the
    /// ordinary hash set. Allocation is outside query timing.
    #[doc(hidden)]
    pub fn with_dense_visited(slots: usize) -> Self {
        Self {
            dense: DenseVisited {
                marks: vec![0; slots],
                epoch: 0,
            },
            ..Self::default()
        }
    }

    /// Retained visited capacity; allocation can grow for a harder query.
    pub fn visited_capacity(&self) -> usize {
        self.visited.capacity()
    }

    pub(crate) fn reset(&mut self) {
        self.visited.clear();
        self.stats = QueryStats::default();
    }
}

/// Separate from the hash workspace so default callers retain their behavior.
#[derive(Debug, Default)]
pub(crate) struct DenseVisited {
    marks: Vec<u32>,
    epoch: u32,
}

impl DenseVisited {
    pub(crate) fn reset(&mut self) {
        if self.epoch == u32::MAX {
            self.marks.fill(0);
            self.epoch = 1;
        } else {
            self.epoch += 1;
        }
    }

    pub(crate) fn insert(&mut self, id: VectorId) -> Option<bool> {
        let slot = usize::try_from(id)
            .ok()
            .and_then(|i| self.marks.get_mut(i))?;
        let fresh = *slot != self.epoch;
        *slot = self.epoch;
        Some(fresh)
    }
}

#[cfg(test)]
mod dense_tests {
    use super::*;

    #[test]
    fn generation_wrap_and_out_of_range() {
        let mut marks = DenseVisited {
            marks: vec![u32::MAX, 1],
            epoch: u32::MAX,
        };
        marks.reset();
        assert_eq!(marks.epoch, 1);
        assert_eq!(marks.insert(1), Some(true));
        assert_eq!(marks.insert(1), Some(false));
        assert_eq!(marks.insert(u64::MAX), None);
        marks.reset();
        assert_eq!(marks.insert(1), Some(true));
    }
}
