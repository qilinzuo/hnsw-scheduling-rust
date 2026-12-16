//! Immutable exact-search baseline with contiguous row-major vectors.
use crate::types::validate_vector;
use crate::{Error, Result, SearchResult, VectorId};
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashSet};

/// Read-only FP32 squared-L2 scan. Construction requires unique external IDs.
/// Unlike FlatIndex, this baseline has no upsert/delete or per-vector hash lookup.
#[derive(Debug, Clone)]
pub struct DenseFlatIndex {
    dimension: usize,
    ids: Vec<VectorId>,
    vectors: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Candidate {
    id: VectorId,
    score: f32,
}
impl Eq for Candidate {}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .partial_cmp(&other.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.id.cmp(&self.id))
    }
}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl DenseFlatIndex {
    pub fn from_records(
        dimension: usize,
        records: impl IntoIterator<Item = (VectorId, Vec<f32>)>,
    ) -> Result<Self> {
        if dimension == 0 {
            return Err(Error::EmptyVector);
        }
        let mut index = Self {
            dimension,
            ids: Vec::new(),
            vectors: Vec::new(),
        };
        let mut seen = HashSet::new();
        for (id, vector) in records {
            validate_vector(dimension, &vector)?;
            if !seen.insert(id) {
                return Err(Error::InvalidConfiguration(
                    "dense exact dataset requires unique IDs",
                ));
            }
            index.ids.push(id);
            index.vectors.extend(vector);
        }
        Ok(index)
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Returns descending scores, ascending IDs, exactly matching FlatIndex.
    /// Validates the query even when k=0; uses O(min(k,N)) working memory.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<SearchResult>> {
        validate_vector(self.dimension, query)?;
        let limit = k.min(self.len());
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut best: BinaryHeap<Reverse<Candidate>> = BinaryHeap::with_capacity(limit);
        for (&id, vector) in self
            .ids
            .iter()
            .zip(self.vectors.chunks_exact(self.dimension))
        {
            let candidate = Candidate {
                id,
                score: -crate::distance::squared_l2(query, vector),
            };
            if best.len() < limit {
                best.push(Reverse(candidate));
            } else if candidate > best.peek().unwrap().0 {
                *best.peek_mut().unwrap() = Reverse(candidate);
            }
        }
        let mut result: Vec<_> = best.into_vec().into_iter().map(|p| p.0).collect();
        result.sort_by(|left, right| right.cmp(left));
        Ok(result
            .into_iter()
            .map(|p| SearchResult {
                id: p.id,
                score: p.score,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FlatIndex, VectorIndex};

    fn compare(records: Vec<(u64, Vec<f32>)>, dimension: usize, queries: &[Vec<f32>]) {
        let mut flat = FlatIndex::new(dimension).unwrap();
        for (id, vector) in &records {
            flat.upsert(*id, vector.clone()).unwrap();
        }
        for reverse in [false, true] {
            let mut ordered = records.clone();
            if reverse {
                ordered.reverse();
            }
            let dense = DenseFlatIndex::from_records(dimension, ordered).unwrap();
            for query in queries {
                for k in [0, 1, 3, 10, 1000] {
                    let actual = dense.search(query, k).unwrap();
                    let expected = flat.search(query, k).unwrap();
                    assert_eq!(actual, expected);
                    assert_eq!(
                        actual.iter().map(|p| p.score.to_bits()).collect::<Vec<_>>(),
                        expected
                            .iter()
                            .map(|p| p.score.to_bits())
                            .collect::<Vec<_>>()
                    );
                }
            }
        }
    }

    #[test]
    fn exact_scan_matches_flat_on_ties_overflow_and_independent_queries() {
        compare(
            vec![
                (u64::MAX, vec![1.]),
                (9, vec![-1.]),
                (2, vec![1.]),
                (0, vec![f32::MAX]),
                (6, vec![-f32::MAX]),
            ],
            1,
            &[vec![0.], vec![f32::MAX], vec![-f32::MAX]],
        );
        for dimension in [1, 8, 64] {
            let mut state = 42u64;
            let mut generate = || {
                (0..dimension)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        ((state >> 40) as f32 / 16777216.) * 2. - 1.
                    })
                    .collect::<Vec<_>>()
            };
            let records = (0..257).map(|i| (i * 17, generate())).collect();
            let queries: Vec<_> = (0..24).map(|_| generate()).collect();
            compare(records, dimension, &queries);
        }
    }

    #[test]
    fn exact_dataset_and_queries_validate_before_short_circuiting() {
        let empty = DenseFlatIndex::from_records(2, []).unwrap();
        assert!(empty.is_empty());
        assert!(empty.search(&[0., 0.], 1).unwrap().is_empty());
        assert!(empty.search(&[0.], 0).is_err());
        assert!(empty.search(&[f32::NAN, 0.], 0).is_err());
        assert!(DenseFlatIndex::from_records(0, []).is_err());
        assert!(DenseFlatIndex::from_records(2, [(1, vec![0.])]).is_err());
        assert!(DenseFlatIndex::from_records(1, [(1, vec![f32::INFINITY])]).is_err());
        assert!(DenseFlatIndex::from_records(1, [(1, vec![0.]), (1, vec![1.])]).is_err());
    }
}
