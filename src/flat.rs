// Derived from rustv/src/index.rs; see docs/provenance.md.
use crate::types::{Metric, VectorRecord, validate_vector};
use crate::{Error, Result, SearchResult, VectorId, VectorIndex};
use std::cmp::Ordering;
use std::collections::HashMap;
#[derive(Debug, Clone)]
pub struct FlatIndex {
    dimension: usize,
    records: HashMap<VectorId, VectorRecord>,
}

impl VectorIndex for FlatIndex {
    fn upsert(&mut self, id: VectorId, vector: Vec<f32>) -> Result<()> {
        validate_vector(self.dimension, &vector)?;
        self.records.insert(id, VectorRecord { id, vector });
        Ok(())
    }

    fn delete(&mut self, id: VectorId) -> bool {
        self.records.remove(&id).is_some()
    }

    fn contains(&self, id: VectorId) -> bool {
        self.records.contains_key(&id)
    }

    fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    fn len(&self) -> usize {
        self.records.len()
    }

    fn search(&self, query: &[f32], top_k: usize) -> Result<Vec<SearchResult>> {
        validate_vector(self.dimension, query)?;
        let metric = Metric::L2;
        let mut results = self
            .records
            .values()
            .map(|record| SearchResult {
                id: record.id,
                score: metric.score(query, &record.vector),
            })
            .collect::<Vec<_>>();

        results.sort_by(|left, right| {
            right
                .score
                .partial_cmp(&left.score)
                .unwrap_or(Ordering::Equal)
                .then_with(|| left.id.cmp(&right.id))
        });
        results.truncate(top_k);
        Ok(results)
    }
}

impl FlatIndex {
    pub fn new(dimension: usize) -> Result<Self> {
        if dimension == 0 {
            return Err(Error::EmptyVector);
        }
        Ok(Self {
            dimension,
            records: HashMap::new(),
        })
    }
}
