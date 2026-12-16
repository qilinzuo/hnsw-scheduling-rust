use crate::{Error, Result};

pub type VectorId = u64;

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct HnswConfig {
    pub max_neighbors: usize,
    pub ef_construction: usize,
    pub ef_search: usize,
    pub max_level: usize,
}

impl HnswConfig {
    pub fn new(
        max_neighbors: usize,
        ef_construction: usize,
        ef_search: usize,
        max_level: usize,
    ) -> Result<Self> {
        let config = Self {
            max_neighbors,
            ef_construction,
            ef_search,
            max_level,
        };
        config.validate()?;
        Ok(config)
    }

    pub(crate) fn validate(self) -> Result<()> {
        if self.max_neighbors == 0 {
            return Err(Error::InvalidConfiguration(
                "max_neighbors must be positive",
            ));
        }
        if self.ef_construction < self.max_neighbors {
            return Err(Error::InvalidConfiguration(
                "ef_construction must be at least max_neighbors",
            ));
        }
        if self.ef_search == 0 {
            return Err(Error::InvalidConfiguration("ef_search must be positive"));
        }
        if self.max_level == 0 {
            return Err(Error::InvalidConfiguration("max_level must be positive"));
        }
        Ok(())
    }
}

impl Default for HnswConfig {
    fn default() -> Self {
        Self {
            max_neighbors: 8,
            ef_construction: 32,
            ef_search: 32,
            max_level: 6,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SearchResult {
    pub id: VectorId,
    /// Negative squared L2; not a positive distance.
    pub score: f32,
}

#[derive(Debug, Clone)]
pub(crate) struct VectorRecord {
    pub(crate) id: VectorId,
    pub(crate) vector: Vec<f32>,
}

#[derive(Clone, Copy)]
pub(crate) enum Metric {
    L2,
}
impl Metric {
    pub(crate) fn score(&self, query: &[f32], vector: &[f32]) -> f32 {
        -crate::distance::squared_l2(query, vector)
    }
}

pub(crate) fn validate_vector(dimension: usize, vector: &[f32]) -> Result<()> {
    if vector.is_empty() {
        return Err(Error::EmptyVector);
    }
    if vector.len() != dimension {
        return Err(Error::DimensionMismatch {
            expected: dimension,
            actual: vector.len(),
        });
    }
    if vector.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFiniteVector);
    }
    Ok(())
}
