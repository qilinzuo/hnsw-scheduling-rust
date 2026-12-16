//! A standalone, squared-L2-only extraction of rustv's HNSW prototype.
//! Scores retain rustv semantics: negative squared L2, larger is better.
//! The extraction baseline is tagged; current insertion uses layer validation and diverse neighbor selection.
//! This remains a prototype, not an optimized HNSW implementation.
mod dense_flat;
mod distance;
mod error;
mod flat;
mod hnsw;
mod query_stats;
mod search_workspace;
mod types;

pub use dense_flat::DenseFlatIndex;
pub use error::{Error, Result};
pub use flat::FlatIndex;
pub use hnsw::{HnswIndex, PackedQueryView};
pub use query_stats::QueryStats;
pub use search_workspace::SearchWorkspace;
pub use types::{HnswConfig, SearchResult, VectorId};

/// Index interface without tenant/database plumbing.
pub trait VectorIndex {
    /// Insert a vector, replacing an existing ID using upstream delete/reinsert semantics.
    fn upsert(&mut self, id: VectorId, vector: Vec<f32>) -> Result<()>;
    /// Physically remove a node and its incident references; does not repair connectivity.
    fn delete(&mut self, id: VectorId) -> bool;
    fn contains(&self, id: VectorId) -> bool;
    fn is_empty(&self) -> bool;
    fn len(&self) -> usize;
    /// Validate the query even for k=0; return descending score, ascending ID.
    fn search(&self, query: &[f32], top_k: usize) -> Result<Vec<SearchResult>>;
}

#[cfg(test)]
mod upstream_reference;

#[cfg(test)]
mod quality_tests;

#[cfg(test)]
mod parameter_quality;

#[cfg(test)]
#[path = "../research/rq1_protocol.rs"]
mod rq1_protocol;

#[cfg(test)]
#[path = "../research/rq1_protocol_tests.rs"]
mod rq1_protocol_tests;

#[cfg(test)]
mod batch_tests;

mod prefetch;
