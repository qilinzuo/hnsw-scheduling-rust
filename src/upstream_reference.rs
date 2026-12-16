// Frozen algorithm excerpts from rustv commit a8879aea13aa7c75a40a7da11eb7ef1ba8441e45.
// Only database trait/kind plumbing and unused records() removed. Test-only.
#![allow(dead_code)]
use crate::HnswConfig;
use crate::types::VectorRecord;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
#[derive(Clone, Copy)]
enum Metric {
    L2,
}
impl Metric {
    fn score(self, query: &[f32], vector: &[f32]) -> f32 {
        -crate::distance::squared_l2(query, vector)
    }
}
struct SearchResult {
    id: u64,
    score: f32,
    tenant: String,
}
type VectorId = u64;
#[derive(Debug, Clone, Default)]
pub(crate) struct HnswIndex {
    config: HnswConfig,
    records: HashMap<VectorId, VectorRecord>,
    levels: HashMap<VectorId, usize>,
    layers: Vec<HashMap<VectorId, Vec<VectorId>>>,
    entry_point: Option<VectorId>,
}

impl HnswIndex {
    fn upsert(&mut self, id: VectorId, vector: Vec<f32>) {
        if self.records.contains_key(&id) {
            self.delete(id);
        }
        self.insert_new(id, vector);
    }

    fn delete(&mut self, id: VectorId) -> bool {
        let removed = self.records.remove(&id).is_some();
        if removed {
            self.levels.remove(&id);
            for layer in &mut self.layers {
                layer.remove(&id);
                for neighbors in layer.values_mut() {
                    neighbors.retain(|neighbor| *neighbor != id);
                }
            }
            if self.entry_point == Some(id) {
                self.entry_point = self.best_entry_point();
            }
        }
        removed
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

    fn search(
        &self,
        tenant: &str,
        query: &[f32],
        metric: Metric,
        top_k: usize,
    ) -> Vec<SearchResult> {
        let candidates = self.search_candidate_ids(query, metric, top_k.max(self.config.ef_search));
        let mut results = candidates
            .into_iter()
            .filter_map(|id| self.records.get(&id))
            .map(|record| SearchResult {
                tenant: tenant.to_owned(),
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
        results
    }
}

impl HnswIndex {
    fn new(config: HnswConfig) -> Self {
        Self {
            config,
            records: HashMap::new(),
            levels: HashMap::new(),
            layers: Vec::new(),
            entry_point: None,
        }
    }
    fn insert_new(&mut self, id: VectorId, vector: Vec<f32>) {
        let level = level_for_id(id, self.config.max_level);
        self.ensure_layer(level);
        let neighbors_by_layer = (0..=level)
            .map(|layer| self.select_neighbors_for_insert(&vector, layer))
            .collect::<Vec<_>>();

        self.records.insert(id, VectorRecord { id, vector });
        self.levels.insert(id, level);

        for (layer_index, neighbors) in neighbors_by_layer.into_iter().enumerate() {
            self.layers[layer_index].insert(id, neighbors.clone());
            for neighbor in neighbors {
                let neighbor_edges = self.layers[layer_index].entry(neighbor).or_default();
                if !neighbor_edges.contains(&id) {
                    neighbor_edges.push(id);
                }
                self.trim_neighbors(neighbor, layer_index);
            }
        }

        if self
            .entry_point
            .and_then(|entry| self.levels.get(&entry).copied())
            .is_none_or(|entry_level| level > entry_level)
        {
            self.entry_point = Some(id);
        }
    }

    fn ensure_layer(&mut self, level: usize) {
        while self.layers.len() <= level {
            self.layers.push(HashMap::new());
        }
    }

    fn select_neighbors_for_insert(&self, vector: &[f32], layer: usize) -> Vec<VectorId> {
        if self.records.is_empty() {
            return Vec::new();
        }

        let mut candidates = self.search_candidate_ids_at_layer(
            vector,
            Metric::L2,
            self.config.ef_construction,
            layer,
        );
        candidates.sort_by(|left, right| {
            let left_distance = self
                .records
                .get(left)
                .map(|record| crate::distance::squared_l2(vector, &record.vector))
                .unwrap_or(f32::MAX);
            let right_distance = self
                .records
                .get(right)
                .map(|record| crate::distance::squared_l2(vector, &record.vector))
                .unwrap_or(f32::MAX);
            left_distance
                .partial_cmp(&right_distance)
                .unwrap_or(Ordering::Equal)
                .then_with(|| left.cmp(right))
        });
        candidates
            .into_iter()
            .take(self.config.max_neighbors)
            .collect()
    }

    fn trim_neighbors(&mut self, id: VectorId, layer: usize) {
        let Some(record) = self.records.get(&id) else {
            return;
        };
        let vector = record.vector.clone();
        if let Some(neighbors) = self
            .layers
            .get_mut(layer)
            .and_then(|layer_edges| layer_edges.get_mut(&id))
        {
            neighbors.sort_by(|left, right| {
                let left_distance = self
                    .records
                    .get(left)
                    .map(|record| crate::distance::squared_l2(&vector, &record.vector))
                    .unwrap_or(f32::MAX);
                let right_distance = self
                    .records
                    .get(right)
                    .map(|record| crate::distance::squared_l2(&vector, &record.vector))
                    .unwrap_or(f32::MAX);
                left_distance
                    .partial_cmp(&right_distance)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| left.cmp(right))
            });
            neighbors.truncate(self.config.max_neighbors);
        }
    }

    fn search_candidate_ids(&self, query: &[f32], metric: Metric, ef: usize) -> Vec<VectorId> {
        let Some(entry_point) = self.entry_point else {
            return Vec::new();
        };
        let entry_point = self.search_entry_point(query, metric, entry_point);

        self.search_candidate_ids_from(query, metric, ef, 0, entry_point)
    }

    fn search_entry_point(&self, query: &[f32], metric: Metric, mut current: VectorId) -> VectorId {
        for layer in (1..self.layers.len()).rev() {
            current = self.greedy_search_layer(query, metric, layer, current);
        }
        current
    }

    fn greedy_search_layer(
        &self,
        query: &[f32],
        metric: Metric,
        layer: usize,
        mut current: VectorId,
    ) -> VectorId {
        let mut current_score = self.score_for_id(current, query, metric);
        let mut changed = true;

        while changed {
            changed = false;
            for neighbor in self.neighbors_at(current, layer) {
                let score = self.score_for_id(*neighbor, query, metric);
                if score > current_score {
                    current = *neighbor;
                    current_score = score;
                    changed = true;
                }
            }
        }

        current
    }

    fn search_candidate_ids_at_layer(
        &self,
        query: &[f32],
        metric: Metric,
        ef: usize,
        layer: usize,
    ) -> Vec<VectorId> {
        let Some(entry_point) = self.entry_point else {
            return Vec::new();
        };
        let entry_point = if layer == 0 {
            self.search_entry_point(query, metric, entry_point)
        } else {
            self.greedy_search_layer(query, metric, layer, entry_point)
        };

        self.search_candidate_ids_from(query, metric, ef, layer, entry_point)
    }

    fn search_candidate_ids_from(
        &self,
        query: &[f32],
        metric: Metric,
        ef: usize,
        layer: usize,
        entry_point: VectorId,
    ) -> Vec<VectorId> {
        let entry_score = self.score_for_id(entry_point, query, metric);
        let mut visited = HashSet::from([entry_point]);
        let mut candidates = BinaryHeap::from([ScoredPoint::new(entry_point, entry_score)]);
        let mut results = vec![ScoredPoint::new(entry_point, entry_score)];

        while let Some(candidate) = candidates.pop() {
            if results.len() >= ef {
                let worst = worst_score(&results);
                if candidate.score < worst {
                    break;
                }
            }

            for neighbor in self.neighbors_at(candidate.id, layer) {
                if !visited.insert(*neighbor) {
                    continue;
                }

                let score = self.score_for_id(*neighbor, query, metric);
                let should_keep =
                    results.len() < ef || score > worst_score(&results) || results.is_empty();
                if should_keep {
                    candidates.push(ScoredPoint::new(*neighbor, score));
                    results.push(ScoredPoint::new(*neighbor, score));
                    prune_results(&mut results, ef);
                }
            }
        }

        results.sort();
        results.reverse();
        results.into_iter().map(|candidate| candidate.id).collect()
    }

    fn neighbors_at(&self, id: VectorId, layer: usize) -> &[VectorId] {
        self.layers
            .get(layer)
            .and_then(|layer_edges| layer_edges.get(&id))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    fn best_entry_point(&self) -> Option<VectorId> {
        self.records.keys().copied().max_by(|left, right| {
            self.levels
                .get(left)
                .copied()
                .unwrap_or(0)
                .cmp(&self.levels.get(right).copied().unwrap_or(0))
                .then_with(|| right.cmp(left))
        })
    }

    fn score_for_id(&self, id: VectorId, query: &[f32], metric: Metric) -> f32 {
        self.records
            .get(&id)
            .map(|record| metric.score(query, &record.vector))
            .unwrap_or(f32::NEG_INFINITY)
    }
}

fn level_for_id(id: VectorId, max_level: usize) -> usize {
    let mut hash = id.wrapping_add(0x9e3779b97f4a7c15);
    hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d049bb133111eb);
    hash ^= hash >> 31;

    let mut level = 0;
    while level < max_level && hash & 0b11 == 0 {
        level += 1;
        hash >>= 2;
    }
    level
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ScoredPoint {
    id: VectorId,
    score: f32,
}

impl ScoredPoint {
    fn new(id: VectorId, score: f32) -> Self {
        Self { id, score }
    }
}

impl Eq for ScoredPoint {}

impl Ord for ScoredPoint {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .partial_cmp(&other.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.id.cmp(&self.id))
    }
}

impl PartialOrd for ScoredPoint {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn prune_results(results: &mut Vec<ScoredPoint>, ef: usize) {
    results.sort();
    results.reverse();
    results.truncate(ef);
}

fn worst_score(results: &[ScoredPoint]) -> f32 {
    results
        .iter()
        .map(|candidate| candidate.score)
        .min_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal))
        .unwrap_or(f32::NEG_INFINITY)
}

pub(crate) struct ReferenceTopology {
    pub(crate) levels: Vec<(u64, usize)>,
    pub(crate) layers: Vec<Vec<(u64, Vec<u64>)>>,
    pub(crate) entry_point: Option<u64>,
}

pub(crate) fn topology(records: &[(u64, Vec<f32>)], config: HnswConfig) -> ReferenceTopology {
    let mut index = HnswIndex::new(config);
    for (id, vector) in records {
        index.upsert(*id, vector.clone());
    }
    let mut levels: Vec<_> = index.levels.into_iter().collect();
    levels.sort();
    let layers = index
        .layers
        .into_iter()
        .map(|layer| {
            let mut rows: Vec<_> = layer.into_iter().collect();
            rows.sort_by_key(|row| row.0);
            rows
        })
        .collect();
    ReferenceTopology {
        levels,
        layers,
        entry_point: index.entry_point,
    }
}

pub(crate) fn evaluate(
    records: &[(u64, Vec<f32>)],
    queries: &[Vec<f32>],
    config: HnswConfig,
    k: usize,
) -> Vec<Vec<(u64, f32)>> {
    let mut index = HnswIndex::new(config);
    for (id, vector) in records {
        index.upsert(*id, vector.clone());
    }
    queries
        .iter()
        .map(|q| {
            index
                .search("tenant-a", q, Metric::L2, k)
                .into_iter()
                .map(|r| (r.id, r.score))
                .collect()
        })
        .collect()
}

/// Adapter for comparing the frozen search logic on an identical repaired graph.
/// The original insertion/search implementation above remains unchanged.
pub(crate) fn evaluate_on_topology(
    records: &[(u64, Vec<f32>)],
    queries: &[Vec<f32>],
    config: HnswConfig,
    k: usize,
    topology: &ReferenceTopology,
) -> Vec<Vec<(u64, f32)>> {
    let index = HnswIndex {
        config,
        records: records
            .iter()
            .map(|(id, vector)| {
                (
                    *id,
                    VectorRecord {
                        id: *id,
                        vector: vector.clone(),
                    },
                )
            })
            .collect(),
        levels: topology.levels.iter().copied().collect(),
        layers: topology
            .layers
            .iter()
            .map(|rows| rows.iter().cloned().collect())
            .collect(),
        entry_point: topology.entry_point,
    };
    queries
        .iter()
        .map(|query| {
            index
                .search("tenant-a", query, Metric::L2, k)
                .into_iter()
                .map(|r| (r.id, r.score))
                .collect()
        })
        .collect()
}
