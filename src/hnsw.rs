// Derived from rustv/src/index.rs; see docs/provenance.md.
use crate::types::{Metric, VectorRecord, validate_vector};
use crate::{
    Error, HnswConfig, QueryStats, Result, SearchResult, SearchWorkspace, VectorId, VectorIndex,
};
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet};
#[derive(Debug, Clone)]
pub struct HnswIndex {
    config: HnswConfig,
    dimension: usize,
    records: HashMap<VectorId, VectorRecord>,
    levels: HashMap<VectorId, usize>,
    layers: Vec<HashMap<VectorId, Vec<VectorId>>>,
    entry_point: Option<VectorId>,
}

impl VectorIndex for HnswIndex {
    fn upsert(&mut self, id: VectorId, vector: Vec<f32>) -> Result<()> {
        validate_vector(self.dimension, &vector)?;
        if self.records.contains_key(&id) {
            self.delete(id);
        }
        self.insert_new(id, vector);
        Ok(())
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

    fn search(&self, query: &[f32], top_k: usize) -> Result<Vec<SearchResult>> {
        self.search_observed::<false>(query, top_k)
            .map(|(results, _)| results)
    }
}

impl HnswIndex {
    /// Collect logical query operations on the same algorithm as `search`.
    /// This path is for diagnosis; measure latency using ordinary `search`.
    pub fn search_with_stats(
        &self,
        query: &[f32],
        top_k: usize,
    ) -> Result<(Vec<SearchResult>, QueryStats)> {
        self.search_observed::<true>(query, top_k)
    }

    /// Reuse caller-owned visited allocation. Reset is part of this call.
    /// Invalid input leaves both the index and workspace unchanged.
    pub fn search_with_workspace(
        &self,
        query: &[f32],
        top_k: usize,
        workspace: &mut SearchWorkspace,
    ) -> Result<Vec<SearchResult>> {
        self.search_in_workspace::<false, 0, 0, false, 0, false>(query, top_k, workspace, None)
            .map(|(results, _)| results)
    }

    pub fn search_with_workspace_and_stats(
        &self,
        query: &[f32],
        top_k: usize,
        workspace: &mut SearchWorkspace,
    ) -> Result<(Vec<SearchResult>, QueryStats)> {
        self.search_in_workspace::<true, 0, 0, false, 0, false>(query, top_k, workspace, None)
    }

    /// Experimental neighbor staging: score B adjacent IDs, then admit them
    /// in original order. No prefetch, SIMD, or interleaved distance reduction.
    #[doc(hidden)]
    pub fn search_with_neighbor_batch<const B: usize, const COLLECT: bool>(
        &self,
        query: &[f32],
        top_k: usize,
        workspace: &mut SearchWorkspace,
    ) -> Result<(Vec<SearchResult>, QueryStats)> {
        if !matches!(B, 1 | 4 | 8) {
            return Err(Error::InvalidConfiguration(
                "research batch must be 1, 4 or 8",
            ));
        }
        self.search_in_workspace::<COLLECT, B, 0, false, 0, false>(query, top_k, workspace, None)
    }

    /// Experimental B=8 kernel. Each distance retains sequential FP32
    /// accumulation; W only interleaves independent vectors. No prefetch.
    #[doc(hidden)]
    pub fn search_with_interleaved_batch<const W: usize, const COLLECT: bool>(
        &self,
        query: &[f32],
        top_k: usize,
        workspace: &mut SearchWorkspace,
    ) -> Result<(Vec<SearchResult>, QueryStats)> {
        if !matches!(W, 1 | 2 | 4) {
            return Err(Error::InvalidConfiguration(
                "research width must be 1, 2 or 4",
            ));
        }
        self.search_in_workspace::<COLLECT, 8, W, false, 0, false>(query, top_k, workspace, None)
    }

    /// Experimental fixed-width rewrite of the existing B=8 gather kernel.
    /// Full groups use explicit accumulators; tails use original scalar L2.
    #[doc(hidden)]
    pub fn search_with_specialized_batch<const W: usize, const COLLECT: bool>(
        &self,
        query: &[f32],
        top_k: usize,
        workspace: &mut SearchWorkspace,
    ) -> Result<(Vec<SearchResult>, QueryStats)> {
        if !matches!(W, 1 | 2 | 4) {
            return Err(Error::InvalidConfiguration(
                "research width must be 1, 2 or 4",
            ));
        }
        self.search_with_fixed_schedule::<8, W, COLLECT>(query, top_k, workspace)
    }

    /// Experimental B/W combinations sharing the fixed-width L2 kernel.
    #[doc(hidden)]
    pub fn search_with_fixed_schedule<const B: usize, const W: usize, const COLLECT: bool>(
        &self,
        query: &[f32],
        top_k: usize,
        workspace: &mut SearchWorkspace,
    ) -> Result<(Vec<SearchResult>, QueryStats)> {
        if !matches!(B, 4 | 8) || !matches!(W, 1 | 2 | 4) {
            return Err(Error::InvalidConfiguration(
                "fixed schedule requires B=4/8 and W=1/2/4",
            ));
        }
        self.search_in_workspace::<COLLECT, B, W, true, 0, false>(query, top_k, workspace, None)
    }

    /// Experimental B8/W2 read hint. P counts subsequent vector groups.
    #[doc(hidden)]
    pub fn search_with_prefetched_batch<const P: usize, const COLLECT: bool>(
        &self,
        query: &[f32],
        top_k: usize,
        workspace: &mut SearchWorkspace,
    ) -> Result<(Vec<SearchResult>, QueryStats)> {
        if P > 1 {
            return Err(Error::InvalidConfiguration(
                "prefetch distance must be 0 or 1",
            ));
        }
        if P != 0 && !crate::prefetch::SUPPORTED {
            return Err(Error::InvalidConfiguration(
                "prefetch unsupported on this architecture",
            ));
        }
        self.search_in_workspace::<COLLECT, 8, 2, true, P, false>(query, top_k, workspace, None)
    }

    /// Query-only output-selection pilot, using the existing fixed B8W2 kernel.
    #[doc(hidden)]
    pub fn search_with_partial_output<const COLLECT: bool>(
        &self,
        query: &[f32],
        top_k: usize,
        workspace: &mut SearchWorkspace,
    ) -> Result<(Vec<SearchResult>, QueryStats)> {
        self.search_in_workspace::<COLLECT, 8, 2, true, 0, false>(
            query,
            top_k,
            workspace,
            Some(top_k),
        )
    }

    /// Shared runtime entry for output-selection controls; never used by construction.
    #[doc(hidden)]
    #[inline(never)]
    pub fn search_with_runtime_output<const COLLECT: bool>(
        &self,
        query: &[f32],
        top_k: usize,
        workspace: &mut SearchWorkspace,
        select_output: bool,
    ) -> Result<(Vec<SearchResult>, QueryStats)> {
        let output_k = std::hint::black_box(select_output).then_some(top_k);
        self.search_in_workspace::<COLLECT, 8, 2, true, 0, false>(query, top_k, workspace, output_k)
    }

    fn search_observed<const COLLECT: bool>(
        &self,
        query: &[f32],
        top_k: usize,
    ) -> Result<(Vec<SearchResult>, QueryStats)> {
        self.search_in_workspace::<COLLECT, 0, 0, false, 0, false>(
            query,
            top_k,
            &mut SearchWorkspace::new(),
            None,
        )
    }

    /// Research control: original or fixed B8W2, full output sort, with
    /// compile-time selected visited storage. Dense marks need a workspace
    /// prepared with `with_dense_visited`; IDs outside its range fall back.
    #[doc(hidden)]
    #[inline(never)]
    pub fn search_with_visited_control<
        const DENSE: bool,
        const SCHEDULED: bool,
        const COLLECT: bool,
    >(
        &self,
        query: &[f32],
        top_k: usize,
        workspace: &mut SearchWorkspace,
    ) -> Result<(Vec<SearchResult>, QueryStats)> {
        if SCHEDULED {
            self.search_in_workspace::<COLLECT, 8, 2, true, 0, DENSE>(query, top_k, workspace, None)
        } else {
            self.search_in_workspace::<COLLECT, 0, 0, false, 0, DENSE>(
                query, top_k, workspace, None,
            )
        }
    }

    /// Research-only decomposition on generation-marked visited storage.
    /// (0,0): original; (8,0): scalar staging; (8,1): gathered scalar;
    /// (8,2): gathered fixed-width pair. All retain full output sorting.
    #[doc(hidden)]
    #[inline(never)]
    pub fn search_with_dense_schedule<const B: usize, const W: usize, const COLLECT: bool>(
        &self,
        query: &[f32],
        top_k: usize,
        workspace: &mut SearchWorkspace,
    ) -> Result<(Vec<SearchResult>, QueryStats)> {
        if !matches!((B, W), (0, 0) | (8, 0) | (8, 1) | (8, 2)) {
            return Err(Error::InvalidConfiguration("unsupported dense schedule"));
        }
        self.search_in_workspace::<COLLECT, B, W, true, 0, true>(query, top_k, workspace, None)
    }

    pub fn new(dimension: usize, config: HnswConfig) -> Result<Self> {
        if dimension == 0 {
            return Err(Error::EmptyVector);
        }
        config.validate()?;
        Ok(Self {
            dimension,
            config,
            records: HashMap::new(),
            levels: HashMap::new(),
            layers: Vec::new(),
            entry_point: None,
        })
    }

    pub fn config(&self) -> HnswConfig {
        self.config
    }

    /// Change query width without rebuilding or changing graph topology.
    pub fn set_ef_search(&mut self, ef_search: usize) -> Result<()> {
        if ef_search == 0 {
            return Err(Error::InvalidConfiguration("ef_search must be positive"));
        }
        self.config.ef_search = ef_search;
        Ok(())
    }
    #[cfg(test)]
    pub(crate) fn reachable_from_query(&self, query: &[f32]) -> (VectorId, HashSet<VectorId>) {
        let entry = self.search_entry_point(query, Metric::L2, self.entry_point.unwrap());
        let mut visited = HashSet::from([entry]);
        let mut pending = vec![entry];
        while let Some(id) = pending.pop() {
            for &neighbor in self.neighbors_at(id, 0) {
                if visited.insert(neighbor) {
                    pending.push(neighbor);
                }
            }
        }
        (entry, visited)
    }

    fn insert_new(&mut self, id: VectorId, vector: Vec<f32>) {
        let level = level_for_id(id, self.config.max_level);
        self.ensure_layer(level);
        let mut neighbors_by_layer = vec![Vec::new(); level + 1];
        if let Some(mut entry) = self.entry_point {
            let entry_level = self.levels[&entry];
            for layer in ((level + 1)..=entry_level).rev() {
                entry = self.greedy_search_layer(&vector, Metric::L2, layer, entry);
            }
            for layer in (0..=level.min(entry_level)).rev() {
                let candidates = self.search_candidate_ids_from(
                    &vector,
                    Metric::L2,
                    self.config.ef_construction,
                    layer,
                    entry,
                );
                if let Some(&nearest) = candidates.first() {
                    entry = nearest;
                }
                neighbors_by_layer[layer] = self.select_neighbors(&vector, candidates);
            }
        }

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

    fn select_neighbors(&self, vector: &[f32], mut candidates: Vec<VectorId>) -> Vec<VectorId> {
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
        // Prefer edges in different directions: a candidate covered by an
        // already selected, closer neighbor does not consume another slot.
        let mut selected = Vec::new();
        for candidate in candidates {
            let candidate_vector = &self.records[&candidate].vector;
            let distance = crate::distance::squared_l2(vector, candidate_vector);
            if selected.iter().all(|neighbor| {
                crate::distance::squared_l2(candidate_vector, &self.records[neighbor].vector)
                    >= distance
            }) {
                selected.push(candidate);
                if selected.len() == self.config.max_neighbors {
                    break;
                }
            }
        }
        selected
    }

    fn trim_neighbors(&mut self, id: VectorId, layer: usize) {
        let neighbors = self.neighbors_at(id, layer);
        if neighbors.len() <= self.config.max_neighbors {
            return;
        }
        let selected = self.select_neighbors(&self.records[&id].vector, neighbors.to_vec());
        self.layers[layer].insert(id, selected);
    }

    #[cfg(test)]
    fn search_entry_point(&self, query: &[f32], metric: Metric, current: VectorId) -> VectorId {
        self.search_entry_point_observed::<false>(
            query,
            metric,
            current,
            &mut QueryStats::default(),
        )
    }

    fn greedy_search_layer(
        &self,
        query: &[f32],
        metric: Metric,
        layer: usize,
        current: VectorId,
    ) -> VectorId {
        self.greedy_search_layer_observed::<false>(
            query,
            metric,
            layer,
            current,
            &mut QueryStats::default(),
        )
    }

    fn search_candidate_ids_from(
        &self,
        query: &[f32],
        metric: Metric,
        ef: usize,
        layer: usize,
        entry_point: VectorId,
    ) -> Vec<VectorId> {
        self.search_candidates_from_observed::<false, 0, 0, false, 0, false>(
            query,
            metric,
            SearchLimits { ef, output_k: None },
            layer,
            entry_point,
            &mut SearchWorkspace::new(),
        )
        .into_iter()
        .map(|point| point.id)
        .collect()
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
}

trait QueryGraph {
    fn dimension(&self) -> usize;
    fn ef_search(&self) -> usize;
    fn entry(&self) -> Option<VectorId>;
    fn layer_count(&self) -> usize;
    fn has_member(&self, id: VectorId, layer: usize) -> bool;
    fn neighbors_at(&self, id: VectorId, layer: usize) -> &[VectorId];
    fn vector(&self, id: VectorId) -> Option<&[f32]>;

    fn external_id(&self, id: VectorId) -> VectorId {
        id
    }

    fn search_in_workspace<
        const COLLECT: bool,
        const B: usize,
        const W: usize,
        const SPECIALIZED: bool,
        const P: usize,
        const DENSE: bool,
    >(
        &self,
        query: &[f32],
        top_k: usize,
        workspace: &mut SearchWorkspace,
        output_k: Option<usize>,
    ) -> Result<(Vec<SearchResult>, QueryStats)> {
        validate_vector(self.dimension(), query)?;
        workspace.reset();
        if DENSE {
            workspace.dense.reset();
        }
        let metric = Metric::L2;
        let candidates = self.search_candidates_observed::<COLLECT, B, W, SPECIALIZED, P, DENSE>(
            query,
            metric,
            SearchLimits {
                ef: top_k.max(self.ef_search()),
                output_k,
            },
            workspace,
        );
        if COLLECT {
            workspace.stats.visited_capacity = workspace.visited_capacity() as u64;
        }
        // Candidates already contain the scores computed during graph search
        // and are ordered by descending score, then ascending ID. The index is
        // immutable throughout this query, so re-fetching/re-scoring is redundant.
        let results = candidates
            .into_iter()
            .take(top_k)
            .map(|point| SearchResult {
                id: self.external_id(point.id),
                score: point.score,
            })
            .collect();
        Ok((results, workspace.stats))
    }

    fn search_candidates_observed<
        const COLLECT: bool,
        const B: usize,
        const W: usize,
        const SPECIALIZED: bool,
        const P: usize,
        const DENSE: bool,
    >(
        &self,
        query: &[f32],
        metric: Metric,
        limits: SearchLimits,
        workspace: &mut SearchWorkspace,
    ) -> Vec<ScoredPoint> {
        let Some(entry_point) = self.entry() else {
            return Vec::new();
        };
        let entry_point = self.search_entry_point_observed::<COLLECT>(
            query,
            metric,
            entry_point,
            &mut workspace.stats,
        );
        self.search_candidates_from_observed::<COLLECT, B, W, SPECIALIZED, P, DENSE>(
            query,
            metric,
            limits,
            0,
            entry_point,
            workspace,
        )
    }

    fn search_entry_point_observed<const COLLECT: bool>(
        &self,
        query: &[f32],
        metric: Metric,
        mut current: VectorId,
        stats: &mut QueryStats,
    ) -> VectorId {
        for layer in (1..self.layer_count()).rev() {
            current =
                self.greedy_search_layer_observed::<COLLECT>(query, metric, layer, current, stats);
        }
        current
    }

    fn greedy_search_layer_observed<const COLLECT: bool>(
        &self,
        query: &[f32],
        metric: Metric,
        layer: usize,
        mut current: VectorId,
        stats: &mut QueryStats,
    ) -> VectorId {
        let mut current_score =
            self.score_for_id_observed::<COLLECT>(current, query, metric, true, stats);
        let mut changed = true;

        while changed {
            changed = false;
            if COLLECT {
                stats.adjacency_lookups += 1;
            }
            for neighbor in self.neighbors_at(current, layer) {
                if COLLECT {
                    stats.upper_neighbor_visits += 1;
                }
                let score =
                    self.score_for_id_observed::<COLLECT>(*neighbor, query, metric, true, stats);
                if score > current_score {
                    current = *neighbor;
                    current_score = score;
                    changed = true;
                }
            }
        }

        current
    }

    fn search_candidates_from_observed<
        const COLLECT: bool,
        const B: usize,
        const W: usize,
        const SPECIALIZED: bool,
        const P: usize,
        const DENSE: bool,
    >(
        &self,
        query: &[f32],
        metric: Metric,
        limits: SearchLimits,
        layer: usize,
        entry_point: VectorId,
        workspace: &mut SearchWorkspace,
    ) -> Vec<ScoredPoint> {
        let SearchLimits { ef, output_k } = limits;
        let stats = &mut workspace.stats;
        let visited = &mut workspace.visited;
        let dense = &mut workspace.dense;
        debug_assert!(visited.is_empty());
        // A new highest-level insertion can request a layer in which the old
        // entry does not exist. Do not seed candidates/results with that node:
        // it would be selected and acquire invalid reverse edges in this layer.
        if COLLECT {
            stats.adjacency_lookups += 1;
        }
        if !self.has_member(entry_point, layer) {
            return Vec::new();
        }
        let entry_score =
            self.score_for_id_observed::<COLLECT>(entry_point, query, metric, false, stats);
        if COLLECT {
            stats.newly_visited_nodes += 1;
            stats.candidate_pushes += 1;
        }
        visit::<COLLECT, DENSE>(visited, dense, entry_point, stats);
        let mut candidates = BinaryHeap::from([ScoredPoint::new(entry_point, entry_score)]);
        let mut results = BinaryHeap::from([Reverse(ScoredPoint::new(entry_point, entry_score))]);
        if COLLECT {
            stats.result_heap_pushes += 1;
        }

        while let Some(candidate) = candidates.pop() {
            if COLLECT {
                stats.candidate_pops += 1;
            }
            if results.len() >= ef {
                let worst = worst_score_observed::<COLLECT>(&results, stats);
                if candidate.score < worst {
                    break;
                }
            }

            if COLLECT {
                stats.expanded_nodes += 1;
                stats.adjacency_lookups += 1;
            }
            if B == 0 {
                for neighbor in self.neighbors_at(candidate.id, layer) {
                    if COLLECT {
                        stats.bottom_neighbor_visits += 1;
                        stats.visited_checks += 1;
                    }
                    if !visit::<COLLECT, DENSE>(visited, dense, *neighbor, stats) {
                        continue;
                    }

                    if COLLECT {
                        stats.newly_visited_nodes += 1;
                    }
                    let score = self
                        .score_for_id_observed::<COLLECT>(*neighbor, query, metric, false, stats);
                    let should_keep = results.len() < ef
                        || score > worst_score_observed::<COLLECT>(&results, stats)
                        || results.is_empty();
                    if should_keep {
                        if COLLECT {
                            stats.result_admissions += 1;
                            stats.candidate_pushes += 1;
                        }
                        candidates.push(ScoredPoint::new(*neighbor, score));
                        keep_result::<COLLECT>(
                            &mut results,
                            ScoredPoint::new(*neighbor, score),
                            ef,
                            stats,
                        );
                    }
                }
            } else {
                for chunk in self.neighbors_at(candidate.id, layer).chunks(B) {
                    let mut staged = [None; B];
                    if W == 0 {
                        for (slot, neighbor) in staged.iter_mut().zip(chunk) {
                            if COLLECT {
                                stats.bottom_neighbor_visits += 1;
                                stats.visited_checks += 1;
                            }
                            if !visit::<COLLECT, DENSE>(visited, dense, *neighbor, stats) {
                                continue;
                            }
                            if COLLECT {
                                stats.newly_visited_nodes += 1;
                            }
                            let score = self.score_for_id_observed::<COLLECT>(
                                *neighbor, query, metric, false, stats,
                            );
                            *slot = Some(ScoredPoint::new(*neighbor, score));
                        }
                    } else {
                        let Metric::L2 = metric;
                        let mut vectors = [query; B];
                        let mut slots = [0usize; B];
                        let mut used = 0;
                        for (position, neighbor) in chunk.iter().enumerate() {
                            if COLLECT {
                                stats.bottom_neighbor_visits += 1;
                                stats.visited_checks += 1;
                            }
                            if !visit::<COLLECT, DENSE>(visited, dense, *neighbor, stats) {
                                continue;
                            }
                            if COLLECT {
                                stats.newly_visited_nodes += 1;
                                stats.record_lookups += 1;
                            }
                            if let Some(vector) = self.vector(*neighbor) {
                                if COLLECT {
                                    stats.distance_evaluations += 1;
                                }
                                vectors[used] = vector;
                                slots[used] = position;
                                used += 1;
                            } else {
                                staged[position] =
                                    Some(ScoredPoint::new(*neighbor, f32::NEG_INFINITY));
                            }
                        }
                        for (group_index, group) in vectors[..used].chunks(W).enumerate() {
                            if P != 0 {
                                let next = (group_index + P) * W;
                                if next < used {
                                    for vector in &vectors[next..used.min(next + W)] {
                                        crate::prefetch::read_start(vector);
                                    }
                                }
                            }
                            let mut sums = [0f32; W];
                            if SPECIALIZED {
                                match group {
                                    [a, b] if W == 2 => sums[..2].copy_from_slice(
                                        &crate::distance::squared_l2_pair(query, a, b),
                                    ),
                                    [a, b, c, d] if W == 4 => sums[..4].copy_from_slice(
                                        &crate::distance::squared_l2_quad(query, a, b, c, d),
                                    ),
                                    _ => {
                                        for (sum, vector) in sums.iter_mut().zip(group) {
                                            *sum = crate::distance::squared_l2(query, vector);
                                        }
                                    }
                                }
                            } else {
                                for (axis, value) in query.iter().enumerate() {
                                    for (lane, vector) in group.iter().enumerate() {
                                        let difference = value - vector[axis];
                                        sums[lane] += difference * difference;
                                    }
                                }
                            }
                            for (lane, sum) in sums.iter().take(group.len()).enumerate() {
                                let position = slots[group_index * W + lane];
                                staged[position] = Some(ScoredPoint::new(chunk[position], -*sum));
                            }
                        }
                    }
                    // Admissions must retain adjacency order: sorting a batch
                    // or delaying across expanded nodes changes the search.
                    for point in staged.into_iter().flatten() {
                        let should_keep = results.len() < ef
                            || point.score > worst_score_observed::<COLLECT>(&results, stats)
                            || results.is_empty();
                        if should_keep {
                            if COLLECT {
                                stats.result_admissions += 1;
                                stats.candidate_pushes += 1;
                            }
                            candidates.push(point);
                            keep_result::<COLLECT>(&mut results, point, ef, stats);
                        }
                    }
                }
            }
        }

        let mut results: Vec<_> = results
            .into_vec()
            .into_iter()
            .map(|point| point.0)
            .collect();
        order_output(&mut results, output_k);
        if COLLECT {
            stats.candidate_output_sort_items += results.len() as u64;
        }
        results
    }

    fn score_for_id_observed<const COLLECT: bool>(
        &self,
        id: VectorId,
        query: &[f32],
        metric: Metric,
        upper: bool,
        stats: &mut QueryStats,
    ) -> f32 {
        if COLLECT {
            stats.record_lookups += 1;
        }
        self.vector(id)
            .map(|vector| {
                if COLLECT {
                    stats.distance_evaluations += 1;
                    if upper {
                        stats.upper_distance_evaluations += 1;
                    }
                }
                metric.score(query, vector)
            })
            .unwrap_or(f32::NEG_INFINITY)
    }
}

impl QueryGraph for HnswIndex {
    fn dimension(&self) -> usize {
        self.dimension
    }
    fn ef_search(&self) -> usize {
        self.config.ef_search
    }
    fn entry(&self) -> Option<VectorId> {
        self.entry_point
    }
    fn layer_count(&self) -> usize {
        self.layers.len()
    }
    fn has_member(&self, id: VectorId, layer: usize) -> bool {
        self.layers
            .get(layer)
            .is_some_and(|nodes| nodes.contains_key(&id))
    }
    fn neighbors_at(&self, id: VectorId, layer: usize) -> &[VectorId] {
        HnswIndex::neighbors_at(self, id, layer)
    }
    fn vector(&self, id: VectorId) -> Option<&[f32]> {
        self.records.get(&id).map(|record| record.vector.as_slice())
    }
}

mod packed;
pub use packed::PackedQueryView;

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

#[derive(Clone, Copy)]
struct SearchLimits {
    ef: usize,
    output_k: Option<usize>,
}

fn order_output(results: &mut Vec<ScoredPoint>, output_k: Option<usize>) {
    if let Some(k) = output_k.filter(|&k| k < results.len()) {
        if k > 0 {
            results.select_nth_unstable_by(k, |a, b| b.cmp(a));
        }
        results.truncate(k);
    }
    results.sort();
    results.reverse();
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

#[cfg(test)]
fn prune_results(results: &mut Vec<ScoredPoint>, ef: usize) {
    results.sort();
    results.reverse();
    results.truncate(ef);
}

// Test-only sorted-vector oracle retained for the previous optimization.
#[cfg(test)]
fn worst_score_sorted(results: &[ScoredPoint]) -> f32 {
    debug_assert!(results.windows(2).all(|pair| pair[0] >= pair[1]));
    results
        .last()
        .map_or(f32::NEG_INFINITY, |point| point.score)
}

#[cfg(test)]
#[path = "hnsw_tests.rs"]
mod tests;

fn worst_score_observed<const COLLECT: bool>(
    results: &BinaryHeap<Reverse<ScoredPoint>>,
    stats: &mut QueryStats,
) -> f32 {
    if COLLECT {
        stats.worst_score_calls += 1;
        stats.worst_score_items += u64::from(!results.is_empty());
    }
    results
        .peek()
        .map_or(f32::NEG_INFINITY, |point| point.0.score)
}

fn keep_result<const COLLECT: bool>(
    results: &mut BinaryHeap<Reverse<ScoredPoint>>,
    point: ScoredPoint,
    ef: usize,
    stats: &mut QueryStats,
) {
    // Reverse puts the worst score first; on ties the larger ID is worst,
    // matching descending Vec sort followed by truncation.
    results.push(Reverse(point));
    if COLLECT {
        stats.result_heap_pushes += 1;
    }
    if results.len() > ef {
        results.pop();
        if COLLECT {
            stats.result_heap_pops += 1;
        }
    }
}

fn visit<const COLLECT: bool, const DENSE: bool>(
    visited: &mut HashSet<VectorId>,
    dense: &mut crate::search_workspace::DenseVisited,
    id: VectorId,
    stats: &mut QueryStats,
) -> bool {
    if DENSE {
        if let Some(fresh) = dense.insert(id) {
            return fresh;
        }
    }
    let before = if COLLECT { visited.capacity() } else { 0 };
    let inserted = visited.insert(id);
    if COLLECT {
        stats.visited_capacity_growths += u64::from(visited.capacity() != before);
    }
    inserted
}
