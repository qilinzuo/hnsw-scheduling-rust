use super::{HnswIndex, QueryGraph};
use crate::{Error, QueryStats, Result, SearchResult, SearchWorkspace, VectorId};

struct PackedLayer {
    members: Vec<bool>,
    offsets: Vec<usize>,
    neighbors: Vec<VectorId>,
}

/// Research-only, read-only representation of an existing graph.
pub struct PackedQueryView<'a> {
    source: &'a HnswIndex,
    ids: Vec<VectorId>,
    vectors: Vec<f32>,
    layers: Vec<PackedLayer>,
    entry: Option<VectorId>,
}

impl<'a> PackedQueryView<'a> {
    pub fn new(source: &'a HnswIndex) -> Result<Self> {
        let invalid = Error::InvalidConfiguration;
        let mut ids: Vec<_> = source.records.keys().copied().collect();
        ids.sort_unstable();
        let slot = |id| {
            ids.binary_search(&id)
                .ok()
                .and_then(|position| VectorId::try_from(position).ok())
                .ok_or_else(|| invalid("packed graph references an unknown node"))
        };
        let entry = source.entry_point.map(slot).transpose()?;
        let vector_len = ids
            .len()
            .checked_mul(source.dimension)
            .ok_or_else(|| invalid("packed vector length overflow"))?;
        let offset_len = ids
            .len()
            .checked_add(1)
            .ok_or_else(|| invalid("packed offset length overflow"))?;
        let mut vectors = Vec::new();
        vectors
            .try_reserve_exact(vector_len)
            .map_err(|_| invalid("cannot allocate packed vectors"))?;
        for id in &ids {
            let vector = &source.records[id].vector;
            if vector.len() != source.dimension {
                return Err(invalid("inconsistent packed vector dimension"));
            }
            vectors.extend_from_slice(vector);
        }
        let mut layers = Vec::with_capacity(source.layers.len());
        for nodes in &source.layers {
            let mut layer = PackedLayer {
                members: vec![false; ids.len()],
                offsets: Vec::new(),
                neighbors: Vec::new(),
            };
            let edge_count = nodes
                .values()
                .try_fold(0usize, |count, neighbors| {
                    count.checked_add(neighbors.len())
                })
                .ok_or_else(|| invalid("packed edge count overflow"))?;
            layer
                .offsets
                .try_reserve_exact(offset_len)
                .map_err(|_| invalid("cannot allocate packed offsets"))?;
            layer
                .neighbors
                .try_reserve_exact(edge_count)
                .map_err(|_| invalid("cannot allocate packed edges"))?;
            layer.offsets.push(0);
            let mut members = 0;
            for (position, id) in ids.iter().enumerate() {
                if let Some(neighbors) = nodes.get(id) {
                    members += 1;
                    layer.members[position] = true;
                    for neighbor in neighbors {
                        if !nodes.contains_key(neighbor) {
                            return Err(invalid("packed edge leaves its layer"));
                        }
                        layer.neighbors.push(slot(*neighbor)?);
                    }
                }
                layer.offsets.push(layer.neighbors.len());
            }
            if members != nodes.len() {
                return Err(invalid("packed layer references an unknown member"));
            }
            layers.push(layer);
        }
        Ok(Self {
            source,
            ids,
            vectors,
            layers,
            entry,
        })
    }

    /// Check the decoded view against the source before running timed queries.
    pub fn verify_graph(&self) -> bool {
        self.entry.map(|slot| self.external_id(slot)) == self.source.entry_point
            && self.ids.len() == self.source.records.len()
            && self.layer_count() == self.source.layers.len()
            && self.ids.iter().enumerate().all(|(slot, &id)| {
                let slot = slot as VectorId;
                self.vector(slot)
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(self.source.records[&id].vector.iter().map(|x| x.to_bits()))
                    && (0..self.layer_count()).all(|layer| {
                        self.has_member(slot, layer) == self.source.has_member(id, layer)
                            && self
                                .neighbors_at(slot, layer)
                                .iter()
                                .map(|&next| self.external_id(next))
                                .eq(self.source.neighbors_at(id, layer).iter().copied())
                    })
            })
    }

    /// Bytes occupied by buffer elements, excluding allocation overhead and capacity.
    pub fn buffer_payload_bytes(&self) -> usize {
        std::mem::size_of_val(self.ids.as_slice())
            + std::mem::size_of_val(self.vectors.as_slice())
            + self
                .layers
                .iter()
                .map(|layer| {
                    std::mem::size_of_val(layer.members.as_slice())
                        + std::mem::size_of_val(layer.offsets.as_slice())
                        + std::mem::size_of_val(layer.neighbors.as_slice())
                })
                .sum::<usize>()
    }

    #[inline(never)]
    pub fn search<const B: usize, const W: usize, const COLLECT: bool>(
        &self,
        query: &[f32],
        top_k: usize,
        workspace: &mut SearchWorkspace,
    ) -> Result<(Vec<SearchResult>, QueryStats)> {
        if !matches!((B, W), (0, 0) | (8, 2)) {
            return Err(Error::InvalidConfiguration("unsupported packed schedule"));
        }
        self.search_in_workspace::<COLLECT, B, W, true, 0, true>(query, top_k, workspace, None)
    }
}

impl QueryGraph for PackedQueryView<'_> {
    fn dimension(&self) -> usize {
        self.source.dimension
    }
    fn ef_search(&self) -> usize {
        self.source.config.ef_search
    }
    fn entry(&self) -> Option<VectorId> {
        self.entry
    }
    fn layer_count(&self) -> usize {
        self.layers.len()
    }
    fn has_member(&self, id: VectorId, layer: usize) -> bool {
        self.layers[layer].members[id as usize]
    }
    fn neighbors_at(&self, id: VectorId, layer: usize) -> &[VectorId] {
        let layer = &self.layers[layer];
        let id = id as usize;
        &layer.neighbors[layer.offsets[id]..layer.offsets[id + 1]]
    }
    fn vector(&self, id: VectorId) -> Option<&[f32]> {
        let start = id as usize * self.dimension();
        Some(&self.vectors[start..start + self.dimension()])
    }
    fn external_id(&self, id: VectorId) -> VectorId {
        self.ids[id as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HnswConfig, VectorIndex};

    fn compare(index: &HnswIndex, query: &[f32], top_k: usize) {
        let view = PackedQueryView::new(index).unwrap();
        assert!(view.verify_graph());
        let mut workspace = SearchWorkspace::with_dense_visited(index.len());
        let (expected, mut stats) = index
            .search_with_workspace_and_stats(query, top_k, &mut workspace)
            .unwrap();
        stats.visited_capacity = 0;
        stats.visited_capacity_growths = 0;
        for (actual, mut observed) in [
            view.search::<0, 0, true>(query, top_k, &mut workspace)
                .unwrap(),
            view.search::<8, 2, true>(query, top_k, &mut workspace)
                .unwrap(),
        ] {
            let bits = |points: &[SearchResult]| {
                points
                    .iter()
                    .map(|p| (p.id, p.score.to_bits()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(&expected), bits(&actual));
            observed.visited_capacity = 0;
            observed.visited_capacity_growths = 0;
            assert_eq!(stats, observed);
        }
        assert!(
            view.search::<0, 0, true>(&[f32::NAN; 3], top_k, &mut workspace)
                .is_err()
        );
    }

    #[test]
    fn packed_matches_sparse_tied_multilayer_graph_and_updates() {
        let mut index = HnswIndex::new(3, HnswConfig::new(4, 16, 12, 6).unwrap()).unwrap();
        compare(&index, &[0.0; 3], 1);
        for id in (0..32).rev().map(|i| i * 13).chain([u64::MAX]) {
            index.upsert(id, vec![-0.0, 1.0, -1.0]).unwrap();
        }
        assert!(index.layers.len() > 1);
        for k in [0, 1, 7, 40] {
            compare(&index, &[0.0; 3], k);
        }
        compare(&index, &[f32::MAX; 3], 7);
        assert!(index.delete(13));
        index.upsert(u64::MAX, vec![0.0; 3]).unwrap();
        compare(&index, &[0.0; 3], 7);
    }
}
