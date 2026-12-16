use super::*;

fn assert_layer_membership(index: &HnswIndex) {
    for (layer, nodes) in index.layers.iter().enumerate() {
        for (&id, neighbors) in nodes {
            assert!(
                index.levels[&id] >= layer,
                "node {id} has level {} but appears in layer {layer}",
                index.levels[&id]
            );
            for neighbor in neighbors {
                assert!(
                    index.levels[neighbor] >= layer,
                    "edge {id}->{neighbor} in layer {layer} targets level {}",
                    index.levels[neighbor]
                );
                assert!(nodes.contains_key(neighbor));
            }
        }
    }
    for (&id, &level) in &index.levels {
        for layer in 0..=level {
            assert!(index.layers[layer].contains_key(&id));
        }
    }
}

#[test]
fn new_highest_node_does_not_promote_the_old_entry() {
    // Stable hashes give node 0 level 0 and node 6 level 6.
    assert_eq!(level_for_id(0, 6), 0);
    assert_eq!(level_for_id(6, 6), 6);
    let mut index = HnswIndex::new(2, HnswConfig::default()).unwrap();
    index.upsert(0, vec![0., 0.]).unwrap();
    index.upsert(6, vec![1., 1.]).unwrap();
    assert_layer_membership(&index);
    assert_eq!(index.entry_point, Some(6));
    for layer in 1..=6 {
        assert_eq!(index.layers[layer].len(), 1);
        assert!(index.layers[layer][&6].is_empty());
    }
    assert_eq!(index.layers[0][&0], vec![6]);
    assert_eq!(index.layers[0][&6], vec![0]);
}

#[test]
fn layer_search_rejects_an_entry_outside_the_requested_layer() {
    let mut index = HnswIndex::new(2, HnswConfig::default()).unwrap();
    index.upsert(0, vec![0., 0.]).unwrap();
    assert!(
        index
            .search_candidate_ids_from(&[0.1, 0.1], Metric::L2, 8, 1, 0)
            .is_empty()
    );
    index.ensure_layer(1);
    assert!(
        index
            .search_candidate_ids_from(&[0.1, 0.1], Metric::L2, 8, 1, 0)
            .is_empty()
    );
    assert!(
        index
            .search_candidate_ids_from(&[0.1, 0.1], Metric::L2, 8, 0, 999)
            .is_empty()
    );
    assert_eq!(
        index.search_candidate_ids_from(&[0.1, 0.1], Metric::L2, 8, 0, 0),
        vec![0]
    );
}

fn snapshot(index: &HnswIndex) -> crate::upstream_reference::ReferenceTopology {
    let mut levels: Vec<_> = index
        .levels
        .iter()
        .map(|(&id, &level)| (id, level))
        .collect();
    levels.sort();
    let layers = index
        .layers
        .iter()
        .map(|layer| {
            let mut rows: Vec<_> = layer
                .iter()
                .map(|(&id, edges)| (id, edges.clone()))
                .collect();
            rows.sort_by_key(|row| row.0);
            rows
        })
        .collect();
    crate::upstream_reference::ReferenceTopology {
        levels,
        layers,
        entry_point: index.entry_point,
    }
}

fn assert_structure(index: &HnswIndex) {
    assert_layer_membership(index);
    for (&id, &level) in &index.levels {
        for layer in 0..=level {
            let edges = index.layers[layer]
                .get(&id)
                .expect("node exists below its level");
            assert!(edges.len() <= index.config.max_neighbors);
            let mut unique = HashSet::new();
            for neighbor in edges {
                assert_ne!(*neighbor, id);
                assert!(unique.insert(*neighbor));
                assert!(index.records.contains_key(neighbor));
            }
        }
    }
    if let Some(entry) = index.entry_point {
        assert_eq!(index.levels.get(&entry), index.levels.values().max());
    } else {
        assert!(index.is_empty());
    }
}

#[test]
fn multilayer_insert_delete_and_replace_preserve_structure() {
    let mut index = HnswIndex::new(2, HnswConfig::default()).unwrap();
    for id in 0..128 {
        index.upsert(id, vec![id as f32, id as f32]).unwrap();
    }
    assert!(index.layers.len() > 1);
    assert_structure(&index);
    assert_eq!(index.search(&[42.1, 42.1], 3).unwrap()[0].id, 42);
    let entry = index.entry_point.unwrap();
    assert!(index.delete(entry));
    index.upsert(42, vec![1000., 1000.]).unwrap();
    assert_structure(&index);
}

#[test]
fn search_matches_frozen_upstream_on_identical_repaired_graphs() {
    let base: Vec<_> = (0..160u64)
        .map(|id| {
            let center = (id % 4) as f32 * 20.;
            (
                id,
                vec![
                    center + ((id * 17) % 13) as f32 * 0.1,
                    center - ((id * 7) % 19) as f32 * 0.1,
                ],
            )
        })
        .collect();
    let queries = vec![
        vec![0.23, -0.37],
        vec![20.4, 19.7],
        vec![40.8, 39.5],
        vec![60.15, 59.25],
        vec![10.0, 10.0],
    ];
    for reverse in [false, true] {
        let mut records = base.clone();
        if reverse {
            records.reverse();
        }
        for ef in [1, 8, 32] {
            for k in [0, 1, 10, 200] {
                let config = HnswConfig::new(8, 32, ef, 6).unwrap();
                let mut index = HnswIndex::new(2, config).unwrap();
                for (id, vector) in &records {
                    index.upsert(*id, vector.clone()).unwrap();
                }
                assert_structure(&index);
                let expected = crate::upstream_reference::evaluate_on_topology(
                    &records,
                    &queries,
                    config,
                    k,
                    &snapshot(&index),
                );
                let mut workspace = SearchWorkspace::new();
                let mut reserved = SearchWorkspace::with_capacity(index.len());
                for (query, expected) in queries.iter().zip(expected) {
                    let actual: Vec<_> = index
                        .search(query, k)
                        .unwrap()
                        .into_iter()
                        .map(|r| (r.id, r.score))
                        .collect();
                    assert_eq!(actual, expected, "reverse={reverse}, ef={ef}, k={k}");
                    assert_eq!(
                        actual.iter().map(|p| p.1.to_bits()).collect::<Vec<_>>(),
                        expected.iter().map(|p| p.1.to_bits()).collect::<Vec<_>>()
                    );
                    let observed: Vec<_> = index
                        .search_with_stats(query, k)
                        .unwrap()
                        .0
                        .into_iter()
                        .map(|r| (r.id, r.score))
                        .collect();
                    assert_eq!(observed, actual, "observed path must be identical");
                    for scratch in [&mut workspace, &mut reserved] {
                        let (reused, stats) = index
                            .search_with_workspace_and_stats(query, k, scratch)
                            .unwrap();
                        assert_eq!(
                            reused
                                .iter()
                                .map(|p| (p.id, p.score.to_bits()))
                                .collect::<Vec<_>>(),
                            actual
                                .iter()
                                .map(|p| (p.0, p.1.to_bits()))
                                .collect::<Vec<_>>()
                        );
                        assert!(stats.visited_capacity >= stats.newly_visited_nodes);
                    }
                    assert_eq!(reserved.stats.visited_capacity_growths, 0);
                }
            }
        }
    }
}

#[test]
fn repaired_graph_removes_the_frozen_upstream_layer_membership_violation() {
    let records: Vec<_> = (0..128u64)
        .map(|id| (id, vec![id as f32, id as f32]))
        .collect();
    let config = HnswConfig::default();
    let mut index = HnswIndex::new(2, config).unwrap();
    for (id, vector) in &records {
        index.upsert(*id, vector.clone()).unwrap();
    }
    let expected = crate::upstream_reference::topology(&records, config);
    let actual = snapshot(&index);
    assert_eq!(actual.levels, expected.levels);
    assert_eq!(actual.entry_point, expected.entry_point);
    assert_ne!(
        actual.layers, expected.layers,
        "insertion now intentionally builds a different graph"
    );
    let original_levels: HashMap<_, _> = expected.levels.into_iter().collect();
    let violations = expected
        .layers
        .iter()
        .enumerate()
        .map(|(layer, rows)| {
            rows.iter()
                .filter(|(id, _)| original_levels[id] < layer)
                .count()
        })
        .sum::<usize>();
    assert!(
        violations > 0,
        "the frozen original must still reproduce the defect"
    );
    assert_structure(&index);
}

#[test]
fn level_zero_diverse_graph_matches_flat_and_frozen_query() {
    // Diversity intentionally changes even layer-zero graphs; verify exact quality
    // and retain the independent frozen-query check on the new topology.
    let records: Vec<_> = (0..100u64)
        .filter(|id| level_for_id(*id, 6) == 0)
        .take(32)
        .map(|id| (id, vec![id as f32, 0.]))
        .collect();
    let config = HnswConfig::default();
    let mut index = HnswIndex::new(2, config).unwrap();
    for (id, vector) in &records {
        index.upsert(*id, vector.clone()).unwrap();
    }
    let actual = snapshot(&index);
    let expected = crate::upstream_reference::topology(&records, config);
    assert_ne!(actual.layers, expected.layers);
    let queries = vec![vec![4.2, 0.3], vec![20.6, -0.2]];
    let expected = crate::upstream_reference::evaluate_on_topology(
        &records,
        &queries,
        config,
        5,
        &snapshot(&index),
    );
    let mut flat = crate::FlatIndex::new(2).unwrap();
    for (id, vector) in &records {
        flat.upsert(*id, vector.clone()).unwrap();
    }
    for (query, expected) in queries.iter().zip(expected) {
        let actual: Vec<_> = index
            .search(query, 5)
            .unwrap()
            .into_iter()
            .map(|r| (r.id, r.score))
            .collect();
        assert_eq!(actual, expected);
        let exact: Vec<_> = flat
            .search(query, 5)
            .unwrap()
            .into_iter()
            .map(|r| (r.id, r.score))
            .collect();
        assert_eq!(actual, exact);
    }
    assert_structure(&index);
}

#[test]
fn deleting_high_entries_and_reusing_empty_layers_preserves_membership() {
    let config = HnswConfig::default();
    let mut index = HnswIndex::new(2, config).unwrap();
    for id in [0, 6, 9, 19, 1] {
        index.upsert(id, vec![id as f32, 0.]).unwrap();
        assert_structure(&index);
    }
    assert!(index.delete(6));
    assert_structure(&index);
    assert!(index.layers[2..].iter().all(HashMap::is_empty));
    index.upsert(6, vec![6.1, 0.]).unwrap();
    assert_structure(&index);
    for id in [0, 6, 9, 19, 1] {
        assert!(index.delete(id));
        assert_structure(&index);
    }
    assert!(index.is_empty());
    index.upsert(0, vec![0., 0.]).unwrap();
    index.upsert(6, vec![1., 1.]).unwrap();
    assert_structure(&index);
}

#[test]
fn every_insertion_preserves_layer_membership_across_orders_and_caps() {
    for max_level in [1, 3, 6] {
        for order in 0..3 {
            let mut ids: Vec<_> = (0..128u64).collect();
            match order {
                1 => ids.reverse(),
                2 => ids.sort_by_key(|id| (id.wrapping_mul(73)) % 128),
                _ => {}
            }
            let config = HnswConfig {
                max_level,
                ..HnswConfig::default()
            };
            let mut index = HnswIndex::new(2, config).unwrap();
            for id in ids {
                index.upsert(id, vec![id as f32, (id % 7) as f32]).unwrap();
                assert_structure(&index);
            }
        }
    }
}

#[test]
fn changing_query_width_does_not_change_graph() {
    let mut index = HnswIndex::new(2, HnswConfig::default()).unwrap();
    for id in 0..32 {
        index.upsert(id, vec![id as f32, 0.]).unwrap();
    }
    let layers = index.layers.clone();
    index.set_ef_search(64).unwrap();
    assert_eq!(index.layers, layers);
    assert!(index.set_ef_search(0).is_err());
    assert_eq!(index.config.ef_search, 64);
}

#[test]
fn diversity_retains_a_farther_edge_in_an_uncovered_direction() {
    let mut index = HnswIndex::new(2, HnswConfig::new(2, 8, 8, 6).unwrap()).unwrap();
    for (id, vector) in [(0, vec![1., 0.]), (1, vec![2., 0.]), (2, vec![-3., 0.])] {
        index.upsert(id, vector).unwrap();
    }
    assert_eq!(index.select_neighbors(&[0., 0.], vec![2, 1, 0]), vec![0, 2]);
    index.upsert(3, vec![0., 0.]).unwrap();
    index.layers[0].insert(3, vec![2, 1, 0]);
    index.trim_neighbors(3, 0);
    assert_eq!(index.neighbors_at(3, 0), &[0, 2]);
    assert_structure(&index);
}

#[test]
fn query_counters_match_a_hand_traced_two_node_graph() {
    let mut index = HnswIndex::new(1, HnswConfig::new(2, 8, 1, 6).unwrap()).unwrap();
    assert_eq!(
        index.search_with_stats(&[1.], 1).unwrap(),
        (vec![], QueryStats::default())
    );
    index.upsert(0, vec![0.]).unwrap();
    index.upsert(1, vec![1.]).unwrap();
    assert_eq!(index.layers.len(), 1);
    let (results, stats) = index.search_with_stats(&[1.], 1).unwrap();
    assert_eq!(results, index.search(&[1.], 1).unwrap());
    assert_eq!(results[0].id, 1);
    assert!(stats.visited_capacity >= 2);
    assert!((1..=2).contains(&stats.visited_capacity_growths));
    assert_eq!(
        stats,
        QueryStats {
            distance_evaluations: 2,
            upper_distance_evaluations: 0,
            final_distance_evaluations: 0,
            record_lookups: 2,
            adjacency_lookups: 3,
            upper_neighbor_visits: 0,
            bottom_neighbor_visits: 2,
            visited_checks: 2,
            visited_capacity: stats.visited_capacity,
            visited_capacity_growths: stats.visited_capacity_growths,
            newly_visited_nodes: 2,
            candidate_pushes: 2,
            candidate_pops: 2,
            expanded_nodes: 2,
            result_admissions: 1,
            prune_calls: 0,
            prune_input_items: 0,
            result_heap_pushes: 2,
            result_heap_pops: 1,
            worst_score_calls: 3,
            worst_score_items: 3,
            candidate_output_sort_items: 1,
            final_sort_items: 0,
        }
    );
    assert!(index.search_with_stats(&[f32::NAN], 1).is_err());
    assert!(index.search_with_stats(&[1., 2.], 1).is_err());
}

#[test]
fn sorted_tail_matches_linear_minimum_after_every_prune() {
    for ef in [0, 1, 2, 4, 16] {
        let mut results = Vec::new();
        assert_eq!(worst_score_sorted(&results), f32::NEG_INFINITY);
        for round in 0..5 {
            for (id, score) in [f32::NEG_INFINITY, -8., -2., -0., -2., -5.]
                .into_iter()
                .enumerate()
            {
                results.push(ScoredPoint::new((round * 6 + id) as u64, score));
                prune_results(&mut results, ef);
                let reference = results
                    .iter()
                    .map(|point| point.score)
                    .min_by(|left, right| left.partial_cmp(right).unwrap())
                    .unwrap_or(f32::NEG_INFINITY);
                assert_eq!(worst_score_sorted(&results), reference);
                let mut stats = QueryStats::default();
                assert_eq!(
                    worst_score_observed::<true>(
                        &BinaryHeap::from_iter(results.iter().copied().map(Reverse)),
                        &mut stats
                    ),
                    reference
                );
                assert_eq!(stats.worst_score_items, u64::from(!results.is_empty()));
            }
        }
    }
}

#[test]
fn infinite_distance_queries_still_match_the_frozen_search() {
    let records = vec![
        (0, vec![f32::MAX]),
        (1, vec![-f32::MAX]),
        (6, vec![0.]),
        (9, vec![1.]),
    ];
    let queries = vec![vec![f32::MAX], vec![-f32::MAX], vec![0.]];
    for ef in [1, 4, 16] {
        let config = HnswConfig::new(2, 8, ef, 6).unwrap();
        let mut index = HnswIndex::new(1, config).unwrap();
        for (id, vector) in &records {
            index.upsert(*id, vector.clone()).unwrap();
        }
        for k in [0, 1, 4, 8] {
            let expected = crate::upstream_reference::evaluate_on_topology(
                &records,
                &queries,
                config,
                k,
                &snapshot(&index),
            );
            for (query, expected) in queries.iter().zip(expected) {
                let actual: Vec<_> = index
                    .search(query, k)
                    .unwrap()
                    .into_iter()
                    .map(|r| (r.id, r.score))
                    .collect();
                assert_eq!(actual, expected);
            }
        }
        assert_structure(&index);
    }
}

#[test]
fn bounded_result_heap_matches_vector_pruning_after_each_admission() {
    for ef in [0, 1, 2, 4, 16] {
        let mut reference = Vec::new();
        let mut heap = BinaryHeap::new();
        let mut stats = QueryStats::default();
        for (id, score) in [
            (90, -2.),
            (4, -2.),
            (0, f32::NEG_INFINITY),
            (u64::MAX, -0.),
            (3, -0.),
            (2, -2.),
            (1, -8.),
        ] {
            let point = ScoredPoint::new(id, score);
            reference.push(point);
            prune_results(&mut reference, ef);
            keep_result::<true>(&mut heap, point, ef, &mut stats);
            let mut actual: Vec<_> = heap.iter().map(|p| p.0).collect();
            actual.sort_by(|left, right| right.cmp(left));
            assert_eq!(actual, reference);
            assert_eq!(
                worst_score_observed::<false>(&heap, &mut QueryStats::default()),
                worst_score_sorted(&reference)
            );
            assert_eq!(
                heap.len(),
                (stats.result_heap_pushes - stats.result_heap_pops) as usize
            );
        }
    }
}

#[test]
fn heap_search_preserves_frozen_tie_admission_rules() {
    let records: Vec<_> = [u64::MAX, 0, 6, 1, 9, 19, 20, 42, 8, 7, 99, 100]
        .into_iter()
        .enumerate()
        .map(|(i, id)| (id, vec![(i % 3) as f32]))
        .collect();
    let queries = vec![vec![0.], vec![1.], vec![2.], vec![1.5]];
    for reverse in [false, true] {
        let mut ordered = records.clone();
        if reverse {
            ordered.reverse();
        }
        for ef in [1, 4, 16] {
            let config = HnswConfig::new(4, 16, ef, 6).unwrap();
            let mut index = HnswIndex::new(1, config).unwrap();
            for (id, vector) in &ordered {
                index.upsert(*id, vector.clone()).unwrap();
            }
            for k in [0, 1, 3, 10, 99] {
                let expected = crate::upstream_reference::evaluate_on_topology(
                    &ordered,
                    &queries,
                    config,
                    k,
                    &snapshot(&index),
                );
                for (query, expected) in queries.iter().zip(expected) {
                    let (actual, stats) = index.search_with_stats(query, k).unwrap();
                    let actual: Vec<_> = actual.into_iter().map(|r| (r.id, r.score)).collect();
                    assert_eq!(actual, expected);
                    assert_eq!(stats.prune_calls, 0);
                    assert_eq!(stats.result_heap_pushes, stats.result_admissions + 1);
                }
            }
            assert_structure(&index);
        }
    }
}

#[test]
fn workspace_resets_across_indexes_mutations_and_invalid_inputs() {
    let mut index = HnswIndex::new(2, HnswConfig::default()).unwrap();
    for id in [0, 6, u64::MAX, 42] {
        index.upsert(id, vec![(id % 13) as f32, 0.]).unwrap();
    }
    let mut workspace = SearchWorkspace::with_capacity(128);
    let expected_capacity = workspace.visited_capacity();
    let (actual, stats) = index
        .search_with_workspace_and_stats(&[1., 0.], 10, &mut workspace)
        .unwrap();
    assert_eq!(actual, index.search(&[1., 0.], 10).unwrap());
    assert_eq!(stats.visited_capacity_growths, 0);
    let previous_marks = workspace.visited.clone();
    for invalid in [vec![], vec![1.], vec![f32::NAN, 0.]] {
        assert!(
            index
                .search_with_workspace(&invalid, 0, &mut workspace)
                .is_err()
        );
        assert_eq!(workspace.visited, previous_marks);
        assert_eq!(workspace.stats, stats);
        assert_eq!(workspace.visited_capacity(), expected_capacity);
    }
    let entry = index.entry_point.unwrap();
    index.delete(entry);
    index.upsert(42, vec![100., 100.]).unwrap();
    assert_eq!(
        index
            .search_with_workspace(&[100., 100.], 10, &mut workspace)
            .unwrap(),
        index.search(&[100., 100.], 10).unwrap()
    );
    let mut other = HnswIndex::new(3, HnswConfig::default()).unwrap();
    let (empty, empty_stats) = other
        .search_with_workspace_and_stats(&[0., 0., 0.], 10, &mut workspace)
        .unwrap();
    assert!(empty.is_empty());
    assert!(workspace.visited.is_empty());
    assert_eq!(empty_stats.newly_visited_nodes, 0);
    assert_eq!(workspace.visited_capacity(), expected_capacity);
    other.upsert(u64::MAX, vec![0., 0., 0.]).unwrap();
    assert_eq!(
        other
            .search_with_workspace(&[0., 0., 0.], 1, &mut workspace)
            .unwrap()[0]
            .id,
        u64::MAX
    );
    assert!(
        other
            .search_with_workspace(&[0., 0., 0.], 0, &mut workspace)
            .unwrap()
            .is_empty()
    );
    assert_structure(&index);
}

#[test]
fn repeated_workspace_query_retains_capacity_and_resets_counts() {
    let mut index = HnswIndex::new(2, HnswConfig::new(8, 32, 128, 6).unwrap()).unwrap();
    for id in 0..128 {
        index.upsert(id, vec![id as f32, id as f32]).unwrap();
    }
    let mut workspace = SearchWorkspace::new();
    let (first, mut initial) = index
        .search_with_workspace_and_stats(&[42.1, 42.1], 10, &mut workspace)
        .unwrap();
    let capacity = workspace.visited_capacity();
    assert!(initial.visited_capacity_growths > 0);
    assert_eq!(initial.newly_visited_nodes, 128);
    let (second, repeated) = index
        .search_with_workspace_and_stats(&[42.1, 42.1], 10, &mut workspace)
        .unwrap();
    assert_eq!(first, second);
    assert_eq!(workspace.visited_capacity(), capacity);
    assert_eq!(repeated.visited_capacity_growths, 0);
    initial.visited_capacity_growths = 0;
    assert_eq!(initial, repeated);
}

#[test]
fn independent_workspaces_allow_concurrent_read_queries() {
    let mut index = HnswIndex::new(2, HnswConfig::default()).unwrap();
    for id in 0..32 {
        index.upsert(id, vec![id as f32, 0.]).unwrap();
    }
    std::thread::scope(|scope| {
        for query in [[0.2, 0.], [20.1, 0.]] {
            let index = &index;
            scope.spawn(move || {
                let expected = index.search(&query, 5).unwrap();
                let mut workspace = SearchWorkspace::new();
                for _ in 0..4 {
                    assert_eq!(
                        index
                            .search_with_workspace(&query, 5, &mut workspace)
                            .unwrap(),
                        expected
                    );
                }
            });
        }
    });
}

#[test]
fn partial_output_preserves_score_id_order_and_score_bits() {
    for n in 0..40 {
        let points: Vec<_> = (0..n)
            .map(|i| {
                ScoredPoint::new(
                    u64::MAX - i as u64 * 17,
                    match i % 5 {
                        0 => f32::NEG_INFINITY,
                        1 => -0.0,
                        2 => 0.0,
                        _ => -3.0,
                    },
                )
            })
            .collect();
        let mut full = points.clone();
        order_output(&mut full, None);
        for k in [0, 1, 3, 10, n, n + 1, usize::MAX] {
            let mut selected = points.clone();
            order_output(&mut selected, Some(k));
            let bits = |xs: &[ScoredPoint]| {
                xs.iter()
                    .map(|p| (p.id, p.score.to_bits()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(&selected), bits(&full[..k.min(n)]));
        }
    }
}
