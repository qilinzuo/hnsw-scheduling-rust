use super::*;

fn bits(points: &[SearchResult]) -> Vec<(u64, u32)> {
    points.iter().map(|p| (p.id, p.score.to_bits())).collect()
}

fn check<const B: usize>(index: &HnswIndex, query: &[f32], k: usize) {
    let mut workspace = SearchWorkspace::new();
    let (expected, mut expected_stats) = index
        .search_with_workspace_and_stats(query, k, &mut workspace)
        .unwrap();
    let (actual, mut actual_stats) = index
        .search_with_neighbor_batch::<B, true>(query, k, &mut workspace)
        .unwrap();
    assert_eq!(bits(&expected), bits(&actual));
    let (ordinary, _) = index
        .search_with_neighbor_batch::<B, false>(query, k, &mut workspace)
        .unwrap();
    assert_eq!(bits(&expected), bits(&ordinary));
    // Capacity reflects prior workspace lifetime, not search work.
    expected_stats.visited_capacity_growths = 0;
    actual_stats.visited_capacity_growths = 0;
    assert_eq!(expected_stats, actual_stats);
}

#[test]
fn batches_preserve_results_and_logical_work_after_updates() {
    for dimension in [3, 16] {
        let mut index = HnswIndex::new(dimension, HnswConfig::new(5, 32, 32, 6).unwrap()).unwrap();
        for i in 0..192u64 {
            // Sparse IDs, ties, partial batches, and more than one graph level.
            index
                .upsert(
                    u64::MAX - i * 13,
                    (0..dimension)
                        .map(|d| ((i * 17 + d as u64 * 11) % 37) as f32)
                        .collect(),
                )
                .unwrap();
        }
        for i in [0u64, 7, 30] {
            index.delete(u64::MAX - i * 13);
        }
        index.upsert(u64::MAX - 13, vec![2.; dimension]).unwrap();
        for ef in [16, 64] {
            index.set_ef_search(ef).unwrap();
            for q in 0..16 {
                let query: Vec<_> = (0..dimension)
                    .map(|d| ((q * 7 + d * 3) % 41) as f32)
                    .collect();
                for k in [0, 1, 10, 256] {
                    check::<1>(&index, &query, k);
                    check::<4>(&index, &query, k);
                    check::<8>(&index, &query, k);
                }
            }
        }
    }
}

#[test]
fn batch_validation_preserves_workspace_and_handles_empty_graph() {
    let index = HnswIndex::new(3, HnswConfig::new(5, 32, 32, 6).unwrap()).unwrap();
    let mut workspace = SearchWorkspace::with_capacity(64);
    workspace.visited.insert(123);
    let capacity = workspace.visited_capacity();
    assert!(
        index
            .search_with_neighbor_batch::<0, false>(&[0.; 3], 10, &mut workspace)
            .is_err()
    );
    assert!(
        index
            .search_with_neighbor_batch::<4, false>(&[f32::NAN; 3], 10, &mut workspace)
            .is_err()
    );
    assert!(
        index
            .search_with_neighbor_batch::<8, false>(&[0.; 2], 10, &mut workspace)
            .is_err()
    );
    assert!(
        index
            .search_with_interleaved_batch::<0, false>(&[0.; 3], 10, &mut workspace)
            .is_err()
    );
    assert!(
        index
            .search_with_interleaved_batch::<2, false>(&[f32::NAN; 3], 10, &mut workspace)
            .is_err()
    );
    assert!(
        index
            .search_with_interleaved_batch::<4, false>(&[0.; 2], 10, &mut workspace)
            .is_err()
    );
    assert!(
        index
            .search_with_specialized_batch::<0, false>(&[0.; 3], 10, &mut workspace)
            .is_err()
    );
    assert!(
        index
            .search_with_specialized_batch::<2, false>(&[f32::NAN; 3], 10, &mut workspace)
            .is_err()
    );
    assert!(
        index
            .search_with_specialized_batch::<4, false>(&[0.; 2], 10, &mut workspace)
            .is_err()
    );
    assert!(
        index
            .search_with_fixed_schedule::<0, 2, false>(&[0.; 3], 10, &mut workspace)
            .is_err()
    );
    assert!(
        index
            .search_with_fixed_schedule::<4, 8, false>(&[0.; 3], 10, &mut workspace)
            .is_err()
    );
    assert!(
        index
            .search_with_fixed_schedule::<4, 2, false>(&[f32::NAN; 3], 10, &mut workspace)
            .is_err()
    );
    assert!(
        index
            .search_with_fixed_schedule::<4, 4, false>(&[0.; 2], 10, &mut workspace)
            .is_err()
    );
    assert!(workspace.visited.contains(&123));
    assert_eq!(workspace.visited_capacity(), capacity);
    check::<1>(&index, &[0.; 3], 10);
    check::<4>(&index, &[0.; 3], 10);
    check::<8>(&index, &[0.; 3], 10);
    check_width::<1>(&index, &[0.; 3], 10);
    check_width::<2>(&index, &[0.; 3], 10);
    check_width::<4>(&index, &[0.; 3], 10);
}

fn check_width<const W: usize>(index: &HnswIndex, query: &[f32], k: usize) {
    let mut workspace = SearchWorkspace::new();
    let (expected, mut expected_stats) = index
        .search_with_workspace_and_stats(query, k, &mut workspace)
        .unwrap();
    let (actual, mut actual_stats) = index
        .search_with_interleaved_batch::<W, true>(query, k, &mut workspace)
        .unwrap();
    assert_eq!(bits(&expected), bits(&actual));
    assert_eq!(
        bits(&expected),
        bits(
            &index
                .search_with_interleaved_batch::<W, false>(query, k, &mut workspace)
                .unwrap()
                .0
        )
    );
    let (fixed, mut fixed_stats) = index
        .search_with_specialized_batch::<W, true>(query, k, &mut workspace)
        .unwrap();
    assert_eq!(bits(&expected), bits(&fixed));
    assert_eq!(
        bits(&expected),
        bits(
            &index
                .search_with_specialized_batch::<W, false>(query, k, &mut workspace)
                .unwrap()
                .0
        )
    );
    fixed_stats.visited_capacity_growths = 0;
    actual_stats.visited_capacity_growths = 0;
    assert_eq!(actual_stats, fixed_stats);
    let (b4, mut b4_stats) = index
        .search_with_fixed_schedule::<4, W, true>(query, k, &mut workspace)
        .unwrap();
    assert_eq!(bits(&expected), bits(&b4));
    assert_eq!(
        bits(&expected),
        bits(
            &index
                .search_with_fixed_schedule::<4, W, false>(query, k, &mut workspace)
                .unwrap()
                .0
        )
    );
    b4_stats.visited_capacity_growths = 0;
    assert_eq!(fixed_stats, b4_stats);
    expected_stats.visited_capacity_growths = 0;
    actual_stats.visited_capacity_growths = 0;
    assert_eq!(expected_stats, actual_stats);
}

#[test]
fn interleaving_retains_fp32_axis_order_and_search_work() {
    let mut state = 42u64;
    for dimension in [1, 3, 7, 16, 65] {
        let mut make_vector = || {
            (0..dimension)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((state >> 40) as f32 / 16777216.) * 2. - 1.
                })
                .collect::<Vec<_>>()
        };
        let mut index = HnswIndex::new(dimension, HnswConfig::new(5, 32, 32, 6).unwrap()).unwrap();
        for i in 0..96u64 {
            index.upsert(u64::MAX - i * 13, make_vector()).unwrap();
        }
        index.delete(u64::MAX - 39);
        index.upsert(u64::MAX - 13, vec![-0.; dimension]).unwrap();
        for ef in [8, 32] {
            index.set_ef_search(ef).unwrap();
            for _ in 0..8 {
                let query = make_vector();
                for k in [0, 10, 120] {
                    check_width::<1>(&index, &query, k);
                    check_width::<2>(&index, &query, k);
                    check_width::<4>(&index, &query, k);
                }
            }
        }
    }
}

#[test]
fn fixed_kernels_match_scalar_for_rounding_and_extreme_values() {
    let mut state = 42u64;
    for d in [1, 3, 7, 16, 65, 129] {
        let mut vectors = Vec::new();
        for _ in 0..5 {
            vectors.push(
                (0..d)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        ((state >> 40) as f32 / 16777216.) * 2. - 1.
                    })
                    .collect::<Vec<_>>(),
            );
        }
        for values in [None, Some(-0.), Some(f32::from_bits(1)), Some(f32::MAX)] {
            if let Some(value) = values {
                vectors[0].fill(value);
            }
            let q = &vectors[0];
            let pair = crate::distance::squared_l2_pair(q, &vectors[1], &vectors[2]);
            let quad = crate::distance::squared_l2_quad(
                q,
                &vectors[1],
                &vectors[2],
                &vectors[3],
                &vectors[4],
            );
            for (i, score) in quad.iter().enumerate() {
                assert_eq!(
                    score.to_bits(),
                    crate::distance::squared_l2(q, &vectors[i + 1]).to_bits()
                );
                if i < 2 {
                    assert_eq!(score.to_bits(), pair[i].to_bits());
                }
            }
        }
    }
}

#[test]
fn prefetch_preserves_results_and_work_for_tails_and_updates() {
    crate::prefetch::read_start(&[]);
    for dimension in [1, 7, 64, 129] {
        let mut index = HnswIndex::new(dimension, HnswConfig::new(5, 32, 32, 6).unwrap()).unwrap();
        for i in 0..96u64 {
            index
                .upsert(
                    u64::MAX - i * 17,
                    (0..dimension)
                        .map(|d| ((i * 11 + d as u64 * 7) % 43) as f32 / 17. - 1.)
                        .collect(),
                )
                .unwrap();
        }
        index.delete(u64::MAX - 34);
        index.upsert(u64::MAX - 17, vec![0.; dimension]).unwrap();
        for query in [vec![0.; dimension], vec![-0.3; dimension]] {
            for k in [0, 10, 120] {
                let mut workspace = SearchWorkspace::new();
                let (reference, mut stats) = index
                    .search_with_workspace_and_stats(&query, k, &mut workspace)
                    .unwrap();
                stats.visited_capacity_growths = 0;
                let (p0, mut observed) = index
                    .search_with_prefetched_batch::<0, true>(&query, k, &mut workspace)
                    .unwrap();
                observed.visited_capacity_growths = 0;
                assert_eq!(stats, observed);
                assert_eq!(bits(&reference), bits(&p0));
                assert_eq!(
                    bits(&reference),
                    bits(
                        &index
                            .search_with_prefetched_batch::<0, false>(&query, k, &mut workspace)
                            .unwrap()
                            .0
                    )
                );
                if crate::prefetch::SUPPORTED {
                    let (p1, mut observed) = index
                        .search_with_prefetched_batch::<1, true>(&query, k, &mut workspace)
                        .unwrap();
                    observed.visited_capacity_growths = 0;
                    assert_eq!(stats, observed);
                    assert_eq!(bits(&reference), bits(&p1));
                    assert_eq!(
                        bits(&reference),
                        bits(
                            &index
                                .search_with_prefetched_batch::<1, false>(&query, k, &mut workspace)
                                .unwrap()
                                .0
                        )
                    );
                } else {
                    assert!(
                        index
                            .search_with_prefetched_batch::<1, false>(&query, k, &mut workspace)
                            .is_err()
                    );
                }
            }
        }
    }
    let index = HnswIndex::new(3, HnswConfig::new(5, 32, 32, 6).unwrap()).unwrap();
    let mut workspace = SearchWorkspace::with_capacity(64);
    workspace.visited.insert(123);
    assert!(
        index
            .search_with_prefetched_batch::<2, false>(&[0.; 3], 10, &mut workspace)
            .is_err()
    );
    assert!(
        index
            .search_with_prefetched_batch::<0, false>(&[f32::NAN; 3], 10, &mut workspace)
            .is_err()
    );
    assert!(
        index
            .search_with_prefetched_batch::<0, false>(&[0.; 2], 10, &mut workspace)
            .is_err()
    );
    assert!(workspace.visited.contains(&123));
    assert!(
        index
            .search_with_prefetched_batch::<0, false>(&[0.; 3], 10, &mut workspace)
            .unwrap()
            .0
            .is_empty()
    );
    if crate::prefetch::SUPPORTED {
        assert!(
            index
                .search_with_prefetched_batch::<1, false>(&[0.; 3], 10, &mut workspace)
                .unwrap()
                .0
                .is_empty()
        );
    }
}

#[test]
fn partial_output_retains_search_work_after_updates_and_at_boundaries() {
    for dimension in [3, 16] {
        let mut index = HnswIndex::new(dimension, HnswConfig::new(5, 32, 32, 6).unwrap()).unwrap();
        let mut workspace = SearchWorkspace::new();
        assert!(
            index
                .search_with_partial_output::<true>(&vec![0.; dimension], 0, &mut workspace)
                .unwrap()
                .0
                .is_empty()
        );
        for id in 0..96u64 {
            index
                .upsert(id * 13, vec![(id % 11) as f32; dimension])
                .unwrap();
        }
        index.delete(13);
        index.upsert(26, vec![2.; dimension]).unwrap();
        for ef in [1, 16, 64, 128] {
            index.set_ef_search(ef).unwrap();
            for k in [0, 1, 10, 100] {
                for query in [vec![2.; dimension], vec![f32::MAX; dimension]] {
                    let (expected, mut a) = index
                        .search_with_fixed_schedule::<8, 2, true>(&query, k, &mut workspace)
                        .unwrap();
                    let (actual, mut b) = index
                        .search_with_partial_output::<true>(&query, k, &mut workspace)
                        .unwrap();
                    assert_eq!(bits(&expected), bits(&actual));
                    assert_eq!(
                        bits(&actual),
                        bits(
                            &index
                                .search_with_partial_output::<false>(&query, k, &mut workspace)
                                .unwrap()
                                .0
                        )
                    );
                    assert!(b.candidate_output_sort_items <= k as u64);
                    assert!(b.candidate_output_sort_items <= a.candidate_output_sort_items);
                    a.candidate_output_sort_items = 0;
                    b.candidate_output_sort_items = 0;
                    a.visited_capacity_growths = 0;
                    b.visited_capacity_growths = 0;
                    assert_eq!(a, b);
                }
            }
        }
        let retained = workspace.visited_capacity();
        assert!(
            index
                .search_with_partial_output::<false>(&[], 0, &mut workspace)
                .is_err()
        );
        assert!(
            index
                .search_with_partial_output::<false>(&vec![f32::NAN; dimension], 1, &mut workspace)
                .is_err()
        );
        assert_eq!(retained, workspace.visited_capacity());
    }
}

#[test]
fn runtime_output_shared_entry_preserves_bits_and_search_counts() {
    let mut index = HnswIndex::new(3, HnswConfig::new(8, 32, 512, 6).unwrap()).unwrap();
    let mut workspace = SearchWorkspace::new();
    for id in 0..600u64 {
        index.upsert(id * 11, vec![(id % 31) as f32; 3]).unwrap();
    }
    for query in [vec![2.; 3], vec![f32::MAX; 3]] {
        for k in [0, 1, 10, 64, 512, 1024] {
            let (expected, mut reference) = index
                .search_with_fixed_schedule::<8, 2, true>(&query, k, &mut workspace)
                .unwrap();
            reference.visited_capacity_growths = 0;
            for select in [false, true] {
                let (actual, mut observed) = index
                    .search_with_runtime_output::<true>(&query, k, &mut workspace, select)
                    .unwrap();
                assert_eq!(bits(&expected), bits(&actual));
                assert_eq!(
                    bits(&actual),
                    bits(
                        &index
                            .search_with_runtime_output::<false>(&query, k, &mut workspace, select)
                            .unwrap()
                            .0
                    )
                );
                if select {
                    assert_eq!(observed.candidate_output_sort_items, actual.len() as u64);
                    observed.candidate_output_sort_items = reference.candidate_output_sort_items;
                }
                observed.visited_capacity_growths = 0;
                assert_eq!(reference, observed);
            }
        }
    }
    let capacity = workspace.visited_capacity();
    assert!(
        index
            .search_with_runtime_output::<false>(&[], 0, &mut workspace, true)
            .is_err()
    );
    assert_eq!(capacity, workspace.visited_capacity());
}

#[test]
fn visited_control_matches_results_and_search_work() {
    for ids in [vec![], (0..35).collect(), vec![0, 2, 8, u64::MAX]] {
        let mut index = HnswIndex::new(
            3,
            HnswConfig {
                max_neighbors: 8,
                ef_construction: 32,
                ef_search: 24,
                max_level: 6,
            },
        )
        .unwrap();
        for &id in &ids {
            index
                .upsert(id, vec![(id % 7) as f32, (id % 3) as f32, 0.25])
                .unwrap();
        }
        let mut ws = SearchWorkspace::with_dense_visited(35);
        for k in [0, 1, 10, 40] {
            let (reference, mut stats) = index
                .search_with_workspace_and_stats(&[0.5, 1., 0.25], k, &mut ws)
                .unwrap();
            stats.visited_capacity = 0;
            stats.visited_capacity_growths = 0;
            for _ in 0..3 {
                for scheduled in [false, true] {
                    let (points, mut observed) = if scheduled {
                        index
                            .search_with_visited_control::<true, true, true>(
                                &[0.5, 1., 0.25],
                                k,
                                &mut ws,
                            )
                            .unwrap()
                    } else {
                        index
                            .search_with_visited_control::<true, false, true>(
                                &[0.5, 1., 0.25],
                                k,
                                &mut ws,
                            )
                            .unwrap()
                    };
                    assert_eq!(bits(&reference), bits(&points));
                    observed.visited_capacity = 0;
                    observed.visited_capacity_growths = 0;
                    assert_eq!(stats, observed);
                }
            }
        }
        assert!(
            index
                .search_with_visited_control::<true, true, false>(&[f32::NAN; 3], 10, &mut ws)
                .is_err()
        );
        if let Some(&id) = ids.last() {
            index.delete(id);
            index.upsert(id, vec![1.; 3]).unwrap();
            let expected = index.search_with_workspace(&[1.; 3], 10, &mut ws).unwrap();
            let actual = index
                .search_with_visited_control::<true, true, false>(&[1.; 3], 10, &mut ws)
                .unwrap()
                .0;
            assert_eq!(bits(&expected), bits(&actual));
        }
    }
}

#[test]
fn dense_schedule_decomposition_preserves_bits_and_work() {
    for d in [1, 7, 64, 129] {
        let mut index = HnswIndex::new(
            d,
            HnswConfig {
                max_neighbors: 8,
                ef_construction: 32,
                ef_search: 24,
                max_level: 6,
            },
        )
        .unwrap();
        for id in (0..37).chain([u64::MAX]) {
            index
                .upsert(
                    id,
                    (0..d)
                        .map(|axis| ((id % 19) as f32 - axis as f32) * 0.13)
                        .collect(),
                )
                .unwrap();
        }
        let query = vec![0.27; d];
        let mut ws = SearchWorkspace::with_dense_visited(37);
        for k in [0, 1, 10, 50] {
            let (expected, mut stats) = index
                .search_with_workspace_and_stats(&query, k, &mut ws)
                .unwrap();
            stats.visited_capacity = 0;
            stats.visited_capacity_growths = 0;
            for _ in 0..2 {
                let arms = [
                    index
                        .search_with_dense_schedule::<0, 0, true>(&query, k, &mut ws)
                        .unwrap(),
                    index
                        .search_with_dense_schedule::<8, 0, true>(&query, k, &mut ws)
                        .unwrap(),
                    index
                        .search_with_dense_schedule::<8, 1, true>(&query, k, &mut ws)
                        .unwrap(),
                    index
                        .search_with_dense_schedule::<8, 2, true>(&query, k, &mut ws)
                        .unwrap(),
                ];
                for (points, mut observed) in arms {
                    assert_eq!(bits(&expected), bits(&points));
                    observed.visited_capacity = 0;
                    observed.visited_capacity_growths = 0;
                    assert_eq!(stats, observed);
                }
            }
        }
        assert!(
            index
                .search_with_dense_schedule::<4, 2, false>(&query, 10, &mut ws)
                .is_err()
        );
        assert!(
            index
                .search_with_dense_schedule::<8, 1, false>(&[f32::NAN], 10, &mut ws)
                .is_err()
        );
    }
}
