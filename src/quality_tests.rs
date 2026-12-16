//! Explicit research audit, excluded from the normal fast test suite.
use crate::{FlatIndex, HnswConfig, HnswIndex, VectorIndex};

fn next_value(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 40) as f32 / 16777216.0) * 2.0 - 1.0
}

fn vector(state: &mut u64, dimension: usize, ordinal: usize, clustered: bool) -> Vec<f32> {
    let center = if clustered {
        (ordinal % 4) as f32 * 4.0
    } else {
        0.0
    };
    (0..dimension).map(|_| center + next_value(state)).collect()
}

fn recall(results: &[Vec<(u64, f32)>], truth: &[Vec<u64>]) -> f64 {
    results
        .iter()
        .zip(truth)
        .map(|(actual, expected)| {
            actual
                .iter()
                .filter(|(id, _)| expected.contains(id))
                .count() as f64
                / expected.len() as f64
        })
        .sum::<f64>()
        / truth.len() as f64
}

#[test]
#[ignore = "research quality audit; run scripts/compare_quality.py explicitly"]
fn quality_audit_against_original_and_flat() {
    println!(
        "QUALITY_CSV,dataset,n,dimension,queries,seed,order,m,ef_construction,ef_search,k,original_invalid_layer_nodes,original_recall,repaired_recall,delta"
    );
    for (n, dimension) in [(256, 8), (512, 32)] {
        for seed in [42u64, 2026] {
            for clustered in [false, true] {
                let dataset = if clustered { "clustered" } else { "uniform" };
                let mut state = seed;
                let records: Vec<_> = (0..n)
                    .map(|id| (id as u64, vector(&mut state, dimension, id, clustered)))
                    .collect();
                // Continue the generator stream; queries are not inserted records.
                let queries: Vec<_> = (0..32)
                    .map(|i| vector(&mut state, dimension, i, clustered))
                    .collect();
                let mut flat = FlatIndex::new(dimension).unwrap();
                for (id, values) in &records {
                    flat.upsert(*id, values.clone()).unwrap();
                }
                let truth: Vec<Vec<u64>> = queries
                    .iter()
                    .map(|q| {
                        flat.search(q, 10)
                            .unwrap()
                            .into_iter()
                            .map(|r| r.id)
                            .collect()
                    })
                    .collect();
                for reverse in [false, true] {
                    let mut ordered = records.clone();
                    if reverse {
                        ordered.reverse();
                    }
                    let mut repaired = HnswIndex::new(dimension, HnswConfig::default()).unwrap();
                    for (id, values) in &ordered {
                        repaired.upsert(*id, values.clone()).unwrap();
                    }
                    let original =
                        crate::upstream_reference::topology(&ordered, HnswConfig::default());
                    let levels: std::collections::HashMap<_, _> =
                        original.levels.into_iter().collect();
                    let invalid = original
                        .layers
                        .iter()
                        .enumerate()
                        .map(|(layer, nodes)| {
                            nodes.iter().filter(|(id, _)| levels[id] < layer).count()
                        })
                        .sum::<usize>();
                    for ef in [8, 32, 64] {
                        repaired.set_ef_search(ef).unwrap();
                        let config = repaired.config();
                        let before =
                            crate::upstream_reference::evaluate(&ordered, &queries, config, 10);
                        let after: Vec<Vec<_>> = queries
                            .iter()
                            .map(|q| {
                                repaired
                                    .search(q, 10)
                                    .unwrap()
                                    .into_iter()
                                    .map(|r| (r.id, r.score))
                                    .collect()
                            })
                            .collect();
                        let before_recall = recall(&before, &truth);
                        let after_recall = recall(&after, &truth);
                        let order = if reverse { "reverse" } else { "forward" };
                        println!(
                            "QUALITY_CSV,{dataset},{n},{dimension},32,{seed},{order},8,32,{ef},10,{invalid},{before_recall:.6},{after_recall:.6},{:.6}",
                            after_recall - before_recall
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "per-query reachability audit"]
fn query_reachability_audit() {
    println!(
        "DIAG_CSV,query,cluster,ef,entry,reachable_nodes,reachable_truth,recall,truth_ids,result_ids"
    );
    let mut state = 42;
    let mut index = HnswIndex::new(8, HnswConfig::default()).unwrap();
    let mut flat = FlatIndex::new(8).unwrap();
    for id in 0..256 {
        let values = vector(&mut state, 8, id, true);
        index.upsert(id as u64, values.clone()).unwrap();
        flat.upsert(id as u64, values).unwrap();
    }
    for ordinal in 0..32 {
        let query = vector(&mut state, 8, ordinal, true);
        let truth: Vec<_> = flat
            .search(&query, 10)
            .unwrap()
            .iter()
            .map(|r| r.id)
            .collect();
        let (entry, reachable) = index.reachable_from_query(&query);
        let reachable_truth = truth.iter().filter(|id| reachable.contains(id)).count();
        for ef in [32, 64, 256] {
            index.set_ef_search(ef).unwrap();
            let result: Vec<_> = index
                .search(&query, 10)
                .unwrap()
                .iter()
                .map(|r| r.id)
                .collect();
            let hits = result.iter().filter(|id| truth.contains(id)).count();
            if ef == 256 {
                assert_eq!(
                    hits, reachable_truth,
                    "exhaustive search must recover reachable truth"
                );
            }
            let ids = |values: &[u64]| {
                values
                    .iter()
                    .map(u64::to_string)
                    .collect::<Vec<_>>()
                    .join(";")
            };
            println!(
                "DIAG_CSV,{ordinal},{},{ef},{entry},{},{reachable_truth},{:.6},{},{}",
                ordinal % 4,
                reachable.len(),
                hits as f64 / 10.0,
                ids(&truth),
                ids(&result)
            );
        }
    }
}

#[test]
fn clustered_regression_truth_is_reachable_and_recovered() {
    let mut state = 42;
    let mut index = HnswIndex::new(8, HnswConfig::default()).unwrap();
    let mut flat = FlatIndex::new(8).unwrap();
    for id in 0..256 {
        let values = vector(&mut state, 8, id, true);
        index.upsert(id as u64, values.clone()).unwrap();
        flat.upsert(id as u64, values).unwrap();
    }
    for ordinal in 0..32 {
        let query = vector(&mut state, 8, ordinal, true);
        let (_, reachable) = index.reachable_from_query(&query);
        let truth = flat.search(&query, 10).unwrap();
        assert!(truth.iter().all(|r| reachable.contains(&r.id)));
        assert_eq!(index.search(&query, 10).unwrap(), truth);
    }
}

#[test]
#[ignore = "expanded synthetic quality matrix; run scripts/expanded_quality.py"]
fn expanded_quality_matrix() {
    println!(
        "EXPANDED_CSV,dataset,n,dimension,queries,seed,order,m,ef_construction,ef_search,effective_ef,k,recall,min_query_recall,min_reachable_nodes,min_reachable_truth"
    );
    for (n, dimension) in [(512, 16), (2048, 64)] {
        for seed in [7u64, 42, 2026] {
            for dataset in ["uniform", "balanced", "imbalanced"] {
                let mut state = seed;
                let mut generate = |ordinal: usize| {
                    let cluster = match dataset {
                        "balanced" => ordinal % 4,
                        "imbalanced" => match ordinal % 10 {
                            0..=7 => 0,
                            8 => 1,
                            _ => 2,
                        },
                        _ => 0,
                    };
                    (0..dimension)
                        .map(|_| cluster as f32 * 4.0 + next_value(&mut state))
                        .collect::<Vec<_>>()
                };
                let records: Vec<_> = (0..n).map(&mut generate).collect();
                let queries: Vec<_> = (0..24).map(&mut generate).collect();
                let mut flat = FlatIndex::new(dimension).unwrap();
                for (id, values) in records.iter().enumerate() {
                    flat.upsert(id as u64, values.clone()).unwrap();
                }
                let truth: Vec<_> = queries
                    .iter()
                    .map(|q| flat.search(q, 10).unwrap())
                    .collect();
                for order in ["forward", "reverse", "shuffled"] {
                    let mut ids: Vec<_> = (0..n).collect();
                    if order == "reverse" {
                        ids.reverse();
                    }
                    if order == "shuffled" {
                        let mut permutation_state = seed ^ 0x9e3779b97f4a7c15;
                        for i in (1..n).rev() {
                            permutation_state = permutation_state
                                .wrapping_mul(6364136223846793005)
                                .wrapping_add(1);
                            ids.swap(i, (permutation_state % (i as u64 + 1)) as usize);
                        }
                    }
                    for (m, ef_construction) in [(4, 16), (8, 32), (16, 64)] {
                        let mut index = HnswIndex::new(
                            dimension,
                            HnswConfig::new(m, ef_construction, 32, 6).unwrap(),
                        )
                        .unwrap();
                        for &id in &ids {
                            index.upsert(id as u64, records[id].clone()).unwrap();
                        }
                        let reachability: Vec<_> = queries
                            .iter()
                            .zip(&truth)
                            .map(|(query, expected)| {
                                let (_, reachable) = index.reachable_from_query(query);
                                (
                                    reachable.len(),
                                    expected
                                        .iter()
                                        .filter(|r| reachable.contains(&r.id))
                                        .count(),
                                )
                            })
                            .collect();
                        let min_nodes = reachability.iter().map(|r| r.0).min().unwrap();
                        let min_truth = reachability.iter().map(|r| r.1).min().unwrap();
                        for ef in [8, 32, 128, n] {
                            index.set_ef_search(ef).unwrap();
                            let hits: Vec<_> = queries
                                .iter()
                                .zip(&truth)
                                .map(|(query, expected)| {
                                    index
                                        .search(query, 10)
                                        .unwrap()
                                        .iter()
                                        .filter(|r| expected.iter().any(|t| t.id == r.id))
                                        .count()
                                })
                                .collect();
                            if ef == n {
                                for (hit, reachable) in hits.iter().zip(&reachability) {
                                    assert_eq!(
                                        *hit, reachable.1,
                                        "exhaustive reachable truth: {dataset}/{seed}/{order}/{m}"
                                    );
                                }
                            }
                            let mean =
                                hits.iter().sum::<usize>() as f64 / (queries.len() * 10) as f64;
                            let minimum = *hits.iter().min().unwrap() as f64 / 10.0;
                            println!(
                                "EXPANDED_CSV,{dataset},{n},{dimension},24,{seed},{order},{m},{ef_construction},{ef},{},10,{mean:.6},{minimum:.6},{min_nodes},{min_truth}",
                                ef.max(10)
                            );
                        }
                    }
                }
            }
        }
    }
}
