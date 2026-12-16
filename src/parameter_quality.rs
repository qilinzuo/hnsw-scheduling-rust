//! Independent M × efConstruction audit. No query timing or algorithm changes.
use crate::{FlatIndex, HnswConfig, HnswIndex, SearchResult, SearchWorkspace, VectorIndex};
use std::path::Path;

fn decode_rows(bytes: &[u8]) -> Result<Vec<Vec<u32>>, String> {
    if bytes.len() % 4 != 0 {
        return Err("truncated 32-bit word".into());
    }
    let words: Vec<_> = bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let mut rows = Vec::new();
    let mut offset = 0;
    let mut dimension = None;
    while offset < words.len() {
        let d = words[offset] as usize;
        if d == 0 || dimension.is_some_and(|expected| expected != d) {
            return Err("zero or inconsistent dimension".into());
        }
        dimension = Some(d);
        offset += 1;
        let end = offset
            .checked_add(d)
            .filter(|&end| end <= words.len())
            .ok_or("truncated vector")?;
        rows.push(words[offset..end].to_vec());
        offset = end;
    }
    if rows.is_empty() {
        return Err("empty dataset".into());
    }
    Ok(rows)
}

fn read_rows(path: &Path) -> Vec<Vec<u32>> {
    decode_rows(&std::fs::read(path).expect("read dataset file")).expect("valid vecs file")
}

fn read_fvecs(path: &Path) -> Vec<Vec<f32>> {
    read_rows(path)
        .into_iter()
        .map(|row| row.into_iter().map(f32::from_bits).collect())
        .collect()
}

fn truth(records: &[Vec<f32>], queries: &[Vec<f32>]) -> Vec<Vec<SearchResult>> {
    let mut flat = FlatIndex::new(records[0].len()).unwrap();
    for (id, values) in records.iter().enumerate() {
        flat.upsert(id as u64, values.clone()).unwrap();
    }
    queries
        .iter()
        .map(|q| flat.search(q, 10).unwrap())
        .collect()
}

fn header() {
    println!(
        "PARAM_CSV,dataset,n,dimension,seed,order,m,ef_construction,ef_search,effective_ef,queries,k,recall,min_query_recall,queries_with_unreachable_truth,min_reachable_nodes,min_reachable_truth"
    );
}

fn audit(
    dataset: &str,
    records: &[Vec<f32>],
    queries: &[Vec<f32>],
    expected: &[Vec<SearchResult>],
    seed: u64,
) {
    let n = records.len();
    let dimension = records[0].len();
    let verify_workspaces = std::env::var("HNSW_VERIFY_WORKSPACES").as_deref() == Ok("1");
    for order in ["forward", "shuffled"] {
        let mut ids: Vec<_> = (0..n).collect();
        if order == "shuffled" {
            let mut state = seed ^ 0x9e3779b97f4a7c15;
            for i in (1..n).rev() {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                ids.swap(i, (state % (i as u64 + 1)) as usize);
            }
        }
        for m in [4, 8, 16] {
            for ef_construction in [16, 32, 64] {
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
                    .zip(expected)
                    .map(|(query, truth)| {
                        let (_, reachable) = index.reachable_from_query(query);
                        (
                            reachable.len(),
                            truth.iter().filter(|r| reachable.contains(&r.id)).count(),
                        )
                    })
                    .collect();
                let mut workspace = SearchWorkspace::new();
                for ef in [8, 32, 128, 512, n] {
                    // Full-width result-vector sorting is expensive in this prototype.
                    // Verify exhaustive behavior on a declared four-query subset only.
                    let count = if ef == n {
                        4.min(queries.len())
                    } else {
                        queries.len()
                    };
                    index.set_ef_search(ef).unwrap();
                    let hits: Vec<_> = queries[..count]
                        .iter()
                        .zip(expected)
                        .map(|(query, truth)| {
                            let actual = index.search(query, 10).unwrap();
                            if verify_workspaces {
                                let mut reserved = SearchWorkspace::with_capacity(
                                    n.min(ef.max(10).saturating_mul(2)),
                                );
                                for scratch in [&mut reserved, &mut workspace] {
                                    let reused =
                                        index.search_with_workspace(query, 10, scratch).unwrap();
                                    assert_eq!(
                                        actual
                                            .iter()
                                            .map(|p| (p.id, p.score.to_bits()))
                                            .collect::<Vec<_>>(),
                                        reused
                                            .iter()
                                            .map(|p| (p.id, p.score.to_bits()))
                                            .collect::<Vec<_>>()
                                    );
                                }
                            }
                            actual
                                .iter()
                                .filter(|r| truth.iter().any(|t| t.id == r.id))
                                .count()
                        })
                        .collect();
                    if ef == n {
                        for (hit, reachable) in hits.iter().zip(&reachability) {
                            assert_eq!(
                                *hit, reachable.1,
                                "exhaustive search must recover reachable truth"
                            );
                        }
                    }
                    let min_nodes = reachability[..count].iter().map(|r| r.0).min().unwrap();
                    let min_truth = reachability[..count].iter().map(|r| r.1).min().unwrap();
                    let disconnected = reachability[..count].iter().filter(|r| r.1 < 10).count();
                    let recall = hits.iter().sum::<usize>() as f64 / (count * 10) as f64;
                    let minimum = *hits.iter().min().unwrap() as f64 / 10.;
                    println!(
                        "PARAM_CSV,{dataset},{n},{dimension},{seed},{order},{m},{ef_construction},{ef},{},{count},10,{recall:.6},{minimum:.6},{disconnected},{min_nodes},{min_truth}",
                        ef.max(10)
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "independent parameter grid; run scripts/parameter_quality.py synthetic"]
fn independent_synthetic_parameters() {
    header();
    for seed in [7u64, 42] {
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
                (0..64)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        cluster as f32 * 4. + (((state >> 40) as f32 / 16777216.) * 2. - 1.)
                    })
                    .collect::<Vec<_>>()
            };
            let records: Vec<_> = (0..2048).map(&mut generate).collect();
            let queries: Vec<_> = (0..24).map(&mut generate).collect();
            let expected = truth(&records, &queries);
            audit(dataset, &records, &queries, &expected, seed);
        }
    }
}

#[test]
#[ignore = "external SIFT small dataset; run scripts/parameter_quality.py siftsmall --data-dir PATH"]
fn siftsmall_parameters() {
    let directory = std::env::var_os("HNSW_SIFT_DIR").expect("HNSW_SIFT_DIR is required");
    let directory = Path::new(&directory);
    let records = read_fvecs(&directory.join("siftsmall_base.fvecs"));
    let queries = read_fvecs(&directory.join("siftsmall_query.fvecs"));
    let official = read_rows(&directory.join("siftsmall_groundtruth.ivecs"));
    assert_eq!(
        (records.len(), records[0].len(), queries.len()),
        (10_000, 128, 100)
    );
    assert_eq!(official.len(), queries.len());
    let expected = truth(&records, &queries);
    // Validate the supplied ground truth by distance, allowing different IDs
    // at equal-distance boundaries. Actual recall uses deterministic Flat IDs.
    for ((query, truth), ids) in queries.iter().zip(&expected).zip(&official) {
        assert_eq!(ids.len(), 100);
        for (r, &id) in truth.iter().zip(ids) {
            let vector = records.get(id as usize).expect("official ID is in range");
            assert_eq!(r.score, -crate::distance::squared_l2(query, vector));
        }
    }
    header();
    audit("siftsmall", &records, &queries, &expected, 42);
}

#[test]
fn vecs_decoder_checks_shape_truncation_and_little_endian() {
    let encode = |words: &[u32]| {
        words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let bytes = encode(&[2, 1f32.to_bits(), (-2f32).to_bits(), 2, 0, 3f32.to_bits()]);
    assert_eq!(
        decode_rows(&bytes).unwrap(),
        vec![
            vec![1f32.to_bits(), (-2f32).to_bits()],
            vec![0, 3f32.to_bits()]
        ]
    );
    for bad in [
        vec![],
        vec![1],
        encode(&[0]),
        encode(&[2, 1]),
        encode(&[1, 1, 2, 1, 2]),
    ] {
        assert!(decode_rows(&bad).is_err());
    }
}
