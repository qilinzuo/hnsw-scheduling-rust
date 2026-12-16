#[path = "../research/thread_counters.rs"]
mod thread_counters;
use hnsw_scheduling::{
    DenseFlatIndex, HnswConfig, HnswIndex, PackedQueryView, SearchResult, SearchWorkspace,
    VectorIndex,
};
use std::hint::black_box;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

// Same generator and data/query stream as benches/baseline.rs.
fn vector(state: &mut u64, dimension: usize) -> Vec<f32> {
    (0..dimension)
        .map(|_| {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*state >> 40) as f32 / 16777216.) * 2. - 1.
        })
        .collect()
}
fn search_output_select(
    index: &HnswIndex,
    query: &[f32],
    workspace: &mut SearchWorkspace,
    variant: usize,
    top_k: usize,
) -> Vec<SearchResult> {
    if variant == 0 {
        index
            .search_with_fixed_schedule::<8, 2, false>(query, top_k, workspace)
            .unwrap()
            .0
    } else {
        index
            .search_with_partial_output::<false>(query, top_k, workspace)
            .unwrap()
            .0
    }
}

#[inline(never)]
fn search_runtime_output(
    index: &HnswIndex,
    query: &[f32],
    workspace: &mut SearchWorkspace,
    variant: usize,
    top_k: usize,
) -> Vec<SearchResult> {
    index
        .search_with_runtime_output::<false>(query, top_k, workspace, variant != 0)
        .unwrap()
        .0
}

#[inline(never)]
fn search_runtime_null(
    index: &HnswIndex,
    query: &[f32],
    workspace: &mut SearchWorkspace,
    variant: usize,
    top_k: usize,
) -> Vec<SearchResult> {
    black_box(variant);
    index
        .search_with_runtime_output::<false>(query, top_k, workspace, false)
        .unwrap()
        .0
}

fn visited_control<const COLLECT: bool>(
    index: &HnswIndex,
    query: &[f32],
    workspace: &mut SearchWorkspace,
    variant: usize,
    top_k: usize,
) -> (Vec<SearchResult>, hnsw_scheduling::QueryStats) {
    match variant {
        0 => index.search_with_visited_control::<false, false, COLLECT>(query, top_k, workspace),
        1 => index.search_with_visited_control::<true, false, COLLECT>(query, top_k, workspace),
        2 => index.search_with_visited_control::<false, true, COLLECT>(query, top_k, workspace),
        3 => index.search_with_visited_control::<true, true, COLLECT>(query, top_k, workspace),
        _ => panic!("invalid visited control arm"),
    }
    .unwrap()
}

fn search_visited_control(
    index: &HnswIndex,
    query: &[f32],
    workspace: &mut SearchWorkspace,
    variant: usize,
    top_k: usize,
) -> Vec<SearchResult> {
    visited_control::<false>(index, query, workspace, variant, top_k).0
}

fn packed_schedule<const COLLECT: bool>(
    index: &HnswIndex,
    view: &PackedQueryView<'_>,
    query: &[f32],
    workspace: &mut SearchWorkspace,
    variant: usize,
    top_k: usize,
) -> (Vec<SearchResult>, hnsw_scheduling::QueryStats) {
    match variant {
        0 => index.search_with_dense_schedule::<0, 0, COLLECT>(query, top_k, workspace),
        1 => index.search_with_dense_schedule::<8, 2, COLLECT>(query, top_k, workspace),
        2 => view.search::<0, 0, COLLECT>(query, top_k, workspace),
        3 => view.search::<8, 2, COLLECT>(query, top_k, workspace),
        _ => unreachable!(),
    }
    .expect("valid packed experiment configuration")
}

fn dense_schedule<const COLLECT: bool>(
    index: &HnswIndex,
    query: &[f32],
    workspace: &mut SearchWorkspace,
    variant: usize,
    top_k: usize,
) -> (Vec<SearchResult>, hnsw_scheduling::QueryStats) {
    match variant {
        0 => index.search_with_dense_schedule::<0, 0, COLLECT>(query, top_k, workspace),
        1 => index.search_with_dense_schedule::<8, 0, COLLECT>(query, top_k, workspace),
        2 => index.search_with_dense_schedule::<8, 1, COLLECT>(query, top_k, workspace),
        3 => index.search_with_dense_schedule::<8, 2, COLLECT>(query, top_k, workspace),
        _ => panic!("invalid dense schedule arm"),
    }
    .unwrap()
}

fn search_dense_schedule(
    index: &HnswIndex,
    query: &[f32],
    workspace: &mut SearchWorkspace,
    variant: usize,
    top_k: usize,
) -> Vec<SearchResult> {
    dense_schedule::<false>(index, query, workspace, variant, top_k).0
}

fn load_matrix(
    path: &Path,
    rows: usize,
    dimension: usize,
) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
    let bytes = std::fs::read(path)?;
    let size = rows
        .checked_mul(dimension)
        .and_then(|n| n.checked_mul(4))
        .and_then(|n| n.checked_add(16))
        .ok_or("matrix size overflow")?;
    if bytes.len() != size
        || u64::from_le_bytes(bytes[..8].try_into()?) != rows as u64
        || u64::from_le_bytes(bytes[8..16].try_into()?) != dimension as u64
    {
        return Err("matrix shape or length mismatch".into());
    }
    let values: Vec<_> = bytes[16..]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    if values.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite matrix".into());
    }
    Ok(values.chunks_exact(dimension).map(|r| r.to_vec()).collect())
}

fn search(
    index: &HnswIndex,
    query: &[f32],
    workspace: &mut SearchWorkspace,
    variant: usize,
    top_k: usize,
) -> Vec<SearchResult> {
    match variant {
        0 => index
            .search_with_workspace(query, top_k, workspace)
            .unwrap(),
        1 => {
            index
                .search_with_neighbor_batch::<1, false>(query, top_k, workspace)
                .unwrap()
                .0
        }
        2 => {
            index
                .search_with_neighbor_batch::<4, false>(query, top_k, workspace)
                .unwrap()
                .0
        }
        3 => {
            index
                .search_with_neighbor_batch::<8, false>(query, top_k, workspace)
                .unwrap()
                .0
        }
        _ => unreachable!(),
    }
}
fn search_interleaved(
    index: &HnswIndex,
    query: &[f32],
    workspace: &mut SearchWorkspace,
    variant: usize,
    top_k: usize,
) -> Vec<SearchResult> {
    match variant {
        0 => {
            index
                .search_with_neighbor_batch::<8, false>(query, top_k, workspace)
                .unwrap()
                .0
        }
        1 => {
            index
                .search_with_interleaved_batch::<1, false>(query, top_k, workspace)
                .unwrap()
                .0
        }
        2 => {
            index
                .search_with_interleaved_batch::<2, false>(query, top_k, workspace)
                .unwrap()
                .0
        }
        3 => {
            index
                .search_with_interleaved_batch::<4, false>(query, top_k, workspace)
                .unwrap()
                .0
        }
        _ => unreachable!(),
    }
}

fn search_specialized(
    index: &HnswIndex,
    query: &[f32],
    workspace: &mut SearchWorkspace,
    variant: usize,
    top_k: usize,
) -> Vec<SearchResult> {
    match variant {
        0 => {
            index
                .search_with_neighbor_batch::<8, false>(query, top_k, workspace)
                .unwrap()
                .0
        }
        1 => {
            index
                .search_with_interleaved_batch::<4, false>(query, top_k, workspace)
                .unwrap()
                .0
        }
        2 => {
            index
                .search_with_specialized_batch::<2, false>(query, top_k, workspace)
                .unwrap()
                .0
        }
        3 => {
            index
                .search_with_specialized_batch::<4, false>(query, top_k, workspace)
                .unwrap()
                .0
        }
        _ => unreachable!(),
    }
}

fn search_factorial(
    index: &HnswIndex,
    query: &[f32],
    workspace: &mut SearchWorkspace,
    variant: usize,
    top_k: usize,
) -> Vec<SearchResult> {
    match variant {
        0 => {
            index
                .search_with_fixed_schedule::<4, 2, false>(query, top_k, workspace)
                .unwrap()
                .0
        }
        1 => {
            index
                .search_with_fixed_schedule::<4, 4, false>(query, top_k, workspace)
                .unwrap()
                .0
        }
        2 => {
            index
                .search_with_fixed_schedule::<8, 2, false>(query, top_k, workspace)
                .unwrap()
                .0
        }
        3 => {
            index
                .search_with_fixed_schedule::<8, 4, false>(query, top_k, workspace)
                .unwrap()
                .0
        }
        _ => unreachable!(),
    }
}

fn search_prefetch(
    index: &HnswIndex,
    query: &[f32],
    workspace: &mut SearchWorkspace,
    variant: usize,
    top_k: usize,
) -> Vec<SearchResult> {
    match variant {
        0 => {
            index
                .search_with_prefetched_batch::<0, false>(query, top_k, workspace)
                .unwrap()
                .0
        }
        1 => {
            index
                .search_with_prefetched_batch::<1, false>(query, top_k, workspace)
                .unwrap()
                .0
        }
        _ => unreachable!(),
    }
}

fn bits(points: &[SearchResult]) -> Vec<(u64, u32)> {
    points.iter().map(|p| (p.id, p.score.to_bits())).collect()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut values = [8192usize, 64, 256, 512, 8, 42, 0, 10];
    let args: Vec<_> = std::env::args()
        .skip(1)
        .filter(|a| a != "--bench")
        .collect();
    if args.len() > values.len() {
        return Err("usage: batch_staging [N d Q ef repeats seed first top_k]".into());
    }
    for (slot, arg) in values.iter_mut().zip(args) {
        *slot = arg.parse()?;
    }
    let [n, d, q, ef, repeats, seed, first, top_k] = values;
    if n < 10 || top_k > n || [d, q, ef, repeats, top_k].contains(&0) {
        return Err("N >= 10, 1 <= top_k <= N and positive sizes required".into());
    }
    let truth_points = q.checked_mul(top_k).ok_or("truth count overflow")?;
    let count = q.checked_mul(repeats).ok_or("query count overflow")?;
    let query_seed = match std::env::var("HNSW_BATCH_QUERY_SEED") {
        Ok(value) => Some(value.parse::<u64>()?),
        Err(std::env::VarError::NotPresent) => None,
        Err(error) => return Err(error.into()),
    };
    let (records, queries) = if let Some(directory) = std::env::var_os("HNSW_BATCH_INPUT_DIR") {
        if query_seed.is_some() {
            return Err("query seed is only supported for synthetic input".into());
        }
        let directory = Path::new(&directory);
        (
            load_matrix(&directory.join("data.f32le"), n, d)?,
            load_matrix(&directory.join("test.f32le"), q, d)?,
        )
    } else {
        let mut state = seed as u64;
        let records = (0..n).map(|_| vector(&mut state, d)).collect::<Vec<_>>();
        let mut query_state = query_seed.unwrap_or(state);
        let queries = (0..q).map(|_| vector(&mut query_state, d)).collect();
        (records, queries)
    };
    let dense = DenseFlatIndex::from_records(
        d,
        records
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, v)| (i as u64, v)),
    )?;
    let truth: Vec<_> = queries
        .iter()
        .map(|v| dense.search(v, top_k))
        .collect::<Result<_, _>>()?;
    drop(dense);
    let mut index = HnswIndex::new(d, HnswConfig::new(16, 64, ef, 6)?)?;
    let mut insertion_ids: Vec<usize> = (0..records.len()).collect();
    if let Ok(seed) = std::env::var("HNSW_BATCH_INSERTION_SEED") {
        let mut state = seed.parse::<u64>()? ^ 0x9e3779b97f4a7c15;
        for i in (1..insertion_ids.len()).rev() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            insertion_ids.swap(i, (state % (i as u64 + 1)) as usize);
        }
    }
    eprintln!(
        "INSERTION_ORDER,{}",
        insertion_ids
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(";")
    );
    for id in insertion_ids {
        index.upsert(id as u64, records[id].clone())?;
    }
    drop(records);
    if std::env::var("HNSW_BATCH_CALIBRATE").as_deref() == Ok("1") {
        let mut workspace = SearchWorkspace::new();
        println!("ef,hits,total");
        for ef in [128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096] {
            index.set_ef_search(ef)?;
            let mut hits = 0;
            for (query, expected) in queries.iter().zip(&truth) {
                let results = index.search_with_workspace(query, top_k, &mut workspace)?;
                hits += results
                    .iter()
                    .filter(|point| expected.iter().any(|truth| truth.id == point.id))
                    .count();
            }
            println!("{ef},{hits},{truth_points}");
        }
        return Ok(());
    }
    let interleave = std::env::var("HNSW_BATCH_INTERLEAVE").as_deref() == Ok("1");
    let specialized = std::env::var("HNSW_BATCH_SPECIALIZED").as_deref() == Ok("1");
    let packed_mode = std::env::var("HNSW_BATCH_PACKED").as_deref() == Ok("1");
    let dense_schedule_mode = std::env::var("HNSW_BATCH_DENSE_SCHEDULE").as_deref() == Ok("1");
    let visited_control_mode = std::env::var("HNSW_BATCH_VISITED_CONTROL").as_deref() == Ok("1");
    let factorial = std::env::var("HNSW_BATCH_FACTORIAL").as_deref() == Ok("1");
    let prefetch = std::env::var("HNSW_BATCH_PREFETCH").as_deref() == Ok("1");
    let output_select = std::env::var("HNSW_BATCH_OUTPUT_SELECT").as_deref() == Ok("1");
    let runtime_output = std::env::var("HNSW_BATCH_RUNTIME_OUTPUT").as_deref() == Ok("1");
    let runtime_null = std::env::var("HNSW_BATCH_RUNTIME_NULL").as_deref() == Ok("1");
    if [
        packed_mode,
        dense_schedule_mode,
        visited_control_mode,
        runtime_output,
        runtime_null,
        output_select,
        prefetch,
        factorial,
        specialized,
        interleave,
    ]
    .iter()
    .filter(|v| **v)
    .count()
        > 1
    {
        return Err("select only one experiment mode".into());
    }
    type Search = fn(&HnswIndex, &[f32], &mut SearchWorkspace, usize, usize) -> Vec<SearchResult>;
    let experiment: Search = if dense_schedule_mode {
        search_dense_schedule
    } else if visited_control_mode {
        search_visited_control
    } else if runtime_output {
        search_runtime_output
    } else if runtime_null {
        search_runtime_null
    } else if output_select {
        search_output_select
    } else if prefetch {
        search_prefetch
    } else if factorial {
        search_factorial
    } else if specialized {
        search_specialized
    } else if interleave {
        search_interleaved
    } else {
        search
    };
    let packed = if packed_mode {
        let start = Instant::now();
        let view = PackedQueryView::new(&index)?;
        let conversion_ns = start.elapsed().as_nanos();
        if !view.verify_graph() {
            return Err("packed graph differs from source".into());
        }
        eprintln!(
            "PACKED_VERIFIED,{conversion_ns},{}",
            view.buffer_payload_bytes()
        );
        Some(view)
    } else {
        None
    };
    let experiment =
        |index: &HnswIndex, query: &[f32], workspace: &mut SearchWorkspace, variant, top_k| {
            if let Some(view) = &packed {
                packed_schedule::<false>(index, view, query, workspace, variant, top_k).0
            } else {
                experiment(index, query, workspace, variant, top_k)
            }
        };
    // One workspace gives all arms the same HashSet hasher and retained capacity.
    let mut workspace = if packed_mode || visited_control_mode || dense_schedule_mode {
        SearchWorkspace::with_dense_visited(n)
    } else {
        SearchWorkspace::new()
    };
    let variant_count = if prefetch || output_select || runtime_output || runtime_null {
        2
    } else {
        4
    };
    if prefetch {
        index.search_with_prefetched_batch::<1, false>(&queries[0], top_k, &mut workspace)?;
    }
    let mut hits = 0;
    for (query, expected) in queries.iter().zip(&truth) {
        let reference = search(&index, query, &mut workspace, 0, top_k);
        hits += reference
            .iter()
            .filter(|p| expected.iter().any(|t| t.id == p.id))
            .count();
        for variant in 0..variant_count {
            assert_eq!(
                bits(&reference),
                bits(&experiment(&index, query, &mut workspace, variant, top_k))
            );
        }
        let (_, stats) = index.search_with_workspace_and_stats(query, top_k, &mut workspace)?;
        if packed_mode || visited_control_mode || dense_schedule_mode {
            let mut expected = stats;
            expected.visited_capacity = 0;
            expected.visited_capacity_growths = 0;
            for variant in 0..4 {
                let (points, mut observed) = if let Some(view) = &packed {
                    packed_schedule::<true>(&index, view, query, &mut workspace, variant, top_k)
                } else if dense_schedule_mode {
                    dense_schedule::<true>(&index, query, &mut workspace, variant, top_k)
                } else {
                    visited_control::<true>(&index, query, &mut workspace, variant, top_k)
                };
                assert_eq!(bits(&reference), bits(&points));
                observed.visited_capacity = 0;
                observed.visited_capacity_growths = 0;
                assert_eq!(expected, observed);
            }
        } else if runtime_output || runtime_null {
            for variant in 0..2 {
                let select = runtime_output && variant != 0;
                let (points, mut observed) = index.search_with_runtime_output::<true>(
                    query,
                    top_k,
                    &mut workspace,
                    select,
                )?;
                assert_eq!(bits(&reference), bits(&points));
                if select {
                    assert_eq!(observed.candidate_output_sort_items, points.len() as u64);
                    observed.candidate_output_sort_items = stats.candidate_output_sort_items;
                }
                assert_eq!(stats, observed);
            }
        } else if output_select {
            for variant in 0..2 {
                let (points, mut observed) = if variant == 0 {
                    index.search_with_fixed_schedule::<8, 2, true>(query, top_k, &mut workspace)?
                } else {
                    index.search_with_partial_output::<true>(query, top_k, &mut workspace)?
                };
                assert_eq!(bits(&reference), bits(&points));
                if variant == 1 {
                    assert_eq!(observed.candidate_output_sort_items, points.len() as u64);
                    observed.candidate_output_sort_items = stats.candidate_output_sort_items;
                }
                assert_eq!(stats, observed);
            }
        } else if prefetch {
            for variant in 0..2 {
                let (points, observed) = if variant == 0 {
                    index.search_with_prefetched_batch::<0, true>(query, top_k, &mut workspace)?
                } else {
                    index.search_with_prefetched_batch::<1, true>(query, top_k, &mut workspace)?
                };
                assert_eq!(bits(&reference), bits(&points));
                assert_eq!(stats, observed);
            }
        } else if factorial {
            for variant in 0..4 {
                let (points, observed) = match variant {
                    0 => index.search_with_fixed_schedule::<4, 2, true>(
                        query,
                        top_k,
                        &mut workspace,
                    )?,
                    1 => index.search_with_fixed_schedule::<4, 4, true>(
                        query,
                        top_k,
                        &mut workspace,
                    )?,
                    2 => index.search_with_fixed_schedule::<8, 2, true>(
                        query,
                        top_k,
                        &mut workspace,
                    )?,
                    _ => index.search_with_fixed_schedule::<8, 4, true>(
                        query,
                        top_k,
                        &mut workspace,
                    )?,
                };
                assert_eq!(bits(&reference), bits(&points));
                assert_eq!(stats, observed);
            }
        } else {
            for batch in [1, 4, 8] {
                let (points, observed) = if specialized {
                    match batch {
                        1 => index.search_with_interleaved_batch::<4, true>(
                            query,
                            top_k,
                            &mut workspace,
                        )?,
                        4 => index.search_with_specialized_batch::<2, true>(
                            query,
                            top_k,
                            &mut workspace,
                        )?,
                        _ => index.search_with_specialized_batch::<4, true>(
                            query,
                            top_k,
                            &mut workspace,
                        )?,
                    }
                } else if interleave {
                    match batch {
                        1 => index.search_with_interleaved_batch::<1, true>(
                            query,
                            top_k,
                            &mut workspace,
                        )?,
                        4 => index.search_with_interleaved_batch::<2, true>(
                            query,
                            top_k,
                            &mut workspace,
                        )?,
                        _ => index.search_with_interleaved_batch::<4, true>(
                            query,
                            top_k,
                            &mut workspace,
                        )?,
                    }
                } else {
                    match batch {
                        1 => index.search_with_neighbor_batch::<1, true>(
                            query,
                            top_k,
                            &mut workspace,
                        )?,
                        4 => index.search_with_neighbor_batch::<4, true>(
                            query,
                            top_k,
                            &mut workspace,
                        )?,
                        _ => index.search_with_neighbor_batch::<8, true>(
                            query,
                            top_k,
                            &mut workspace,
                        )?,
                    }
                };
                assert_eq!(bits(&reference), bits(&points));
                assert_eq!(stats, observed);
            }
        }
    }
    let recall = hits as f64 / truth_points as f64;
    eprintln!("BATCH_VERIFIED,{q},{recall:.9}");
    let pmu = std::env::var("HNSW_BATCH_PMU").as_deref() == Ok("1");
    let reader = if pmu {
        Some(thread_counters::Reader::open()?)
    } else {
        None
    };
    let names: &[&str] = if packed_mode {
        &["HashOriginal", "HashB8W2", "PackedOriginal", "PackedB8W2"]
    } else if dense_schedule_mode {
        &[
            "DenseOriginal",
            "DenseStageB8",
            "DenseGatherW1",
            "DensePairW2",
        ]
    } else if visited_control_mode {
        &["HashOriginal", "DenseOriginal", "HashB8W2", "DenseB8W2"]
    } else if runtime_output {
        &["RuntimeFull", "RuntimeSelect"]
    } else if runtime_null {
        &["NullFullA", "NullFullB"]
    } else if output_select {
        &["FullSort", "SelectTopK"]
    } else if prefetch {
        &["P0", "P1"]
    } else if factorial {
        &["B4W2", "B4W4", "B8W2", "B8W4"]
    } else if specialized {
        &["B8", "W4", "Fixed2", "Fixed4"]
    } else if interleave {
        &["B8", "W1", "W2", "W4"]
    } else {
        &["original", "B1", "B4", "B8"]
    };
    if std::env::var("HNSW_BATCH_IOREPORT").as_deref() == Ok("1") {
        if !factorial || pmu || first != 2 || top_k != 10 {
            return Err(
                "IOReport pilot requires factorial B8W2 (first=2), without PMU, top_k=10".into(),
            );
        }
        for query in &queries {
            black_box(experiment(&index, query, &mut workspace, 2, top_k));
        }
        println!("HNSW_READY,{n},{d},{q},{ef},{seed},B8W2,{recall:.9}");
        io::stdout().flush()?;
        for line in io::stdin().lock().lines() {
            if line? != "RUN" {
                return Err("expected RUN command".into());
            }
            let start = Instant::now();
            let mut completed = 0u64;
            let mut results = 0u64;
            while start.elapsed().as_secs() < 2 {
                for query in &queries {
                    let points = experiment(&index, black_box(query), &mut workspace, 2, top_k);
                    results += points.len() as u64;
                    black_box(points);
                    completed += 1;
                }
            }
            println!(
                "HNSW_DONE,{completed},{results},{}",
                start.elapsed().as_nanos()
            );
            io::stdout().flush()?;
        }
        return Ok(());
    }
    let mut observations = Vec::new();
    for offset in 0..names.len() {
        let variant = (first % names.len() + offset) % names.len();
        for query in &queries {
            black_box(experiment(&index, query, &mut workspace, variant, top_k));
        }
        let start = Instant::now();
        let before = reader.as_ref().map(|r| r.snapshot()).transpose()?;
        for _ in 0..repeats {
            for query in &queries {
                black_box(experiment(
                    &index,
                    black_box(query),
                    &mut workspace,
                    variant,
                    top_k,
                ));
            }
        }
        let after = reader.as_ref().map(|r| r.snapshot()).transpose()?;
        let elapsed = start.elapsed().as_secs_f64();
        let raw = if let (Some(r), Some(a), Some(b)) = (&reader, before, after) {
            a[..r.count]
                .iter()
                .zip(b)
                .map(|(a, b)| b.checked_sub(*a).ok_or("counter decreased"))
                .collect::<Result<Vec<_>, _>>()?
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(";")
        } else {
            "na".into()
        };
        observations.push((names[variant], elapsed, raw));
    }
    println!(
        "BATCH,variant,n,dimension,seed,queries,ef_search,repeats,recall,batch_us_per_query,counters,top_k"
    );
    for (name, elapsed, raw) in observations {
        println!(
            "BATCH,{name},{n},{d},{seed},{count},{ef},{repeats},{recall:.9},{:.6},{raw},{top_k}",
            elapsed * 1e6 / count as f64
        );
    }
    Ok(())
}
