#[path = "../research/thread_counters.rs"]
mod thread_counters;
use hnsw_scheduling::{
    FlatIndex, HnswConfig, HnswIndex, QueryStats, SearchResult, SearchWorkspace, VectorIndex,
};
use std::hint::black_box;
use std::time::Instant;

fn vector(state: &mut u64, dimension: usize) -> Vec<f32> {
    (0..dimension)
        .map(|_| {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*state >> 40) as f32 / 16777216.0) * 2.0 - 1.0
        })
        .collect()
}

fn percentile(samples: &[f64], p: f64) -> f64 {
    samples[((samples.len() as f64 * p).ceil() as usize).saturating_sub(1)]
}

#[derive(Clone, Copy)]
enum WorkspaceMode {
    Fresh,
    Preallocated,
    Reused,
}

struct QueryDriver<'a> {
    index: &'a HnswIndex,
    mode: WorkspaceMode,
    capacity_hint: usize,
    workspace: SearchWorkspace,
}

impl QueryDriver<'_> {
    fn name(&self) -> &'static str {
        match self.mode {
            WorkspaceMode::Fresh => "fresh",
            WorkspaceMode::Preallocated => "preallocated",
            WorkspaceMode::Reused => "reused",
        }
    }
    fn search(&mut self, query: &[f32], k: usize) -> hnsw_scheduling::Result<Vec<SearchResult>> {
        match self.mode {
            WorkspaceMode::Fresh => self.index.search(query, k),
            WorkspaceMode::Preallocated => {
                let mut workspace = SearchWorkspace::with_capacity(self.capacity_hint);
                self.index.search_with_workspace(query, k, &mut workspace)
            }
            WorkspaceMode::Reused => {
                self.index
                    .search_with_workspace(query, k, &mut self.workspace)
            }
        }
    }
    fn stats(
        &mut self,
        query: &[f32],
        k: usize,
    ) -> hnsw_scheduling::Result<(Vec<SearchResult>, QueryStats)> {
        match self.mode {
            WorkspaceMode::Fresh => self.index.search_with_stats(query, k),
            WorkspaceMode::Preallocated => {
                let mut workspace = SearchWorkspace::with_capacity(self.capacity_hint);
                self.index
                    .search_with_workspace_and_stats(query, k, &mut workspace)
            }
            WorkspaceMode::Reused => {
                self.index
                    .search_with_workspace_and_stats(query, k, &mut self.workspace)
            }
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args()
        .skip(1)
        .filter(|s| s != "--bench")
        .collect();
    if args.len() > 9 {
        return Err(
            "usage: baseline [n dimension queries ef_search k repeats seed m ef_construction]"
                .into(),
        );
    }
    let defaults = [1000usize, 32, 100, 32, 10, 3, 42, 8, 32];
    let mut values = defaults;
    for (i, arg) in args.iter().enumerate() {
        values[i] = arg.parse()?;
    }
    let [
        n,
        dimension,
        query_count,
        ef,
        k,
        repeats,
        seed,
        m,
        ef_construction,
    ] = values;
    if [n, dimension, query_count, ef, k, repeats].contains(&0) {
        return Err("all sizes, ef, k and repeats must be positive".into());
    }
    let config = HnswConfig::new(m, ef_construction, ef, 6)?;
    let mut state = seed as u64;
    let records: Vec<_> = (0..n).map(|_| vector(&mut state, dimension)).collect();
    // Continue the generator stream so queries are separate from inserted vectors.
    let queries: Vec<_> = (0..query_count)
        .map(|_| vector(&mut state, dimension))
        .collect();
    let mut flat = FlatIndex::new(dimension)?;
    for (id, v) in records.iter().enumerate() {
        flat.upsert(id as u64, v.clone())?;
    }
    let truth: Vec<_> = queries
        .iter()
        .map(|q| flat.search(q, k))
        .collect::<Result<_, _>>()?;
    let mut index = HnswIndex::new(dimension, config)?;
    let build_start = Instant::now();
    for (id, v) in records.into_iter().enumerate() {
        index.upsert(id as u64, v)?;
    }
    let build_ms = build_start.elapsed().as_secs_f64() * 1000.;

    let mode = match std::env::var("HNSW_WORKSPACE").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("fresh") => WorkspaceMode::Fresh,
        Ok("preallocated") => WorkspaceMode::Preallocated,
        Ok("reused") => WorkspaceMode::Reused,
        _ => return Err("HNSW_WORKSPACE must be fresh, preallocated or reused".into()),
    };
    let mut driver = QueryDriver {
        index: &index,
        mode,
        capacity_hint: n.min(ef.max(k).saturating_mul(2)),
        workspace: SearchWorkspace::new(),
    };
    let mut first_query_us = 0.;
    // Recall computation and warm-up are outside the timed region.
    let mut recall = 0.;
    for (ordinal, (q, expected)) in queries.iter().zip(&truth).enumerate() {
        let first_start = Instant::now();
        let actual = driver.search(q, k)?;
        if ordinal == 0 {
            first_query_us = first_start.elapsed().as_secs_f64() * 1e6;
        }
        recall += actual
            .iter()
            .filter(|a| expected.iter().any(|b| a.id == b.id))
            .count() as f64
            / expected.len() as f64;
    }
    recall /= query_count as f64;
    eprintln!("WORKSPACE_INFO,mode,capacity_hint,retained_capacity,first_query_us");
    eprintln!(
        "WORKSPACE_INFO,{},{},{},{first_query_us:.3}",
        driver.name(),
        driver.capacity_hint,
        driver.workspace.visited_capacity()
    );
    if std::env::var("HNSW_QUERY_TRACE").as_deref() == Ok("1") {
        for (ordinal, query) in queries.iter().enumerate() {
            let trace = driver
                .search(query, k)?
                .iter()
                .map(|point| format!("{}:{:08x}", point.id, point.score.to_bits()))
                .collect::<Vec<_>>()
                .join(";");
            eprintln!("QUERY_TRACE,{ordinal},{trace}");
        }
    }
    if std::env::var("HNSW_QUERY_STATS").as_deref() == Ok("1") {
        eprintln!(
            "QUERY_STATS_CSV,query,distance_evaluations,upper_distance_evaluations,final_distance_evaluations,record_lookups,adjacency_lookups,upper_neighbor_visits,bottom_neighbor_visits,visited_checks,visited_capacity_growths,visited_capacity,newly_visited_nodes,candidate_pushes,candidate_pops,expanded_nodes,result_admissions,prune_calls,prune_input_items,worst_score_calls,worst_score_items,result_heap_pushes,result_heap_pops,candidate_output_sort_items,final_sort_items"
        );
        for (ordinal, query) in queries.iter().enumerate() {
            let (observed, stats) = driver.stats(query, k)?;
            assert_eq!(observed, index.search(query, k)?);
            eprintln!(
                "QUERY_STATS_CSV,{ordinal},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                stats.distance_evaluations,
                stats.upper_distance_evaluations,
                stats.final_distance_evaluations,
                stats.record_lookups,
                stats.adjacency_lookups,
                stats.upper_neighbor_visits,
                stats.bottom_neighbor_visits,
                stats.visited_checks,
                stats.visited_capacity_growths,
                stats.visited_capacity,
                stats.newly_visited_nodes,
                stats.candidate_pushes,
                stats.candidate_pops,
                stats.expanded_nodes,
                stats.result_admissions,
                stats.prune_calls,
                stats.prune_input_items,
                stats.worst_score_calls,
                stats.worst_score_items,
                stats.result_heap_pushes,
                stats.result_heap_pops,
                stats.candidate_output_sort_items,
                stats.final_sort_items
            );
        }
    }
    if std::env::var("HNSW_PMU_COMPARE").as_deref() == Ok("1") {
        let total = query_count
            .checked_mul(repeats)
            .ok_or("query count overflow")?;
        // Both modes use this exact index, query order and search parameters.
        for query in &queries {
            driver.mode = WorkspaceMode::Fresh;
            let fresh = driver.search(query, k)?;
            driver.mode = WorkspaceMode::Reused;
            let reused = driver.search(query, k)?;
            assert_eq!(fresh.len(), reused.len());
            for (a, b) in fresh.iter().zip(&reused) {
                assert_eq!((a.id, a.score.to_bits()), (b.id, b.score.to_bits()));
            }
        }
        eprintln!("PMU_COMPARE_VERIFIED,{query_count}");
        let order = match std::env::var("HNSW_PMU_FIRST").as_deref() {
            Ok("reused") => [WorkspaceMode::Reused, WorkspaceMode::Fresh],
            Err(std::env::VarError::NotPresent) | Ok("fresh") => {
                [WorkspaceMode::Fresh, WorkspaceMode::Reused]
            }
            _ => return Err("HNSW_PMU_FIRST must be fresh or reused".into()),
        };
        let reader = thread_counters::Reader::open()?;
        let mut observations = Vec::with_capacity(2);
        for mode in order {
            driver.mode = mode;
            // Give each mode its own immediate full-query warm-up.
            for query in &queries {
                black_box(driver.search(query, k)?);
            }
            let start = Instant::now();
            let before = reader.snapshot()?;
            for _ in 0..repeats {
                for query in &queries {
                    black_box(driver.search(black_box(query), k)?);
                }
            }
            let after = reader.snapshot()?;
            let elapsed = start.elapsed().as_secs_f64();
            let deltas = before[..reader.count]
                .iter()
                .zip(&after)
                .map(|(a, b)| b.checked_sub(*a).ok_or("counter decreased or reset"))
                .collect::<Result<Vec<_>, _>>()?;
            observations.push((driver.name(), deltas, elapsed));
        }
        // All reporting is after both regions, so it cannot pollute either.
        println!("PMU_REGION,queries,recall,workspace,counters,batch_seconds");
        for (name, deltas, elapsed) in observations {
            let raw = deltas
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(";");
            println!("PMU_REGION,{total},{recall:.9},{name},{raw},{elapsed:.9}");
        }
        return Ok(());
    }
    if std::env::var("HNSW_PMU_REGION").as_deref() == Ok("1") {
        let total = query_count
            .checked_mul(repeats)
            .ok_or("query count overflow")?;
        let reader = thread_counters::Reader::open()?;
        let before = reader.snapshot()?;
        for _ in 0..repeats {
            for query in &queries {
                black_box(driver.search(black_box(query), k)?);
            }
        }
        let after = reader.snapshot()?;
        // Formatting and all reporting are after the second snapshot. Result
        // destruction and loop overhead are included in this batch region.
        let deltas = before[..reader.count]
            .iter()
            .zip(&after)
            .map(|(a, b)| b.checked_sub(*a).ok_or("counter decreased or reset"))
            .collect::<Result<Vec<_>, _>>()?;
        let raw = deltas
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(";");
        println!("PMU_REGION,queries,recall,workspace,counters");
        println!("PMU_REGION,{total},{recall:.9},{},{raw}", driver.name());
        return Ok(());
    }
    if let Ok(seconds) = std::env::var("HNSW_PROFILE_SECONDS") {
        let seconds: u64 = seconds.parse()?;
        if seconds == 0 {
            return Err("profile duration must be positive".into());
        }
        eprintln!("PROFILE_READY");
        let start = Instant::now();
        while start.elapsed().as_secs() < seconds {
            for query in &queries {
                black_box(driver.search(black_box(query), k)?);
            }
        }
        return Ok(());
    }
    let mut samples = Vec::with_capacity(query_count * repeats);
    for _ in 0..repeats {
        for q in &queries {
            let start = Instant::now();
            let result = driver.search(black_box(q), k)?;
            let elapsed = start.elapsed().as_secs_f64();
            black_box(&result);
            // Result destruction and reporting are outside this interval.
            samples.push(elapsed);
        }
    }
    let qps = samples.len() as f64 / samples.iter().sum::<f64>();
    samples.sort_by(f64::total_cmp);
    let revision = std::env::var("HNSW_RESEARCH_COMMIT").unwrap_or_else(|_| "unrecorded".into());
    println!(
        "implementation,commit,n,dimension,queries,m,ef_construction,ef_search,k,repeats,seed,threads,recall,build_ms,p50_us,p95_us,p99_us,qps"
    );
    println!(
        "rustv-visited-{},{revision},{n},{dimension},{query_count},{},{},{ef},{k},{repeats},{seed},1,{recall:.6},{build_ms:.3},{:.3},{:.3},{:.3},{qps:.3}",
        driver.name(),
        config.max_neighbors,
        config.ef_construction,
        percentile(&samples, 0.5) * 1e6,
        percentile(&samples, 0.95) * 1e6,
        percentile(&samples, 0.99) * 1e6
    );
    Ok(())
}
