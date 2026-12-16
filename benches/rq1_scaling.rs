#[path = "../research/rq1_protocol.rs"]
mod protocol;
use hnsw_scheduling::{
    DenseFlatIndex, FlatIndex, HnswConfig, HnswIndex, QueryStats, SearchResult, SearchWorkspace,
    VectorIndex,
};
use protocol::{QualityStatus, Stream, generate, select_ef};
use std::collections::BTreeSet;
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

fn save_inputs(directory: &Path, name: &str, rows: &[Vec<f32>]) -> std::io::Result<()> {
    let mut file = BufWriter::new(std::fs::File::create(directory.join(name))?);
    file.write_all(&(rows.len() as u64).to_le_bytes())?;
    file.write_all(&(rows[0].len() as u64).to_le_bytes())?;
    for row in rows {
        for value in row {
            file.write_all(&value.to_le_bytes())?;
        }
    }
    file.flush()
}

fn load_inputs(
    directory: &Path,
    name: &str,
    rows: usize,
    dimension: usize,
) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
    let bytes = std::fs::read(directory.join(name))?;
    let size = rows
        .checked_mul(dimension)
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_add(16))
        .ok_or("input size overflow")?;
    if bytes.len() != size
        || u64::from_le_bytes(bytes[..8].try_into()?) != rows as u64
        || u64::from_le_bytes(bytes[8..16].try_into()?) != dimension as u64
    {
        return Err("input shape or length mismatch".into());
    }
    let values: Vec<f32> = bytes[16..]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    if values.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite input".into());
    }
    Ok(values.chunks_exact(dimension).map(|r| r.to_vec()).collect())
}

fn save_truth(directory: &Path, name: &str, truth: &[Vec<SearchResult>]) -> std::io::Result<()> {
    let mut file = BufWriter::new(std::fs::File::create(directory.join(name))?);
    for row in truth {
        for result in row {
            write!(file, "{} ", result.id)?;
        }
        writeln!(file)?;
    }
    file.flush()
}

fn recall(actual: &[Vec<SearchResult>], expected: &[Vec<SearchResult>]) -> (f64, f64) {
    let values: Vec<_> = actual
        .iter()
        .zip(expected)
        .map(|(a, truth)| {
            a.iter()
                .filter(|p| truth.iter().any(|t| t.id == p.id))
                .count() as f64
                / truth.len() as f64
        })
        .collect();
    (
        values.iter().sum::<f64>() / values.len() as f64,
        values.into_iter().fold(1., f64::min),
    )
}

fn measure(
    mut search: impl FnMut(&[f32]) -> Vec<SearchResult>,
    queries: &[Vec<f32>],
    times: &mut Vec<f64>,
) {
    for query in queries {
        let start = Instant::now();
        let results = search(black_box(query));
        let elapsed = start.elapsed().as_secs_f64();
        black_box(&results);
        times.push(elapsed);
    }
}

fn latency(samples: &mut [f64]) -> (f64, f64, f64, f64) {
    let qps = samples.len() as f64 / samples.iter().sum::<f64>();
    samples.sort_by(f64::total_cmp);
    let p = |fraction: f64| {
        samples[((samples.len() as f64 * fraction).ceil() as usize).saturating_sub(1)] * 1e6
    };
    (p(0.5), p(0.95), p(0.99), qps)
}

struct Case {
    ef: usize,
    workspace: SearchWorkspace,
    actual: Vec<Vec<SearchResult>>,
    quality: (f64, f64),
    stats: QueryStats,
    times: Vec<f64>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut values = [2048usize, 64, 256, 1024, 6, 42, 16, 64];
    let args: Vec<_> = std::env::args()
        .skip(1)
        .filter(|s| s != "--bench")
        .collect();
    if args.len() > values.len() {
        return Err("usage: rq1_scaling [N d calibration_queries test_queries repeats seed M efConstruction]".into());
    }
    for (i, arg) in args.iter().enumerate() {
        values[i] = arg.parse()?;
    }
    let [
        n,
        dimension,
        calibration_count,
        test_count,
        repeats,
        seed,
        m,
        efc,
    ] = values;
    if n < 10 || [dimension, calibration_count, test_count, repeats].contains(&0) {
        return Err("N >= 10 and positive sizes required".into());
    }
    let sample_count = test_count
        .checked_mul(repeats)
        .ok_or("sample count overflow")?;
    let first: usize = std::env::var("HNSW_RQ1_FIRST")
        .unwrap_or_else(|_| "0".into())
        .parse()?;
    let input = |name: &str, count: usize, stream| {
        if let Some(directory) = std::env::var_os("HNSW_RQ1_LOAD_DIR") {
            load_inputs(Path::new(&directory), name, count, dimension)
        } else {
            Ok(generate(count, dimension, seed as u64, stream))
        }
    };
    let records = input("data.f32le", n, Stream::Data)?;
    let calibration = input("calibration.f32le", calibration_count, Stream::Calibration)?;
    let test = input("test.f32le", test_count, Stream::Test)?;
    if let Some(directory) = std::env::var_os("HNSW_RQ1_INPUT_DIR") {
        let directory = Path::new(&directory);
        std::fs::create_dir_all(directory)?;
        save_inputs(directory, "data.f32le", &records)?;
        save_inputs(directory, "calibration.f32le", &calibration)?;
        save_inputs(directory, "test.f32le", &test)?;
    }
    let dense = DenseFlatIndex::from_records(
        dimension,
        records
            .iter()
            .cloned()
            .enumerate()
            .map(|(id, v)| (id as u64, v)),
    )?;
    let calibration_truth: Vec<_> = calibration
        .iter()
        .map(|q| dense.search(q, 10))
        .collect::<Result<_, _>>()?;
    let test_truth: Vec<_> = test
        .iter()
        .map(|q| dense.search(q, 10))
        .collect::<Result<_, _>>()?;
    if let Some(directory) = std::env::var_os("HNSW_RQ1_INPUT_DIR") {
        save_truth(
            Path::new(&directory),
            "calibration.truth",
            &calibration_truth,
        )?;
        save_truth(Path::new(&directory), "test.truth", &test_truth)?;
    }
    {
        let mut oracle = FlatIndex::new(dimension)?;
        for (id, values) in records.iter().enumerate() {
            oracle.upsert(id as u64, values.clone())?;
        }
        for (query, truth) in calibration
            .iter()
            .zip(&calibration_truth)
            .take(4)
            .chain(test.iter().zip(&test_truth).take(4))
        {
            let reference = oracle.search(query, 10)?;
            assert_eq!(
                reference
                    .iter()
                    .map(|p| (p.id, p.score.to_bits()))
                    .collect::<Vec<_>>(),
                truth
                    .iter()
                    .map(|p| (p.id, p.score.to_bits()))
                    .collect::<Vec<_>>()
            );
        }
    }
    let config = HnswConfig::new(m, efc, 32, 6)?;
    let mut index = HnswIndex::new(dimension, config)?;
    for (id, values) in records.into_iter().enumerate() {
        index.upsert(id as u64, values)?;
    }
    let widths: BTreeSet<_> = [16usize, 32, 64, 128, 256, 512, 1024, 2048]
        .into_iter()
        .map(|ef| ef.min(n))
        .collect();
    let mut curve = Vec::new();
    let mut calibration_workspace = SearchWorkspace::new();
    println!("RQ1_CAL,n,dimension,seed,m,ef_construction,ef_search,queries,recall");
    for &ef in &widths {
        index.set_ef_search(ef)?;
        let actual: Vec<_> = calibration
            .iter()
            .map(|q| index.search_with_workspace(q, 10, &mut calibration_workspace))
            .collect::<Result<_, _>>()?;
        let quality = recall(&actual, &calibration_truth).0;
        curve.push((ef, quality));
        println!("RQ1_CAL,{n},{dimension},{seed},{m},{efc},{ef},{calibration_count},{quality:.9}");
    }
    drop(calibration_workspace);
    drop(calibration_truth);
    drop(calibration);
    let targets = [0.95, 0.99];
    let selected: Vec<_> = targets
        .iter()
        .map(|&target| select_ef(&curve, target))
        .collect();
    let maximum = *widths.last().unwrap();
    let evaluated: BTreeSet<_> = selected.iter().map(|ef| ef.unwrap_or(maximum)).collect();
    let mut cases = Vec::new();
    for ef in evaluated {
        index.set_ef_search(ef)?;
        let mut workspace = SearchWorkspace::new();
        let actual: Vec<_> = test
            .iter()
            .map(|q| index.search_with_workspace(q, 10, &mut workspace))
            .collect::<Result<_, _>>()?;
        let quality = recall(&actual, &test_truth);
        let mut totals = QueryStats::default();
        for (query, expected) in test.iter().zip(&actual) {
            let (observed, stats) =
                index.search_with_workspace_and_stats(query, 10, &mut workspace)?;
            assert_eq!(
                observed
                    .iter()
                    .map(|p| (p.id, p.score.to_bits()))
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|p| (p.id, p.score.to_bits()))
                    .collect::<Vec<_>>()
            );
            totals.distance_evaluations += stats.distance_evaluations;
            totals.record_lookups += stats.record_lookups;
            totals.expanded_nodes += stats.expanded_nodes;
            totals.visited_checks += stats.visited_checks;
            totals.newly_visited_nodes += stats.newly_visited_nodes;
            totals.visited_capacity_growths += stats.visited_capacity_growths;
            totals.visited_capacity = totals.visited_capacity.max(stats.visited_capacity);
        }
        cases.push(Case {
            ef,
            workspace,
            actual,
            quality,
            stats: totals,
            times: Vec::with_capacity(sample_count),
        });
    }
    // Explicit warm-up for the exact baseline; HNSW has full held-out validation
    // and diagnostic warm-up above. Neither quality nor diagnostics are timed.
    for query in &test {
        black_box(dense.search(query, 10)?);
    }
    let mut dense_times = Vec::with_capacity(sample_count);
    let variants = cases.len() + 1;
    for repeat in 0..repeats {
        for offset in 0..variants {
            let variant = (first % variants + repeat + offset) % variants;
            if variant == 0 {
                measure(|q| dense.search(q, 10).unwrap(), &test, &mut dense_times);
            } else {
                let case = &mut cases[variant - 1];
                index.set_ef_search(case.ef)?;
                measure(
                    |q| {
                        index
                            .search_with_workspace(q, 10, &mut case.workspace)
                            .unwrap()
                    },
                    &test,
                    &mut case.times,
                );
            }
        }
    }
    println!(
        "RQ1_LAT,implementation,n,dimension,seed,ef_search,queries,k,repeats,recall,min_query_recall,p50_us,p95_us,p99_us,qps,distance_calls_per_query,record_lookups_per_query,expanded_nodes_per_query,visited_checks_per_query,new_nodes_per_query,visited_capacity,capacity_growths_diagnostic"
    );
    let dense_latency = latency(&mut dense_times);
    println!(
        "RQ1_LAT,dense-exact,{n},{dimension},{seed},na,{test_count},10,{repeats},1,1,{:.3},{:.3},{:.3},{:.3},na,na,na,na,na,na,na",
        dense_latency.0, dense_latency.1, dense_latency.2, dense_latency.3
    );
    let mut summaries = Vec::new();
    for case in &mut cases {
        let measured = latency(&mut case.times);
        let average = |count: u64| count as f64 / test_count as f64;
        println!(
            "RQ1_LAT,hnsw-reused,{n},{dimension},{seed},{},{test_count},10,{repeats},{:.9},{:.9},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{}",
            case.ef,
            case.quality.0,
            case.quality.1,
            measured.0,
            measured.1,
            measured.2,
            measured.3,
            average(case.stats.distance_evaluations),
            average(case.stats.record_lookups),
            average(case.stats.expanded_nodes),
            average(case.stats.visited_checks),
            average(case.stats.newly_visited_nodes),
            case.stats.visited_capacity,
            case.stats.visited_capacity_growths
        );
        summaries.push((case.ef, measured));
        // Keep quality observations alive through timing, without timing their drop.
        black_box(&case.actual);
    }
    println!(
        "RQ1_TARGET,n,dimension,seed,target,selected_ef,evaluated_ef,calibration_recall,test_recall,status,hnsw_p50_us,dense_p50_us,dense_over_hnsw_p50_ratio"
    );
    for (&target, chosen) in targets.iter().zip(&selected) {
        let evaluated = chosen.unwrap_or(maximum);
        let case = cases.iter().find(|c| c.ef == evaluated).unwrap();
        let metrics = summaries.iter().find(|c| c.0 == evaluated).unwrap().1;
        let calibrated = curve.iter().find(|c| c.0 == evaluated).unwrap().1;
        let status = QualityStatus::classify(*chosen, case.quality.0, target);
        let ratio = if status == QualityStatus::Qualified {
            format!("{:.6}", dense_latency.0 / metrics.0)
        } else {
            "na".into()
        };
        let chosen = chosen.map_or_else(|| "na".into(), |ef| ef.to_string());
        println!(
            "RQ1_TARGET,{n},{dimension},{seed},{target:.2},{chosen},{evaluated},{calibrated:.9},{:.9},{},{:.3},{:.3},{ratio}",
            case.quality.0,
            status.as_str(),
            metrics.0,
            dense_latency.0
        );
    }
    Ok(())
}
