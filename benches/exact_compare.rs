use hnsw_scheduling::{
    DenseFlatIndex, FlatIndex, HnswConfig, HnswIndex, SearchResult, VectorIndex,
};
use std::hint::black_box;
use std::time::Instant;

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

fn measure(
    search: impl Fn(&[f32]) -> Vec<SearchResult>,
    queries: &[Vec<f32>],
    output: &mut Vec<f64>,
) {
    for query in queries {
        let start = Instant::now();
        let results = search(black_box(query));
        output.push(start.elapsed().as_secs_f64());
        black_box(&results);
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut values = [2048usize, 64, 256, 512, 10, 6, 42, 16, 64];
    let args: Vec<_> = std::env::args()
        .skip(1)
        .filter(|s| s != "--bench")
        .collect();
    if args.len() > values.len() {
        return Err("usage: exact_compare [N d queries ef k repeats seed M efConstruction]".into());
    }
    for (i, arg) in args.iter().enumerate() {
        values[i] = arg.parse()?;
    }
    let [n, dimension, count, ef, k, repeats, seed, m, efc] = values;
    if [n, dimension, count, ef, k, repeats].contains(&0) {
        return Err("sizes must be positive".into());
    }
    let config = HnswConfig::new(m, efc, ef, 6)?;
    let mut state = seed as u64;
    let records: Vec<_> = (0..n)
        .map(|id| (id as u64, vector(&mut state, dimension)))
        .collect();
    let queries: Vec<_> = (0..count).map(|_| vector(&mut state, dimension)).collect();
    let dense = DenseFlatIndex::from_records(dimension, records.clone())?;
    let mut oracle = FlatIndex::new(dimension)?;
    let mut hnsw = HnswIndex::new(dimension, config)?;
    for (id, vector) in records {
        oracle.upsert(id, vector.clone())?;
        hnsw.upsert(id, vector)?;
    }
    let mut recall = 0.;
    for query in &queries {
        let truth = oracle.search(query, k)?;
        assert_eq!(dense.search(query, k)?, truth);
        let actual = hnsw.search(query, k)?;
        recall += actual
            .iter()
            .filter(|p| truth.iter().any(|q| p.id == q.id))
            .count() as f64
            / truth.len() as f64;
    }
    recall /= count as f64;
    let mut dense_times = Vec::with_capacity(count * repeats);
    let mut hnsw_times = Vec::with_capacity(count * repeats);
    // Swap algorithm order each sweep. Construction, truth, checks and warm-up
    // precede this phase; returned-result destruction is outside each interval.
    let first = std::env::var("HNSW_EXACT_FIRST").unwrap_or_else(|_| "dense".into());
    if first != "dense" && first != "hnsw" {
        return Err("HNSW_EXACT_FIRST must be dense or hnsw".into());
    }
    for repeat in 0..repeats {
        if (repeat % 2 == 0) == (first == "dense") {
            measure(|q| dense.search(q, k).unwrap(), &queries, &mut dense_times);
            measure(|q| hnsw.search(q, k).unwrap(), &queries, &mut hnsw_times);
        } else {
            measure(|q| hnsw.search(q, k).unwrap(), &queries, &mut hnsw_times);
            measure(|q| dense.search(q, k).unwrap(), &queries, &mut dense_times);
        }
    }
    println!(
        "implementation,n,dimension,queries,m,ef_construction,ef_search,k,repeats,seed,threads,recall,p50_us,p95_us,p99_us,qps"
    );
    for (name, mut samples, quality) in [
        ("dense-exact", dense_times, 1.),
        ("hnsw", hnsw_times, recall),
    ] {
        let qps = samples.len() as f64 / samples.iter().sum::<f64>();
        samples.sort_by(f64::total_cmp);
        let p = |fraction: f64| {
            samples[((samples.len() as f64 * fraction).ceil() as usize).saturating_sub(1)] * 1e6
        };
        let parameters = if name == "hnsw" {
            format!("{m},{efc},{ef}")
        } else {
            "na,na,na".into()
        };
        println!(
            "{name},{n},{dimension},{count},{parameters},{k},{repeats},{seed},1,{quality:.6},{:.3},{:.3},{:.3},{qps:.3}",
            p(0.5),
            p(0.95),
            p(0.99)
        );
    }
    Ok(())
}
