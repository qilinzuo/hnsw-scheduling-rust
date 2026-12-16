//! Streaming HNSW-only build process: no full input copy, truth index or queries.
use hnsw_scheduling::{HnswConfig, HnswIndex, VectorIndex};
use std::hint::black_box;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args()
        .skip(1)
        .filter(|a| a != "--bench")
        .collect();
    if args.len() > 3 {
        return Err("usage: index_memory [N dimension seed]".into());
    }
    let n = args
        .first()
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(8192usize);
    let dimension = args
        .get(1)
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(64usize);
    let seed = args.get(2).map(|v| v.parse()).transpose()?.unwrap_or(42u64);
    let mut state = seed;
    let mut index = HnswIndex::new(dimension, HnswConfig::new(16, 64, 512, 6)?)?;
    for id in 0..n {
        let vector = (0..dimension)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / 16777216.) * 2. - 1.
            })
            .collect();
        index.upsert(id as u64, vector)?;
    }
    if index.len() != n || (0..n).any(|id| !index.contains(id as u64)) {
        return Err("constructed index membership mismatch".into());
    }
    println!("INDEX_BUILT,{n},{dimension},{seed},{}", index.len());
    black_box(&index);
    Ok(())
}
