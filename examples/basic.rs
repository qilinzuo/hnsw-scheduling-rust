use hnsw_scheduling::{HnswConfig, HnswIndex, VectorIndex};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut index = HnswIndex::new(2, HnswConfig::default())?;
    for id in 0..128 {
        index.upsert(id, vec![id as f32, id as f32])?;
    }
    for hit in index.search(&[42.1, 42.1], 3)? {
        println!(
            "id={} score={} squared_l2={}",
            hit.id, hit.score, -hit.score
        );
    }
    Ok(())
}
