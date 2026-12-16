use hnsw_scheduling::{Error, FlatIndex, HnswConfig, HnswIndex, VectorIndex};

#[test]
fn validation_rejects_bad_vectors_before_mutating_existing_record() {
    let mut index = HnswIndex::new(2, HnswConfig::default()).unwrap();
    index.upsert(7, vec![1., 2.]).unwrap();
    let expected = index.search(&[1., 2.], 1).unwrap();
    for vector in [
        vec![1.],
        vec![f32::NAN, 2.],
        vec![1., f32::INFINITY],
        vec![],
    ] {
        assert!(index.upsert(7, vector).is_err());
        assert_eq!(index.search(&[1., 2.], 1).unwrap(), expected);
    }
    assert!(index.search(&[1.], 0).is_err());
    assert!(index.search(&[f32::NAN, 0.], 0).is_err());
    assert!(HnswIndex::new(0, HnswConfig::default()).is_err());
    assert!(
        HnswIndex::new(
            2,
            HnswConfig {
                ef_search: 0,
                ..HnswConfig::default()
            }
        )
        .is_err()
    );
    assert_eq!(
        FlatIndex::new(2).unwrap().search(&[], 0),
        Err(Error::EmptyVector)
    );
}

#[test]
fn empty_k_zero_duplicates_and_ties_follow_documented_semantics() {
    let mut hnsw = HnswIndex::new(2, HnswConfig::default()).unwrap();
    let mut flat = FlatIndex::new(2).unwrap();
    assert!(hnsw.search(&[0., 0.], 3).unwrap().is_empty());
    for (id, v) in [
        (9, vec![1., 0.]),
        (2, vec![-1., 0.]),
        (u64::MAX, vec![1., 0.]),
    ] {
        hnsw.upsert(id, v.clone()).unwrap();
        flat.upsert(id, v).unwrap();
    }
    assert!(hnsw.search(&[0., 0.], 0).unwrap().is_empty());
    assert_eq!(
        hnsw.search(&[0., 0.], 10).unwrap(),
        flat.search(&[0., 0.], 10).unwrap()
    );
    assert_eq!(
        hnsw.search(&[0., 0.], 10)
            .unwrap()
            .iter()
            .map(|r| r.id)
            .collect::<Vec<_>>(),
        vec![2, 9, u64::MAX]
    );
}

#[test]
fn independent_fixture_queries_match_flat_at_generous_width() {
    let points: Vec<(u64, Vec<f32>)> = include_str!("../fixtures/points.csv")
        .lines()
        .map(|line| {
            let mut c = line.split(',');
            (
                c.next().unwrap().parse().unwrap(),
                c.map(|x| x.parse().unwrap()).collect(),
            )
        })
        .collect();
    let queries: Vec<Vec<f32>> = include_str!("../fixtures/queries.csv")
        .lines()
        .map(|line| line.split(',').map(|x| x.parse().unwrap()).collect())
        .collect();
    let mut hnsw = HnswIndex::new(2, HnswConfig::new(8, 32, 32, 6).unwrap()).unwrap();
    let mut flat = FlatIndex::new(2).unwrap();
    for (id, vector) in points {
        hnsw.upsert(id, vector.clone()).unwrap();
        flat.upsert(id, vector).unwrap();
    }
    for query in queries {
        assert_eq!(
            hnsw.search(&query, 3).unwrap(),
            flat.search(&query, 3).unwrap()
        );
    }
}
