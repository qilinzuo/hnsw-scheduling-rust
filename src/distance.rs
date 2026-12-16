// Derived from rustv/src/distance.rs; FP32 arithmetic intentionally retained.
pub(crate) fn squared_l2(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right)
        .map(|(left, right)| {
            let diff = left - right;
            diff * diff
        })
        .sum()
}

// Research-only fixed-width kernels. zip computes the loop bound once;
// each independent accumulator still follows the original coordinate order.
#[inline]
pub(crate) fn squared_l2_pair(query: &[f32], a: &[f32], b: &[f32]) -> [f32; 2] {
    let (mut sa, mut sb) = (0f32, 0f32);
    for ((q, a), b) in query.iter().zip(a).zip(b) {
        let da = q - a;
        let db = q - b;
        sa += da * da;
        sb += db * db;
    }
    [sa, sb]
}

#[inline]
pub(crate) fn squared_l2_quad(
    query: &[f32],
    a: &[f32],
    b: &[f32],
    c: &[f32],
    d: &[f32],
) -> [f32; 4] {
    let (mut sa, mut sb, mut sc, mut sd) = (0f32, 0f32, 0f32, 0f32);
    for ((((q, a), b), c), d) in query.iter().zip(a).zip(b).zip(c).zip(d) {
        let da = q - a;
        let db = q - b;
        let dc = q - c;
        let dd = q - d;
        sa += da * da;
        sb += db * db;
        sc += dc * dc;
        sd += dd * dd;
    }
    [sa, sb, sc, sd]
}
