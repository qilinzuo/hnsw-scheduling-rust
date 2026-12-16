//! Shared experiment protocol, compiled into the benchmark and its unit tests.
#[derive(Clone, Copy)]
pub enum Stream {
    Data,
    Calibration,
    Test,
}

/// Counter-based coordinates keep row and dimension prefixes stable across N/d
/// scans. Separate domains keep calibration/test queries independent of N.
pub fn generate(n: usize, dimension: usize, seed: u64, stream: Stream) -> Vec<Vec<f32>> {
    let domain = match stream {
        Stream::Data => 0xd1b54a32d192ed03,
        Stream::Calibration => 0x94d049bb133111eb,
        Stream::Test => 0xbf58476d1ce4e5b9,
    };
    (0..n)
        .map(|row| {
            (0..dimension)
                .map(|axis| {
                    let mut value = seed
                        .wrapping_add(domain)
                        .wrapping_add((row as u64).wrapping_mul(0x9e3779b97f4a7c15))
                        .wrapping_add((axis as u64).wrapping_mul(0xd6e8feb86659fd93));
                    value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                    value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
                    value ^= value >> 31;
                    ((value >> 40) as f32 / 16777216.) * 2. - 1.
                })
                .collect()
        })
        .collect()
}

/// Select only from calibration quality, without assuming monotonic recall.
pub fn select_ef(curve: &[(usize, f64)], target: f64) -> Option<usize> {
    curve
        .iter()
        .filter(|(_, recall)| *recall >= target)
        .map(|(ef, _)| *ef)
        .min()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualityStatus {
    CalibrationUnmet,
    TestBelowTarget,
    Qualified,
}
impl QualityStatus {
    pub fn classify(selected: Option<usize>, test_recall: f64, target: f64) -> Self {
        if selected.is_none() {
            Self::CalibrationUnmet
        } else if test_recall < target {
            Self::TestBelowTarget
        } else {
            Self::Qualified
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CalibrationUnmet => "calibration_unmet",
            Self::TestBelowTarget => "test_below_target",
            Self::Qualified => "qualified",
        }
    }
}
