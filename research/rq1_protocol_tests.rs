use crate::rq1_protocol::*;
#[test]
fn scan_axes_preserve_prefixes_and_query_domains() {
    let small = generate(8, 4, 42, Stream::Data);
    let larger = generate(16, 4, 42, Stream::Data);
    assert_eq!(small, larger[..8]);
    let wider = generate(8, 9, 42, Stream::Data);
    for (left, right) in small.iter().zip(wider) {
        assert_eq!(left, &right[..4]);
    }
    let calibration = generate(8, 4, 42, Stream::Calibration);
    let test = generate(8, 4, 42, Stream::Test);
    assert_ne!(small, calibration);
    assert_ne!(calibration, test);
    assert_eq!(generate(4, 4, 42, Stream::Test), test[..4]);
}
#[test]
fn calibration_selection_does_not_assume_monotonicity() {
    let curve = [(128, 0.96), (32, 0.90), (64, 0.95), (256, 0.94)];
    assert_eq!(select_ef(&curve, 0.95), Some(64));
    assert_eq!(select_ef(&curve, 0.99), None);
    assert_eq!(select_ef(&[], 0.95), None);
}
#[test]
fn heldout_quality_cannot_retroactively_select_a_configuration() {
    assert_eq!(
        QualityStatus::classify(None, 1., 0.99).as_str(),
        "calibration_unmet"
    );
    assert_eq!(
        QualityStatus::classify(Some(128), 0.98, 0.99).as_str(),
        "test_below_target"
    );
    assert_eq!(
        QualityStatus::classify(Some(128), 0.99, 0.99).as_str(),
        "qualified"
    );
}
