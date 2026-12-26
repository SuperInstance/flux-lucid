use flux_lucid::beam_tolerance::{classify_precision, compute_tolerance, PrecisionClass, SoABatch};
use flux_lucid::head_direction::{consolidate_paths, FleetSnapshot, PositionedAgent};
use flux_lucid::intent_emitter::{check_with_precision, Precision};
use flux_lucid::soa_emitter::SoAConstraintBatch;
use flux_lucid::{dream, intent, Channel, IntentVector};

#[test]
fn every_batch_agrees_with_a_plain_f64_check_in_input_order() {
    let pool = [
        f64::NAN,
        -1e12,
        -200.0,
        -128.0,
        -0.5,
        0.0,
        0.2,
        0.5,
        0.8,
        10.0,
        100.0,
        100.4,
        127.0,
        128.0,
        40000.0,
        1e9,
        f64::INFINITY,
    ];
    let mut s = 11u64;
    let mut next = |m: usize| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        (s >> 33) as usize % m
    };
    for _ in 0..2000 {
        let cs: Vec<(f64, f64, f64, f64)> = (0..1 + next(6))
            .map(|_| {
                let stakes = [0.1, 0.4, 0.6, 0.9, f64::NAN][next(5)];
                (pool[next(17)], pool[next(17)], pool[next(17)], stakes)
            })
            .collect();
        let want: Vec<bool> = cs.iter().map(|&(v, l, h, _)| v >= l && v <= h).collect();
        assert_eq!(
            SoAConstraintBatch::from_constraints(&cs).check_all(),
            want,
            "{cs:?}"
        );
        assert_eq!(SoABatch::from_constraints(&cs).check_all(), want, "{cs:?}");
    }
}

#[test]
fn every_precision_gives_the_exact_answer() {
    let pool = [
        i32::MIN,
        -40000,
        -129,
        -1,
        0,
        100,
        127,
        300,
        40000,
        i32::MAX,
    ];
    for &v in &pool {
        for &l in &pool {
            for &h in &pool {
                for p in [
                    Precision::INT8,
                    Precision::INT16,
                    Precision::INT32,
                    Precision::DUAL,
                ] {
                    assert_eq!(check_with_precision(v, l, h, p), l <= v && v <= h);
                }
            }
        }
    }
}

#[test]
fn not_a_number_is_never_safe_or_loose() {
    let mut a = IntentVector::zero();
    let b = IntentVector::zero();
    a.set(Channel::Stakes, f64::NAN);
    assert!(!intent::check_alignment(&a, &b).is_safe);
    assert!(!intent::check_alignment(&b, &a).is_safe);
    a.dominant_channel();
    assert_eq!(classify_precision(f64::NAN, 1.0), PrecisionClass::DUAL);
    assert!(compute_tolerance(f64::NAN, 1.0) < 0.1);
    let f = dream::DreamFragment {
        content: "x".into(),
        coverage: f64::NAN,
        style: dream::DreamStyle::Literal,
        constraints_preserved: vec![],
        timestamp: 0.0,
    };
    assert_eq!(
        dream::reconstruct(&[f], &Default::default()).accuracy_estimate,
        0.0
    );
}

#[test]
fn a_bad_heading_nibble_does_not_panic() {
    let a = PositionedAgent::from_u64(15 << 28);
    assert!(a.heading.step() < 12);
    let snaps = [
        FleetSnapshot::new(vec![a], 0),
        FleetSnapshot::new(vec![a], 1),
    ];
    assert_eq!(consolidate_paths(&snaps, 2).len(), 1);
}
