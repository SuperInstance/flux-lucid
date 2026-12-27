# flux-lucid

Nine-channel intent vectors, alignment and draft heuristics, and
stakes-sorted range checks for fleets of agents, plus re-exports of the
constraint-compiler (`constraint-theory-llvm` as `llvm`) and consensus
(`holonomy-consensus` as `consensus`) crates. The heuristics are chosen
constants and small tables, not proofs; the range checks are exact.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue)]()

## Why it exists

Agents that must act on each other's messages need three cheap things: a
compact statement of intent, a way to check whether two intents align
without a consensus round, and a way to sort constraints by how much is
at stake so precision is spent where failure costs most. This crate
bundles those three, in one dependency, for the PLATO/FLUX fleet.

Negative space: it is not a consensus protocol (that is the re-exported
`holonomy-consensus`), not a constraint compiler (the re-exported
`constraint-theory-llvm`), not a safety case, and not a learned model.
The material values, tolerances, fitting thresholds, and dream
accuracies are chosen constants and small measured tables from fleet
experiments; nothing here proves that a "SAFE" alignment report makes an
action safe. The navigation metaphors in the source (splines, draft,
fittings) are naming devices for the formulas below — the formulas are
the deliverable, the metaphors are not evidence.

## Theory

An `IntentVector` is nine salience values in `[0, 1]`, one per `Channel`
(Boundary, Pattern, Process, Knowledge, Social, DeepStructure,
Instrument, Paradigm, Stakes), plus a per-channel tolerance (default
0.5). `set` clamps into `[0, 1]`; `set_tolerance` floors at 0.001.
Direct field writes bypass both, and several functions below then see
out-of-range or non-finite values — they are written to fail safe
(warn / `NaN` / unsafe) rather than panic, as enumerated per function.

- **Cosine similarity** is the ordinary cosine over the nine values,
  with the convention that a zero vector has similarity 0 to everything
  (including itself). It is scale-invariant: doubling every channel
  changes nothing, which is why alignment also checks per-channel
  distance.
- **Euclidean distance** is the ordinary L2 distance over the nine
  values.
- **Draft** is `min(mean(values[i] / max(tolerance[i], 0.001)), 2) / 10`,
  in `[0, 0.2]` for in-range inputs, and `NaN` if any value or tolerance
  is non-finite. Higher draft means more shared context demanded.
- **Alignment** (`intent::check_alignment`) is safe iff (a) no channel's
  sender–receiver distance exceeds the sender's tolerance + 0.1, (b)
  both vectors are finite, and (c) the draft margin
  `(1 − receiver.draft()) − sender.draft()` is positive. Cosine and
  distance are reported but do not gate safety.
- **Stakes → precision.** `beam_tolerance::classify_precision` and the
  material table sort constraints into INT8/INT16/INT32/DUAL (64-bit)
  classes by stakes. The class is a storage hint: checks are exact in
  every class, values are never truncated to fit, and a `NaN` value
  fails its check. DUAL-classified constraints are compared a second
  way (signed-to-unsigned conversion, or differences); both ways read
  the same memory in the same process and the compiler may merge them,
  so do not count on this to catch hardware faults.

## Worked example

Sender stakes 0.9 / process 0.8; receiver stakes 0.85 / process 0.7;
all other channels 0, tolerances default 0.5. Then cosine ≈ 0.999289,
Euclidean distance = √(0.05² + 0.1²) ≈ 0.111803, sender draft =
((0.9 + 0.8)/0.5 / 9)/10 ≈ 0.037778, no channel exceeds tolerance + 0.1,
and the draft margin is positive: safe. Asserted in the doctest:

```rust
use flux_lucid::{Channel, IntentVector, intent, navigation};

let mut sender = IntentVector::zero();
sender.set(Channel::Stakes, 0.9);
sender.set(Channel::Process, 0.8);

let mut receiver = IntentVector::zero();
receiver.set(Channel::Stakes, 0.85);
receiver.set(Channel::Process, 0.7);

let report = intent::check_alignment(&sender, &receiver);
assert!(report.is_safe);
assert!((report.cosine_similarity - 0.999289).abs() < 1e-6);
assert!((report.euclidean_distance - 0.111803).abs() < 1e-6);
assert!((sender.draft() - 0.037778).abs() < 1e-6);

// Draft check against a receiver capacity, with a speed factor:
let draft = navigation::check_draft(&sender, 0.8, 0.0);
assert!(draft.is_safe);

// Stakes select a fitting class (thresholds 0.25 / 0.5 / 0.75):
assert_eq!(format!("{:?}", navigation::Fitting::from_stakes(0.9)), "DeepSeaSeal");
```

## API guide

Install:

```toml
[dependencies]
flux-lucid = "0.4.1"
```

Modules: `intent` (heuristic keyword encoder `encode_intent` — a
placeholder for a model-based encoder, labelled as such in its rustdoc —
and `check_alignment`), `navigation` (`Fitting`, `check_draft`,
`tolerance_stack` = √(Σεᵢ²)), `beam_tolerance` (materials, tolerance and
precision classification, `SoABatch` batch range checks grouped by
precision class, results in input order), `soa_emitter`,
`intent_emitter` (`check_with_precision`), `intent_compilation`
(`batch_check` over `Constraint { value, lower, upper }` against intent
profiles), `dream` (reconstruction-accuracy tables from fleet
experiments), `head_direction` (12 discrete orientations, 30° apart),
`simulation_first` (predict-then-confirm alignment with a Lamport
clock), and `spectral` (re-export of `spectral-conservation` with a
fleet health report). Re-exports: `llvm`, `consensus`.

Batch checks, as doctested:

```rust
use flux_lucid::beam_tolerance::SoABatch;

let constraints = vec![
    (5.0, 0.0, 10.0, 0.1),    // value, lower, upper, stakes
    (500.0, 0.0, 1000.0, 0.6),
    (5000.0, 0.0, 10000.0, 0.9),
];
let batch = SoABatch::from_constraints(&constraints);
assert_eq!(batch.check_all(), vec![true, true, true]); // input order
let (actual_bits, baseline_bits) = batch.memory_stats();
// (8 + 32 + 64) * 3 vs an all-INT32 baseline of 3 * 32 * 3: a batch
// containing DUAL constraints can exceed the baseline.
assert_eq!((actual_bits, baseline_bits), (312, 288));
```

```rust
use flux_lucid::intent_emitter::{check_with_precision, Precision};
assert!(check_with_precision(150, 0, 200, Precision::INT8));
```

```rust
use flux_lucid::intent_compilation::{batch_check, Constraint};
use flux_lucid::{Channel, IntentVector};

let mut profile = IntentVector::zero();
profile.set(Channel::Stakes, 0.9);
let c = Constraint { value: 50, lower: 0, upper: 100 };
assert_eq!(batch_check(&[c], &[profile]).passed, 1);
```

Cargo features: `jit` forwards to `constraint-theory-llvm/jit`;
`x86-64-emitter` and `fleet` are reserved and change nothing. Failure
modes: no `Result`s in the heuristic surface; non-finite input makes
alignment unsafe with a warning, draft `NaN`, and range checks false.
`IntentVector::set` with `NaN` stores `NaN` (clamping does not remove
it), after which the fail-safe paths above apply.

## Limitations

- Heuristic constants (tolerances, fitting thresholds, material
  stiffnesses, dream accuracies) are unvalidated outside the fleet
  experiments they came from. Treat "SAFE" as "no heuristic objected".
- `encode_intent` is keyword matching, not understanding.
- Alignment safety does not include cosine similarity; two vectors can
  be safe with low cosine if tolerances are wide, and unsafe with
  cosine 1 if draft margin is non-positive.
- The dual-path check is not hardware fault tolerance (above).
- Heavy dependency tree for a heuristic crate: `nalgebra`, `serde`, and
  the two re-exported crates are always compiled.
- No `no_std`; edition 2021.

## Not this? Look next

- Need the constraint tree type rather than checks? See
  [flux-ast](https://crates.io/crates/flux-ast) — a data definition with
  no evaluator; it does not feed this crate's batch checks.
- Need actual consensus or constraint compilation? Use
  `holonomy-consensus` / `constraint-theory-llvm` directly instead of
  through the re-exports, so their versions are yours to pin.
- Need deployment tiering from belief scores? See
  [plato-deploy-policy](https://crates.io/crates/plato-deploy-policy).

## Goes with

Recipe: `encode_intent` or hand-set channels → `IntentVector` →
`check_alignment` before acting on a peer's message; stakes channel →
`classify_precision`/`SoABatch` for the constraints that message
carries; `simulation_first` to file a prediction before negotiating.
Shared types are `IntentVector`/`Channel` (serde-serializable) and the
`(value, lower, upper, stakes)` `f64` tuple for batch checks.

## Help improve / expand

- Gate alignment on cosine as well, or document in rustdoc why it does
  not gate; pin a wide-tolerance/low-cosine case in a test either way.
- Make `set` reject or sanitise `NaN`, with a test; today it stores it
  and relies on downstream fail-safes.
- Feature-gate the `llvm`/`consensus` re-exports so heuristic-only
  users skip the heavy tree; done when a default-features-off build
  passes `cargo test`.

## References

- Taube, J. S., "The head direction signal: origins and sensory-motor
  integration", *Annual Review of Neuroscience* 30, 2007 — basis of the
  `head_direction` module's framing.
- Fleet experiment tables in `dream.rs` are the crate's own measured
  constants; they are reported there with their coverage conditions and
  are not externally replicated.

## License

MIT
