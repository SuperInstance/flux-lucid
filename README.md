# flux-lucid

**Range checks, intent vectors and alignment heuristics for fleets of agents, plus re-exports of the constraint compiler and consensus crates.**

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)]()

## Why?

When agents in a fleet need to agree on what's true, they need three things: a way to express constraints with the right precision, a way to check alignment without a full consensus round, and a way to communicate intent so the receiver knows how seriously to take a message. flux-lucid gives you all three in one dependency.

Use this when you want to sort constraints by how much is at stake: steel-level precision for life-critical constraints, rubber-level for exploratory ones. The material values, tolerances and dream accuracies are chosen constants and small measured tables, not proofs.

## Install

```toml
[dependencies]
flux-lucid = "0.4"
```

## Quick Start

```rust
use flux_lucid::{Channel, IntentVector, intent, navigation};

// Encode intent
let mut sender = IntentVector::zero();
sender.set(Channel::Stakes, 0.9);
sender.set(Channel::Process, 0.8);

// Check alignment
let mut receiver = IntentVector::zero();
receiver.set(Channel::Stakes, 0.85);
receiver.set(Channel::Process, 0.7);
let report = intent::check_alignment(&sender, &receiver);
println!("{}", report); // ✓ SAFE

// Check draft
let draft = navigation::check_draft(&sender, 0.8, 0.0);
println!("{}", draft); // SAFE

// Select hydraulic fitting
let fitting = navigation::Fitting::from_stakes(0.9);
println!("{:?}", fitting); // DeepSeaSeal
```

## The Navigation Metaphors

This library implements five principles from nautical navigation:

1. **Splines in the Ether** — The 9 channels are anchor points. Intent between them is irreducible.
2. **Fair Curve First** — Sight intent first, find measurements second.
3. **Where the Rocks Aren't** — Negative knowledge is primary.
4. **Draft Determines Truth** — Same message, different safety per receiver.
5. **Speed Beats Truth** — Satisficing beats optimizing in real-time.

## Components

- `constraint-theory-llvm` — CDCL → LLVM IR → AVX-512
- `holonomy-consensus` — GL(9) zero-holonomy consensus

## Module Reference

### `beam_tolerance` — Physical Math for Intent Stiffness

Maps beam physics to intent alignment. Each channel has a "material stiffness" derived from stakes (C9):

```rust
use flux_lucid::beam_tolerance::{BeamMaterial, classify_precision, compute_tolerance, compute_draft};

// Steel (stakes > 0.75): E=200 GPa → tolerance ~0.05
let tol = compute_tolerance(0.9, 1.0);
assert!(tol < 0.1);

// Rubber (stakes < 0.1): E=0.01 GPa → tolerance ~1.0
let tol = compute_tolerance(0.05, 1.0);
assert!(tol > 0.5);

// Draft with squat effect (rushed messages)
let base_tol = compute_tolerance(0.5, 1.0);
let draft = compute_draft(base_tol, 0.8, 0.5);
```

Beam materials map to precision classes:

| Stakes | Material | Precision | Bits/Constraint |
|--------|----------|-----------|-----------------|
| > 0.75 | Steel | DUAL | 64 |
| 0.5–0.75 | Fiberglass | INT32 | 32 |
| 0.25–0.50 | Oak | INT16 | 16 |
| < 0.25 | Rubber/Cedar | INT8 | 8 |

### `soa_emitter` — Struct-of-Arrays Mixed-Precision Batch

Groups constraints by precision class. Results come back in input order and match a plain `f64` comparison; a NaN fails. When the numbers are not whole numbers of the narrow type, only their order is stored.

```rust
use flux_lucid::beam_tolerance::SoABatch;

let constraints = vec![
    (5.0, 0.0, 10.0, 0.1),    // INT8
    (500.0, 0.0, 1000.0, 0.6), // INT32
    (5000.0, 0.0, 10000.0, 0.9), // DUAL
];
let batch = SoABatch::from_constraints(&constraints);
let results = batch.check_all(); // Vec<bool>, in input order
let (actual_bits, baseline_bits) = batch.memory_stats();
```

### `intent_emitter` — Checks by precision class

```rust
use flux_lucid::intent_emitter::{check_with_precision, Precision};

assert!(check_with_precision(150, 0, 200, Precision::INT8));
```

The precision is a hint about storage. Values are never cut to fit it.

### `intent_compilation` — Classes from stakes

```rust
use flux_lucid::intent_compilation::{batch_check, Constraint};
use flux_lucid::{Channel, IntentVector};

let mut profile = IntentVector::zero();
profile.set(Channel::Stakes, 0.9);
let c = Constraint { value: 50, lower: 0, upper: 100 };
assert_eq!(batch_check(&[c], &[profile]).passed, 1);
```

### Dual path

DUAL-classified constraints are compared a second way (signed to unsigned conversion, or differences). Both ways read the same memory in the same process, and the compiler may merge them, so do not count on this to catch hardware faults.

## Related

- **[spectral-conservation](https://github.com/SuperInstance/spectral-conservation)** — Spectral invariant tracking (flux-lucid dependency)
- **[constraint-theory-core](https://github.com/cocapn/constraint-theory-core)** — Eisenstein integer precision (crates.io)
- **[dodecet-encoder](https://github.com/SuperInstance/dodecet-encoder)** — 12-bit perception encoding
- **[ASSEMBLY-GUIDE](https://github.com/SuperInstance/plato-training/blob/main/ASSEMBLY-GUIDE.md)** — Full ecosystem assembly guide

## Cargo Features

| Feature | Description |
|---------|-------------|
| `jit` | Turns on the `jit` feature of `constraint-theory-llvm` |
| `x86-64-emitter`, `fleet` | Reserved; they change nothing |

## Version history

| Version | Released | Changes |
|---|---|---|
| 0.4.0 | see crates.io | Exact checks in every precision class, NaN is never safe, licence MIT. See CHANGELOG.md |
| 0.3.0 | see crates.io | Previous release |

## License

MIT
