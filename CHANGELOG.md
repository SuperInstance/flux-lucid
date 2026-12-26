# Changelog

## 0.4.0

- INT8 and INT16 checks no longer cut values to fit. The batch types give the same verdict as an `f64` comparison, in input order; NaN fails. Both batch structs have a new `order` field.
- DUAL checks no longer overflow at the ends of `i32`.
- A NaN or infinity makes an alignment not safe, and counts as the highest stakes.
- A heading nibble above 11 wraps instead of panicking.
- Missing values or bounds are failed checks, not skipped or a panic.
- A fleet is not reported healthy after a single sample or for an empty or non-finite matrix.
- Licence is MIT in `Cargo.toml` and README, matching the LICENSE file.
