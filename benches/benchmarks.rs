#[path = "benchmarks/mod.rs"]
mod suite;

use criterion::{criterion_group, criterion_main};
use suite::benchmark;

criterion_group!(benches, benchmark);
criterion_main!(benches);
