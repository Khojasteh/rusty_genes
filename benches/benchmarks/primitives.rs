use criterion::{BenchmarkId, Criterion, Throughput};
use rusty_genes::*;
use std::{collections::hash_map::DefaultHasher, hash::Hasher, hint::black_box};

pub(super) fn benchmark_statistics(c: &mut Criterion) {
    c.bench_function("Statistics from iterator (1,000,000 samples)", |b| {
        b.iter(|| Stats::from_iter((0..1000000).map(|i| i as f64)))
    });

    c.bench_function("Incremental statistics (1,000,000 samples)", |b| {
        b.iter(|| {
            let mut stats = Stats::default();
            for i in 0..1000000 {
                stats.record(black_box(i as f64));
            }
            stats
        })
    });
}

pub(super) fn benchmark(c: &mut Criterion) {
    let mut group = c.benchmark_group("RNG, hashing, and diversity");
    const DRAWS: usize = 1024;
    group.throughput(Throughput::Elements(DRAWS as u64));
    group.bench_function("rng next_u64", |b| {
        let mut rng = Rng::from_seed(42);
        b.iter(|| {
            for _ in 0..DRAWS {
                black_box(rng.next_u64());
            }
        });
    });
    group.bench_function("rng random_f64", |b| {
        let mut rng = Rng::from_seed(42);
        b.iter(|| {
            for _ in 0..DRAWS {
                black_box(rng.random_f64());
            }
        });
    });
    group.bench_function("rng random_bool", |b| {
        let mut rng = Rng::from_seed(42);
        b.iter(|| {
            for _ in 0..DRAWS {
                black_box(rng.random_bool(black_box(0.25)));
            }
        });
    });
    group.bench_function("rng random_range", |b| {
        let mut rng = Rng::from_seed(42);
        b.iter(|| {
            for _ in 0..DRAWS {
                black_box(rng.random_range(0..black_box(1000)));
            }
        });
    });
    group.bench_function("rng split and stream initialization", |b| {
        let mut rng = Rng::from_seed(42);
        b.iter(|| {
            let streams = rng.split();
            for i in 0..DRAWS {
                black_box(streams.rng(i as u64).next_u64());
            }
        });
    });
    for length in [32, 1024, 8192] {
        let mut rng = Rng::from_seed(42);
        let values: Vec<_> = (0..length).map(|_| rng.random_f64()).collect();
        group.throughput(Throughput::Elements(length as u64));
        group.bench_function(BenchmarkId::new("hash f64 slice", length), |b| {
            b.iter(|| {
                let mut hasher = DefaultHasher::new();
                hash_f64_slice(black_box(&values), &mut hasher);
                hasher.finish()
            });
        });
        group.bench_function(BenchmarkId::new("shuffle", length), |b| {
            let mut rng = Rng::from_seed(43);
            let mut values = values.clone();
            b.iter(|| {
                rng.shuffle(black_box(values.as_mut_slice()));
                black_box(&values);
            });
        });
    }
    for (count, length) in [(32, 16), (256, 128), (1024, 1024)] {
        let mut rng = Rng::from_seed(42);
        let points: Vec<Vec<f64>> = (0..count)
            .map(|_| (0..length).map(|_| rng.random_f64()).collect())
            .collect();
        group.throughput(Throughput::Elements((count * length) as u64));
        group.bench_function(
            BenchmarkId::new("diversity", format!("{count}x{length}")),
            |b| {
                b.iter(|| {
                    distance_to_average_point(
                        black_box(&points).iter().map(|point| point.iter().copied()),
                        (length as f64).sqrt(),
                    )
                });
            },
        );
    }
    group.finish();
}
