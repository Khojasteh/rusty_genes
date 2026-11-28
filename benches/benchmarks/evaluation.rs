use super::fixtures::{DefaultEvaluation, OneMax, SerialEvaluation, bits};
use criterion::{BatchSize, BenchmarkId, Criterion, Throughput};
use rusty_genes::*;
use std::hint::black_box;

pub(super) fn benchmark(c: &mut Criterion) {
    let mut group = c.benchmark_group("Candidate evaluation");
    for (count, length) in [(1, 64), (32, 64), (256, 64), (256, 1024), (2048, 1024)] {
        let input = bits(count, length);
        let case = format!("{count}x{length}");
        group.throughput(Throughput::Elements((count * length) as u64));
        for (name, model) in [
            (
                "default-parallel",
                &DefaultEvaluation as &dyn EvolutionModel<Individual = OneMax>,
            ),
            (
                "serial-batch",
                &SerialEvaluation as &dyn EvolutionModel<Individual = OneMax>,
            ),
        ] {
            group.bench_function(BenchmarkId::new(name, &case), |b| {
                b.iter_batched_ref(
                    || (input.clone(), Rng::from_seed(42)),
                    |(individuals, rng)| {
                        model
                            .evaluate_batch(Batch::new(black_box(individuals.as_mut_slice())), rng)
                            .unwrap();
                        black_box(&*individuals);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
        group.bench_function(BenchmarkId::new("scalar", &case), |b| {
            b.iter_batched_ref(
                || (input.clone(), Rng::from_seed(42)),
                |(individuals, rng)| {
                    for individual in individuals.iter_mut() {
                        DefaultEvaluation.evaluate(individual, rng).unwrap();
                    }
                    black_box(&*individuals);
                },
                BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}
