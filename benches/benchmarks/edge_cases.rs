use super::fixtures::{OneMax, OneMaxEvolutionModel, bits, evaluated_bits};
use criterion::{BatchSize, BenchmarkId, Criterion, Throughput};
use rusty_genes::*;
use std::{
    hash::{Hash, Hasher},
    hint::black_box,
};

// Many independent collision groups exercise HashIndex differently from a single
// constant hash. Identity remains distinct even when two hashes collide.
#[derive(Debug, Clone, PartialEq)]
struct CollisionIndividual(usize);

impl Hash for CollisionIndividual {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.0 / 4).hash(state);
    }
}

impl Individual for CollisionIndividual {
    fn score(&self) -> f64 {
        self.0 as f64
    }
}

struct FailingEvaluation;
impl EvolutionModel for FailingEvaluation {
    type Individual = OneMax;

    fn crossover(&self, a: &OneMax, b: &OneMax, rng: &mut Rng) -> OneMax {
        OneMaxEvolutionModel.crossover(a, b, rng)
    }

    fn mutate(&self, individual: &mut OneMax, rng: &mut Rng) {
        OneMaxEvolutionModel.mutate(individual, rng);
    }

    fn evaluate(&self, individual: &mut OneMax, rng: &mut Rng) -> Result<(), EvolutionError> {
        OneMaxEvolutionModel.evaluate(individual, rng)?;
        if individual.genome()[0] {
            Err(EvolutionError::evaluation("synthetic evaluator failure"))
        } else {
            Ok(())
        }
    }
}

pub(super) fn benchmark(c: &mut Criterion) {
    let mut group = c.benchmark_group("Operator and pipeline edge cases");
    for count in [32, 1024, 4096] {
        let items: Vec<_> = (0..count).map(CollisionIndividual).collect();
        group.throughput(Throughput::Elements(count as u64));
        group.bench_function(
            BenchmarkId::new("independent hash collisions/normalize", count),
            |b| {
                b.iter_batched(
                    || items.clone(),
                    |individuals| Population::new(individuals).unwrap(),
                    BatchSize::SmallInput,
                );
            },
        );
        group.bench_function(
            BenchmarkId::new("independent hash collisions/insert", count),
            |b| {
                let mut generation = Generation::new(count, Duplicates::Deny);
                b.iter(|| {
                    generation.clear();
                    for individual in items.iter().cloned() {
                        black_box(generation.insert(individual));
                    }
                    black_box(&generation);
                });
            },
        );
        let mut generation = Generation::new(count, Duplicates::Deny);
        for individual in items.iter().cloned() {
            generation.insert(individual);
        }
        group.bench_function(
            BenchmarkId::new("independent hash collisions/contains", count),
            |b| {
                b.iter(|| {
                    for individual in &items {
                        black_box(generation.contains(individual));
                    }
                });
            },
        );
    }
    for length in [128, 4096] {
        let rejected = OneMax::new_random(&length, &mut Rng::from_seed(42));
        let accepted = evaluated_bits(1, length).pop().unwrap();
        let mut full = Generation::new(1, Duplicates::Deny);
        assert!(full.insert(accepted.clone()));
        let mut empty = Generation::new(1, Duplicates::Deny);
        group.throughput(Throughput::Elements(1));
        group.bench_function(BenchmarkId::new("reject full", length), |b| {
            b.iter_batched(
                || accepted.clone(),
                |individual| black_box(full.insert(individual)),
                BatchSize::SmallInput,
            );
        });
        group.bench_function(BenchmarkId::new("reject invalid", length), |b| {
            b.iter_batched(
                || rejected.clone(),
                |individual| black_box(empty.insert(individual)),
                BatchSize::SmallInput,
            );
        });
    }
    for count in [32, 1024] {
        let mut input = bits(count, 128);
        // Guarantee both successes and failures independently of the random fixture.
        input[0] = OneMax::from(vec![false; 128]);
        input[1] = OneMax::from(vec![true; 128]);
        group.throughput(Throughput::Elements(count as u64));
        group.bench_function(BenchmarkId::new("fallible batch", count), |b| {
            b.iter_batched_ref(
                || (input.clone(), Rng::from_seed(42)),
                |(individuals, rng)| {
                    black_box(
                        FailingEvaluation
                            .evaluate_batch(Batch::new(individuals), rng)
                            .unwrap_err(),
                    );
                    black_box(&*individuals);
                },
                BatchSize::SmallInput,
            );
        });
    }
    for length in [32, 1024] {
        let a: Vec<_> = (0..length).collect();
        let mut b = a.clone();
        Rng::from_seed(42).shuffle(&mut b);
        group.throughput(Throughput::Elements(length as u64));
        for (name, segment) in [
            ("empty", 0..0),
            ("one gene", 0..1),
            ("half", 0..length / 2),
            ("full", 0..length),
        ] {
            group.bench_function(BenchmarkId::new(format!("PMX/{name}"), length), |bench| {
                bench.iter(|| {
                    partially_mapped_crossover(black_box(&a), black_box(&b), segment.clone())
                });
            });
        }
        for (name, parent) in [("identical", &a), ("shuffled", &b)] {
            group.bench_function(
                BenchmarkId::new(format!("common neighbors/{name}"), length),
                |bench| {
                    bench.iter(|| common_neighbors(black_box(&a), black_box(parent)));
                },
            );
            group.bench_function(
                BenchmarkId::new(format!("common partitions/{name}"), length),
                |bench| {
                    bench.iter(|| common_partitions(black_box(&a), black_box(parent)));
                },
            );
        }
    }
    group.finish();
}
