use super::fixtures::{DUPLICATES, Scored, shuffled_individuals};
use criterion::{
    BatchSize, BenchmarkGroup, BenchmarkId, Criterion, Throughput, measurement::Measurement,
};
use rusty_genes::*;
use std::hint::black_box;

pub(super) fn benchmark(c: &mut Criterion) {
    benchmark_population(
        c.benchmark_group("Population construction and statistics (1,000 individuals)"),
        1000,
    );
}

/// Measures creating a population, which validates, sorts, and deduplicates the individuals, for
/// different shapes of the individuals' scores, and for individuals with a constant hash. Also
/// measures computing the statistics of a new population, which happens when they are first
/// requested.
fn benchmark_population<M: Measurement>(mut group: BenchmarkGroup<'_, M>, population_size: usize) {
    let distinct = shuffled_individuals(population_size);
    let equal_score = (0..population_size)
        .map(|id| Scored {
            id,
            score: 1.0,
            hashed: true,
        })
        .collect::<Vec<_>>();
    let duplicates = (0..population_size)
        .map(|i| Scored {
            id: i % 10,
            score: (i % 10) as f64,
            hashed: true,
        })
        .collect::<Vec<_>>();
    let constant_hash = distinct
        .iter()
        .map(|individual| Scored {
            hashed: false,
            ..individual.clone()
        })
        .collect::<Vec<_>>();

    group.throughput(Throughput::Elements(population_size as u64));

    for (name, individuals) in [
        ("Distinct score", &distinct),
        ("Equal score", &equal_score),
        ("Duplicates", &duplicates),
        ("Distinct score, constant hash", &constant_hash),
    ] {
        group.bench_function(name, |b| {
            b.iter_batched(
                || individuals.clone(),
                Population::new,
                BatchSize::SmallInput,
            );
        });
    }

    group.bench_function("Statistics", |b| {
        b.iter_batched_ref(
            || Population::new(distinct.clone()).unwrap(),
            |population| *population.stats(),
            BatchSize::SmallInput,
        );
    });
}

pub(super) fn benchmark_generation_storage(c: &mut Criterion) {
    let mut group = c.benchmark_group("Population and generation storage");
    for count in [32, 1024] {
        let distinct = shuffled_individuals(count);
        let repeated: Vec<_> = (0..count)
            .map(|i| distinct[i % (count / 4)].clone())
            .collect();
        let colliding: Vec<_> = distinct
            .iter()
            .map(|individual| Scored {
                hashed: false,
                ..individual.clone()
            })
            .collect();
        group.throughput(Throughput::Elements(count as u64));
        for (rule, duplicates) in DUPLICATES {
            for (shape, input) in [
                ("distinct", &distinct),
                ("repeated", &repeated),
                ("collision", &colliding),
            ] {
                let id = format!("{rule}/{shape}/{count}");
                let owner =
                    Population::with_options(distinct.clone(), Objective::Maximize, duplicates)
                        .unwrap();
                group.bench_function(BenchmarkId::new("normalize", &id), |b| {
                    b.iter_batched(
                        || input.clone(),
                        |items| {
                            Population::with_options(items, Objective::Maximize, duplicates)
                                .unwrap()
                        },
                        BatchSize::SmallInput,
                    );
                });
                group.bench_function(BenchmarkId::new("insert", &id), |b| {
                    b.iter_batched(
                        || (input.clone(), owner.next_generation(count)),
                        |(items, mut generation)| {
                            for individual in items {
                                black_box(generation.insert(individual));
                            }
                            generation
                        },
                        BatchSize::SmallInput,
                    );
                });
                let populated = || {
                    let mut generation = owner.next_generation(count);
                    for individual in input.iter().cloned() {
                        generation.insert(individual);
                    }
                    generation
                };
                let generation = populated();
                group.bench_function(BenchmarkId::new("contains", &id), |b| {
                    b.iter(|| {
                        for individual in input {
                            black_box(generation.contains(individual));
                        }
                    });
                });
                group.bench_function(BenchmarkId::new("clear and refill", &id), |b| {
                    let mut generation = populated();
                    b.iter(|| {
                        generation.clear();
                        for individual in input.iter().cloned() {
                            black_box(generation.insert(individual));
                        }
                        black_box(&generation);
                    });
                });
                group.bench_function(BenchmarkId::new("replace", &id), |b| {
                    b.iter_batched_ref(
                        || {
                            (
                                Population::with_options(
                                    distinct.clone(),
                                    Objective::Maximize,
                                    duplicates,
                                )
                                .unwrap(),
                                input.clone(),
                            )
                        },
                        |(population, individuals)| {
                            population.replace(individuals).unwrap();
                            black_box(&*population);
                        },
                        BatchSize::SmallInput,
                    );
                });
                group.bench_function(BenchmarkId::new("advance", &id), |b| {
                    b.iter_batched_ref(
                        || {
                            (
                                Population::with_options(
                                    distinct.clone(),
                                    Objective::Maximize,
                                    duplicates,
                                )
                                .unwrap(),
                                populated(),
                            )
                        },
                        |(population, generation)| {
                            population.advance(generation).unwrap();
                            black_box(&*population);
                        },
                        BatchSize::SmallInput,
                    );
                });
            }
        }
        let population = Population::new(distinct).unwrap();
        black_box(population.stats());
        group.throughput(Throughput::Elements(1));
        group.bench_function(BenchmarkId::new("cached statistics", count), |b| {
            b.iter(|| black_box(population.stats()));
        });
    }
    group.finish();
}
