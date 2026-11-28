use criterion::{
    BatchSize, BenchmarkGroup, BenchmarkId, Criterion, Throughput, measurement::Measurement,
};
use rusty_genes::*;
use std::hint::black_box;

/// Measures the crossover and mutation operators, one group per operator family.
pub(super) fn benchmark(c: &mut Criterion) {
    benchmark_permutation_crossover(
        c.benchmark_group("Permutation crossover (1,000 genes)"),
        1000,
    );
    benchmark_permutation_crossover(c.benchmark_group("Permutation crossover (100 genes)"), 100);
    benchmark_permutation_crossover_with_repetition(
        c.benchmark_group("Permutation crossover with repetition (100 genes, 10 copies each)"),
        100,
        10,
    );
    benchmark_positional_crossover(c.benchmark_group("Positional crossover"));
    benchmark_permutation_mutation(
        c.benchmark_group("Permutation mutation (1,000 genes)"),
        1000,
    );
    benchmark_binary_mutation(c.benchmark_group("Binary mutation"));
    benchmark_real_mutation(c.benchmark_group("Real mutation"));
    benchmark_categorical_mutation(c.benchmark_group("Categorical mutation"));
    benchmark_operator_helpers(
        c.benchmark_group("Crossover helpers and index sampling (1,000 genes)"),
        1000,
    );
}

fn benchmark_permutation_crossover<M: Measurement>(
    mut group: BenchmarkGroup<'_, M>,
    genome_length: usize,
) {
    let mut genome1 = Vec::from_iter(0..genome_length);
    let mut genome2 = Vec::from_iter(0..genome_length);
    {
        let mut rng = Rng::from_seed(0);
        rng.shuffle(&mut genome1);
        rng.shuffle(&mut genome2);
    }

    group.throughput(Throughput::Elements(genome_length as u64));

    group.bench_function("CommonPartition", |b| {
        let mut rng = Rng::from_seed(0);
        b.iter_batched(
            || (genome1.clone(), genome2.clone()),
            |(p1, p2)| PermutationCrossoverStrategy::CommonPartition.crossover(&p1, &p2, &mut rng),
            BatchSize::SmallInput,
        );
    });

    group.bench_function("Successor", |b| {
        let mut rng = Rng::from_seed(0);
        b.iter_batched(
            || (genome1.clone(), genome2.clone()),
            |(p1, p2)| PermutationCrossoverStrategy::Successor.crossover(&p1, &p2, &mut rng),
            BatchSize::SmallInput,
        );
    });

    group.bench_function("ERX", |b| {
        let mut rng = Rng::from_seed(0);
        b.iter_batched(
            || (genome1.clone(), genome2.clone()),
            |(p1, p2)| {
                PermutationCrossoverStrategy::EdgeRecombination.crossover(&p1, &p2, &mut rng)
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_function("PMX", |b| {
        let mut rng = Rng::from_seed(0);
        b.iter_batched(
            || (genome1.clone(), genome2.clone()),
            |(p1, p2)| PermutationCrossoverStrategy::PartiallyMapped.crossover(&p1, &p2, &mut rng),
            BatchSize::SmallInput,
        );
    });

    group.bench_function("OX", |b| {
        let mut rng = Rng::from_seed(0);
        b.iter_batched(
            || (genome1.clone(), genome2.clone()),
            |(p1, p2)| PermutationCrossoverStrategy::Order.crossover(&p1, &p2, &mut rng),
            BatchSize::SmallInput,
        );
    });

    group.bench_function("CX", |b| {
        let mut rng = Rng::from_seed(0);
        b.iter_batched(
            || (genome1.clone(), genome2.clone()),
            |(p1, p2)| PermutationCrossoverStrategy::Cycle.crossover(&p1, &p2, &mut rng),
            BatchSize::SmallInput,
        );
    });
}

/// Measures crossing over genomes that hold each of `gene_count` genes `copies` times, such as
/// schedules that list each job once per operation. The copies of each gene are numbered so
/// that the strategies for permutations apply.
fn benchmark_permutation_crossover_with_repetition<M: Measurement>(
    mut group: BenchmarkGroup<'_, M>,
    gene_count: usize,
    copies: usize,
) {
    let mut genome1 =
        Vec::from_iter((0..gene_count).flat_map(|gene| std::iter::repeat_n(gene, copies)));
    let mut genome2 = genome1.clone();
    {
        let mut rng = Rng::from_seed(0);
        rng.shuffle(&mut genome1);
        rng.shuffle(&mut genome2);
    }
    let strategies = [
        (
            "CommonPartition",
            PermutationCrossoverStrategy::CommonPartition,
        ),
        ("Successor", PermutationCrossoverStrategy::Successor),
        ("ERX", PermutationCrossoverStrategy::EdgeRecombination),
        ("PMX", PermutationCrossoverStrategy::PartiallyMapped),
        ("OX", PermutationCrossoverStrategy::Order),
        ("CX", PermutationCrossoverStrategy::Cycle),
    ];

    group.throughput(Throughput::Elements(genome1.len() as u64));

    for (name, strategy) in strategies {
        group.bench_function(name, |b| {
            let mut rng = Rng::from_seed(0);
            b.iter(|| {
                strategy.crossover_with_repetition(
                    black_box(&genome1),
                    black_box(&genome2),
                    &mut rng,
                )
            });
        });
    }
}

fn benchmark_permutation_mutation<M: Measurement>(
    mut group: BenchmarkGroup<'_, M>,
    genome_length: usize,
) {
    group.throughput(Throughput::Elements(genome_length as u64));

    group.bench_function("Swap", |b| {
        let mut rng = Rng::from_seed(0);
        let mut genome = Vec::from_iter(0..genome_length);
        b.iter(|| PermutationMutationStrategy::Swap.mutate(&mut genome, &mut rng));
        black_box(genome);
    });

    group.bench_function("Insertion", |b| {
        let mut rng = Rng::from_seed(0);
        let mut genome = Vec::from_iter(0..genome_length);
        b.iter(|| PermutationMutationStrategy::Insertion.mutate(&mut genome, &mut rng));
        black_box(genome);
    });

    group.bench_function("Inversion", |b| {
        let mut rng = Rng::from_seed(0);
        let mut genome = Vec::from_iter(0..genome_length);
        b.iter(|| PermutationMutationStrategy::Inversion.mutate(&mut genome, &mut rng));
        black_box(genome);
    });

    group.bench_function("Scramble", |b| {
        let mut rng = Rng::from_seed(0);
        let mut genome = Vec::from_iter(0..genome_length);
        b.iter(|| PermutationMutationStrategy::Scramble.mutate(&mut genome, &mut rng));
        black_box(genome);
    });
}

/// Measures the helpers that analyze or sample genomes for the operators.
fn benchmark_operator_helpers<M: Measurement>(
    mut group: BenchmarkGroup<'_, M>,
    genome_length: usize,
) {
    let mut genome1 = Vec::from_iter(0..genome_length);
    let mut genome2 = Vec::from_iter(0..genome_length);
    {
        let mut rng = Rng::from_seed(0);
        rng.shuffle(&mut genome1);
        rng.shuffle(&mut genome2);
    }

    group.throughput(Throughput::Elements(genome_length as u64));

    group.bench_function("common_neighbors", |b| {
        b.iter(|| common_neighbors(black_box(&genome1), black_box(&genome2)));
    });

    group.bench_function("common_partitions", |b| {
        b.iter(|| common_partitions(black_box(&genome1), black_box(&genome2)));
    });

    // The random helpers take constant time, so each iteration draws one value per gene.
    group.bench_function("random_pair", |b| {
        let mut rng = Rng::from_seed(0);
        b.iter(|| {
            for _ in 0..genome_length {
                black_box(random_pair(black_box(genome_length), &mut rng));
            }
        });
    });

    group.bench_function("random_range", |b| {
        let mut rng = Rng::from_seed(0);
        b.iter(|| {
            for _ in 0..genome_length {
                black_box(random_range(black_box(genome_length), &mut rng));
            }
        });
    });

    group.bench_function("bounded_random_range", |b| {
        let mut rng = Rng::from_seed(0);
        b.iter(|| {
            for _ in 0..genome_length {
                black_box(bounded_random_range(
                    black_box(genome_length),
                    2,
                    genome_length / 2,
                    &mut rng,
                ));
            }
        });
    });
}

/// Measures the positional crossovers on bit strings and real-valued vectors of several lengths.
fn benchmark_positional_crossover<M: Measurement>(mut group: BenchmarkGroup<'_, M>) {
    for length in [16, 128, 1024, 8192] {
        let mut rng = Rng::from_seed(42);
        let a: Vec<bool> = (0..length).map(|_| rng.random_bool(0.5)).collect();
        let b: Vec<bool> = (0..length).map(|_| rng.random_bool(0.5)).collect();
        let x: Vec<f64> = (0..length).map(|_| rng.random_f64()).collect();
        let y: Vec<f64> = (0..length).map(|_| rng.random_f64()).collect();
        group.throughput(Throughput::Elements(length as u64));
        for (name, strategy) in [
            ("single-point", PositionalCrossoverStrategy::SinglePoint),
            ("uniform", PositionalCrossoverStrategy::Uniform),
        ] {
            group.bench_function(
                BenchmarkId::new(format!("binary/{name}"), length),
                |bench| {
                    let mut rng = Rng::from_seed(43);
                    bench.iter(|| strategy.crossover(black_box(&a), black_box(&b), &mut rng));
                },
            );
            group.bench_function(BenchmarkId::new(format!("real/{name}"), length), |bench| {
                let mut rng = Rng::from_seed(43);
                bench.iter(|| strategy.crossover(black_box(&x), black_box(&y), &mut rng));
            });
        }
    }
    group.finish();
}

/// Measures the binary mutations: per-bit flips at several probabilities, and the operators
/// that change a fixed number of bits.
fn benchmark_binary_mutation<M: Measurement>(mut group: BenchmarkGroup<'_, M>) {
    for length in [16, 128, 1024, 8192] {
        let mut rng = Rng::from_seed(42);
        let balanced: Vec<bool> = (0..length).map(|_| rng.random_bool(0.5)).collect();
        let mut sparse = vec![false; length];
        sparse[length / 2] = true;
        group.throughput(Throughput::Elements(length as u64));
        for probability in [0.0, 0.01, 0.5, 1.0] {
            group.bench_function(
                BenchmarkId::new(format!("bit-flip/{probability}"), length),
                |bench| {
                    bench.iter_batched_ref(
                        || (balanced.clone(), Rng::from_seed(43)),
                        |(genome, rng)| {
                            bit_flip_mutation(black_box(genome.as_mut_slice()), probability, rng);
                            black_box(&*genome);
                        },
                        BatchSize::SmallInput,
                    );
                },
            );
        }
        group.bench_function(BenchmarkId::new("flip-one", length), |bench| {
            let mut genome = balanced.clone();
            let mut rng = Rng::from_seed(43);
            bench.iter(|| flip_one_bit_mutation(black_box(&mut genome), &mut rng));
        });
        for (name, count) in [("flip-k/four", 4), ("flip-k/half", length / 2)] {
            group.bench_function(BenchmarkId::new(name, length), |bench| {
                let mut genome = balanced.clone();
                let mut rng = Rng::from_seed(43);
                bench.iter(|| {
                    flip_k_bits_mutation(black_box(&mut genome), count, &mut rng);
                });
            });
        }
        for (name, original) in [
            ("exchange/balanced", &balanced),
            ("exchange/sparse", &sparse),
        ] {
            group.bench_function(BenchmarkId::new(name, length), |bench| {
                let mut genome = original.clone();
                let mut rng = Rng::from_seed(43);
                bench.iter(|| swap_opposite_bits_mutation(black_box(&mut genome), &mut rng));
            });
        }
    }
    group.finish();
}

/// Measures the real-valued mutations: uniform reset at several probabilities, and the local
/// mutations at their default probability and with every dimension selected.
fn benchmark_real_mutation<M: Measurement>(mut group: BenchmarkGroup<'_, M>) {
    type RealMutation = fn(&mut [f64], &Bounds, f64, f64, &mut Rng);

    for length in [16, 128, 1024, 8192] {
        let mut rng = Rng::from_seed(42);
        let values: Vec<f64> = (0..length).map(|_| 2.0 * rng.random_f64() - 1.0).collect();
        let bounds = Bounds::new(vec![-1.0..=1.0; length]).unwrap();
        group.throughput(Throughput::Elements(length as u64));
        for probability in [0.0, 0.01, 0.5, 1.0] {
            group.bench_function(
                BenchmarkId::new(format!("uniform-reset/{probability}"), length),
                |bench| {
                    bench.iter_batched_ref(
                        || (values.clone(), Rng::from_seed(43)),
                        |(genome, rng)| {
                            uniform_reset_mutation(
                                black_box(genome.as_mut_slice()),
                                &bounds,
                                probability,
                                rng,
                            );
                            black_box(&*genome);
                        },
                        BatchSize::SmallInput,
                    );
                },
            );
        }
        let operators = [
            (
                "uniform-perturbation",
                uniform_perturbation_mutation as RealMutation,
                0.1,
            ),
            ("polynomial", polynomial_mutation, 20.0),
            ("gaussian", gaussian_mutation, 0.1),
        ];
        for (name, mutate, parameter) in operators {
            for (rate, probability) in [("default", 1.0 / length as f64), ("all", 1.0)] {
                let id = BenchmarkId::new(format!("{name}/{rate}"), length);
                group.bench_function(id, |bench| {
                    let mut rng = Rng::from_seed(43);
                    bench.iter_batched_ref(
                        || values.clone(),
                        |genes| {
                            mutate(
                                black_box(genes.as_mut_slice()),
                                black_box(&bounds),
                                probability,
                                parameter,
                                &mut rng,
                            );
                            black_box(&*genes);
                        },
                        BatchSize::LargeInput,
                    );
                });
            }
        }
    }
    group.finish();
}

/// Measures the categorical mutations: duplication, and random reset at several probabilities
/// with a small and a large set of allowed values.
fn benchmark_categorical_mutation<M: Measurement>(mut group: BenchmarkGroup<'_, M>) {
    for length in [16, 128, 1024, 8192] {
        let mut rng = Rng::from_seed(42);
        let genome: Vec<u32> = (0..length).map(|_| rng.random_range(0..8) as u32).collect();
        group.throughput(Throughput::Elements(length as u64));
        group.bench_function(BenchmarkId::new("duplicate", length), |bench| {
            let mut genes = genome.clone();
            let mut rng = Rng::from_seed(43);
            bench.iter(|| duplicate_mutation(black_box(&mut genes), &mut rng));
        });
        for value_count in [8_u32, 1000] {
            let values: Vec<u32> = (0..value_count).collect();
            for (rate, probability) in [
                ("0", 0.0),
                ("default", 1.0 / length as f64),
                ("0.5", 0.5),
                ("1", 1.0),
            ] {
                let id =
                    BenchmarkId::new(format!("random-reset/{value_count}-values/{rate}"), length);
                group.bench_function(id, |bench| {
                    bench.iter_batched_ref(
                        || (genome.clone(), Rng::from_seed(43)),
                        |(genes, rng)| {
                            random_reset_mutation(
                                black_box(genes.as_mut_slice()),
                                black_box(&values),
                                probability,
                                rng,
                            );
                            black_box(&*genes);
                        },
                        BatchSize::SmallInput,
                    );
                });
            }
        }
    }
    group.finish();
}
