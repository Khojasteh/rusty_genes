use super::fixtures::{DUPLICATES, DefaultEvaluation, OneMax, OneMaxEvolutionModel, bits};
use criterion::{BatchSize, BenchmarkGroup, BenchmarkId, Criterion, measurement::Measurement};
use rusty_genes::*;
use std::hash::{Hash, Hasher};

pub(super) fn benchmark(c: &mut Criterion) {
    benchmark_evolution(c.benchmark_group("Evolution runs (OneMax)"), 100, 100, 20);
}

/// Measures complete runs of the evolutionary algorithms on the OneMax problem, from the same
/// random initial population, up to a generation limit or the model's goal.
fn benchmark_evolution<M: Measurement>(
    mut group: BenchmarkGroup<'_, M>,
    genome_length: usize,
    population_size: usize,
    generations: usize,
) {
    let mut initial_population = Vec::with_capacity(population_size);
    {
        let mut rng = Rng::from_seed(0);
        initial_population
            .extend((0..population_size).map(|_| OneMax::new_random(&genome_length, &mut rng)));
    }

    group.sample_size(20);

    group.bench_function("GA", |b| {
        let mut evolution = GeneticAlgorithm::new(OneMaxEvolutionModel)
            .with_population_size(population_size)
            .unwrap()
            .into_evolution()
            .with_seed(0)
            .with_generation_limit(generations);
        b.iter_batched(
            || initial_population.clone(),
            |individuals| evolution.evolve_population(individuals).unwrap(),
            BatchSize::SmallInput,
        );
    });

    group.bench_function("AGA", |b| {
        let mut evolution = AdaptiveGeneticAlgorithm::new(OneMaxEvolutionModel)
            .with_population_size(population_size)
            .unwrap()
            .into_evolution()
            .with_seed(0)
            .with_generation_limit(generations);
        b.iter_batched(
            || initial_population.clone(),
            |individuals| evolution.evolve_population(individuals).unwrap(),
            BatchSize::SmallInput,
        );
    });

    group.bench_function("DGGA", |b| {
        // The diversity of the run falls from about 0.5 while it exploits, so it switches to
        // exploring about halfway through.
        let mut evolution = DiversityGuidedGeneticAlgorithm::new(OneMaxEvolutionModel)
            .with_population_size(population_size)
            .unwrap()
            .with_diversity_thresholds(0.35, 0.4)
            .unwrap()
            .into_evolution()
            .with_seed(0)
            .with_generation_limit(generations);
        // Every run starts by exploiting, so a run that ends exploring has been through both.
        evolution
            .evolve_population(initial_population.clone())
            .unwrap();
        assert!(evolution.algorithm().is_exploring());
        b.iter_batched(
            || initial_population.clone(),
            |individuals| evolution.evolve_population(individuals).unwrap(),
            BatchSize::SmallInput,
        );
    });
}

fn fixed_run<A: EvolutionAlgorithm<Model = DefaultEvaluation>>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    name: &str,
    algorithm: A,
    initial: &[OneMax],
) {
    let mut evolution = algorithm
        .into_evolution()
        .with_seed(42)
        .with_generation_limit(10);
    group.bench_function(name, |b| {
        b.iter_batched(
            || initial.to_vec(),
            |individuals| {
                let outcome = evolution.evolve_population(individuals).unwrap();
                assert_eq!(outcome.state().generation(), 10);
                outcome
            },
            BatchSize::SmallInput,
        );
    });
}

pub(super) fn benchmark_fixed_runs(c: &mut Criterion) {
    let mut group = c.benchmark_group("Evolution runs (fixed generation limits)");
    group.sample_size(20);
    for (count, length) in [(32, 128), (256, 1024)] {
        let initial = bits(count, length);
        for (rule, duplicates) in DUPLICATES {
            let case = format!("{rule}/{count}x{length}");
            fixed_run(
                &mut group,
                &format!("GA/{case}"),
                GeneticAlgorithm::new(DefaultEvaluation)
                    .with_population_size(count)
                    .unwrap()
                    .with_duplicates(duplicates),
                &initial,
            );
            fixed_run(
                &mut group,
                &format!("AGA/{case}"),
                AdaptiveGeneticAlgorithm::new(DefaultEvaluation)
                    .with_population_size(count)
                    .unwrap()
                    .with_duplicates(duplicates),
                &initial,
            );
            fixed_run(
                &mut group,
                &format!("DGGA/{case}"),
                DiversityGuidedGeneticAlgorithm::new(DefaultEvaluation)
                    .with_population_size(count)
                    .unwrap()
                    .with_duplicates(duplicates),
                &initial,
            );
            // Include the model-aware factory and initial repair/evaluation/population formation.
            let mut evolution = GeneticAlgorithm::new(DefaultEvaluation)
                .with_population_size(count)
                .unwrap()
                .with_duplicates(duplicates)
                .into_evolution()
                .with_seed(42)
                .with_generation_limit(0);
            group.bench_function(format!("initialize/{case}"), |b| {
                b.iter(|| {
                    evolution
                        .run_with(|_, _, rng| Ok(OneMax::new_random(&length, rng)))
                        .unwrap()
                });
            });
            group.bench_function(format!("random initializer/{case}"), |b| {
                b.iter(|| evolution.run(&length).unwrap());
            });
            group.bench_function(format!("single seed initializer/{case}"), |b| {
                b.iter_batched(
                    || initial[0].clone(),
                    |individual| evolution.evolve_individual(individual).unwrap(),
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

#[derive(Debug, Clone, PartialEq)]
struct Point(Vec<f64>);

impl Hash for Point {
    fn hash<H: Hasher>(&self, hasher: &mut H) {
        hash_f64_slice(&self.0, hasher);
    }
}

// Full-run synthetic proxies for scheduling and bounded real-valued optimization. The
// models use the public composition API rather than benchmarking private implementation details.
pub(super) fn benchmark_heterogeneous_models(c: &mut Criterion) {
    let mut group = c.benchmark_group("Evolution and population setup (composed models)");
    group.sample_size(20);
    for (count, length) in [(32, 32), (256, 256)] {
        let case = format!("{count}x{length}");
        let model = GenomeModel::new(
            |genome: &Vec<usize>, _: &mut Rng| {
                Ok(genome
                    .windows(2)
                    .map(|pair| pair[0].abs_diff(pair[1]) as f64)
                    .sum())
            },
            |a: &Vec<usize>, b: &Vec<usize>, rng: &mut Rng| {
                PermutationCrossoverStrategy::Order.crossover(a, b, rng)
            },
            |genome: &mut Vec<usize>, rng: &mut Rng| swap_mutation(genome, rng),
        )
        .with_objective(Objective::Minimize);
        let mut evolution = GeneticAlgorithm::new(model)
            .with_population_size(count)
            .unwrap()
            .into_evolution()
            .with_seed(42)
            .with_generation_limit(10);
        group.bench_function(BenchmarkId::new("permutation", &case), |b| {
            b.iter(|| {
                evolution
                    .run_with(|_, _, rng| {
                        let mut genome: Vec<usize> = (0..length).collect();
                        rng.shuffle(&mut genome);
                        Ok(ScoredGenome::new(genome))
                    })
                    .unwrap()
            });
        });
        let bounds = Bounds::new(vec![-1.0..=1.0; length]).unwrap();
        let model = GenomeModel::new(
            |point: &Point, _: &mut Rng| Ok(point.0.iter().map(|x| x * x).sum()),
            |a: &Point, b: &Point, rng: &mut Rng| Point(uniform_crossover(&a.0, &b.0, rng)),
            |point: &mut Point, rng: &mut Rng| {
                uniform_reset_mutation(&mut point.0, &bounds, 0.1, rng)
            },
        )
        .with_objective(Objective::Minimize)
        .with_repair(|point: &mut Point, _: &mut Rng| {
            for value in &mut point.0 {
                *value = value.clamp(-1.0, 1.0);
            }
        });
        let mut evolution = GeneticAlgorithm::new(model)
            .with_population_size(count)
            .unwrap()
            .into_evolution()
            .with_seed(42)
            .with_generation_limit(10);
        group.bench_function(BenchmarkId::new("real with repair", &case), |b| {
            b.iter(|| {
                evolution
                    .run_with(|_, _, rng| {
                        Ok(ScoredGenome::new(Point(
                            (0..length).map(|_| 2.0 * rng.random_f64() - 1.0).collect(),
                        )))
                    })
                    .unwrap()
            });
        });
        let mut rng = Rng::from_seed(42);
        let individuals: Vec<_> = (0..count)
            .map(|_| {
                let mut point =
                    ScoredGenome::new(Point((0..length).map(|_| rng.random_f64()).collect()));
                let score = point.genome().0.iter().map(|x| x * x).sum();
                point.set_score(score);
                point
            })
            .collect();
        for (rule, duplicates) in DUPLICATES {
            group.bench_function(
                BenchmarkId::new(format!("real population/{rule}"), &case),
                |b| {
                    b.iter_batched(
                        || individuals.clone(),
                        |individuals| {
                            Population::with_options(individuals, Objective::Minimize, duplicates)
                                .unwrap()
                        },
                        BatchSize::SmallInput,
                    );
                },
            );
        }
    }
    group.finish();
}
