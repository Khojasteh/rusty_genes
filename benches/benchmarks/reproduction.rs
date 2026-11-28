use super::fixtures::{
    DUPLICATES, DefaultEvaluation, OneMax, OneMaxEvolutionModel, evaluated_bits,
};
use criterion::{
    BatchSize, Bencher, BenchmarkGroup, BenchmarkId, Criterion, Throughput,
    measurement::Measurement,
};
use rusty_genes::*;
use std::hint::black_box;

pub(super) fn benchmark(c: &mut Criterion) {
    benchmark_generation_steps(
        c.benchmark_group("Generation steps (OneMax, 100 bits, 100 individuals)"),
        100,
        100,
    );
}

/// Measures the steps of a generation that the model and the algorithm provide by default, on
/// the OneMax problem: those of the standard genetic algorithm, the survival policies, and the
/// steps in which the adaptive and diversity-guided algorithms differ from it.
fn benchmark_generation_steps<M: Measurement>(
    mut group: BenchmarkGroup<'_, M>,
    genome_length: usize,
    population_size: usize,
) {
    let model = OneMaxEvolutionModel;
    let mut ga = GeneticAlgorithm::new(OneMaxEvolutionModel)
        .with_population_size(population_size)
        .unwrap();
    let mut rng = Rng::from_seed(0);
    let individuals = (0..population_size)
        .map(|_| OneMax::new_random(&genome_length, &mut rng))
        .collect::<Vec<_>>();
    let state = {
        let mut individuals = individuals.clone();
        ga.evaluate_initial(&mut individuals, &mut rng).unwrap();
        RunState::new(Population::new(individuals).unwrap())
    };
    let population = state.population();
    ga.prepare_generation(&state);

    group.throughput(Throughput::Elements(population_size as u64));

    group.bench_function("evaluate_initial", |b| {
        b.iter_batched_ref(
            || individuals.clone(),
            |individuals| ga.evaluate_initial(individuals, &mut rng).unwrap(),
            BatchSize::SmallInput,
        );
    });

    // One candidate per individual, bred sequentially on one thread.
    group.bench_function("breed", |b| {
        let mut rng = Rng::from_seed(0);
        let reproduction = ga.reproduction();
        let rates = ga.rates();
        let parents = reproduction.selector().sampler(population, 0);
        b.iter(|| {
            for _ in 0..population_size {
                black_box(
                    reproduction
                        .breed(&model, &*parents, rates, &mut rng)
                        .unwrap(),
                );
            }
        });
    });

    group.bench_function("generate_offspring", |b| {
        bench_generate_offspring(b, &ga, &state)
    });

    // Each policy chooses the next generation from the population and one candidate per
    // individual.
    let candidates = {
        let mut rng = Rng::from_seed(0);
        let reproduction = ga.reproduction();
        let parents = reproduction.selector().sampler(population, 0);
        (0..population_size)
            .map(|_| {
                reproduction
                    .breed(&model, &*parents, ga.rates(), &mut rng)
                    .unwrap()
            })
            .collect::<Vec<_>>()
    };
    let policies: [(&str, &dyn SurvivalPolicy<OneMax>); 3] = [
        ("FamilyCompetition", &FamilyCompetition),
        ("PlaceCompetition", &PlaceCompetition),
        ("Generational", &Generational),
    ];
    for (name, policy) in policies {
        group.bench_function(format!("select_survivors ({name})"), |b| {
            let mut rng = Rng::from_seed(0);
            b.iter_batched(
                || {
                    (
                        candidates.clone(),
                        Generation::new(population_size, Duplicates::Deny),
                    )
                },
                |(candidates, mut next)| {
                    policy.select_survivors(population, candidates, &mut next, &mut rng);
                    next
                },
                BatchSize::SmallInput,
            );
        });
    }

    let mut aga = AdaptiveGeneticAlgorithm::new(OneMaxEvolutionModel)
        .with_population_size(population_size)
        .unwrap();
    aga.prepare_generation(&state);

    group.bench_function("generate_offspring (AGA)", |b| {
        bench_generate_offspring(b, &aga, &state)
    });

    // The diversity of the population decides whether the algorithm exploits or explores. A low
    // threshold of 1.0 makes it explore any population.
    let dgga = |low_diversity: f64| {
        let default_high_diversity =
            DiversityGuidedGeneticAlgorithm::new(OneMaxEvolutionModel).high_diversity();
        let mut dgga = DiversityGuidedGeneticAlgorithm::new(OneMaxEvolutionModel)
            .with_population_size(population_size)
            .and_then(|dgga| {
                dgga.with_diversity_thresholds(
                    low_diversity,
                    default_high_diversity.max(low_diversity),
                )
            })
            .unwrap();
        dgga.prepare_generation(&state);
        dgga
    };
    let mut exploiting =
        dgga(DiversityGuidedGeneticAlgorithm::new(OneMaxEvolutionModel).low_diversity());
    let exploring = dgga(1.0);
    assert!(!exploiting.is_exploring() && exploring.is_exploring());

    group.bench_function("prepare_generation (DGGA)", |b| {
        b.iter(|| {
            exploiting.prepare_generation(black_box(&state));
            exploiting.is_exploring()
        });
    });

    group.bench_function("generate_offspring (DGGA exploiting)", |b| {
        bench_generate_offspring(b, &exploiting, &state)
    });

    group.bench_function("generate_offspring (DGGA exploring)", |b| {
        bench_generate_offspring(b, &exploring, &state)
    });
}

/// Measures breeding a full generation of the population of `state` by `algorithm`, in
/// parallel, and choosing it by the survival policy.
fn bench_generate_offspring<A: EvolutionAlgorithm, M: Measurement>(
    b: &mut Bencher<'_, M>,
    algorithm: &A,
    state: &RunState<IndividualOf<A>>,
) {
    let mut rng = Rng::from_seed(0);
    b.iter_batched_ref(
        || Generation::new(algorithm.population_size(), Duplicates::Deny),
        |offspring| {
            algorithm
                .generate_offspring(state, offspring, &mut rng)
                .unwrap()
        },
        BatchSize::SmallInput,
    );
}

const SURVIVAL: [(&str, &dyn SurvivalPolicy<OneMax>); 3] = [
    ("family", &FamilyCompetition),
    ("place", &PlaceCompetition),
    ("generational", &Generational),
];

pub(super) fn benchmark_lifecycle(c: &mut Criterion) {
    let mut group = c.benchmark_group("Breeding, survival, and state advancement");
    for (count, length) in [(1, 128), (32, 128), (256, 1024)] {
        let initial = evaluated_bits(count, length);
        let case = format!("{count}x{length}");
        let ga = GeneticAlgorithm::new(DefaultEvaluation)
            .with_population_size(count)
            .unwrap()
            .with_elitism_rate(0.25)
            .unwrap();
        let rates = ga.rates();
        let reproduction = ga.reproduction();
        group.throughput(Throughput::Elements(count as u64));
        for (rule, duplicates) in DUPLICATES {
            let population =
                Population::with_options(initial.clone(), Objective::Maximize, duplicates).unwrap();
            let state = RunState::new(population);
            let population = state.population();
            let sampler = reproduction.selector().sampler(population, 0);
            let id = format!("{rule}/{case}");
            group.bench_function(BenchmarkId::new("unevaluated breeding", &id), |b| {
                let mut rng = Rng::from_seed(42);
                b.iter(|| {
                    for _ in 0..count {
                        black_box(reproduction.breed_unevaluated(
                            &DefaultEvaluation,
                            &*sampler,
                            rates,
                            &mut rng,
                        ));
                    }
                });
            });
            group.bench_function(BenchmarkId::new("elites", &id), |b| {
                b.iter_batched_ref(
                    || population.next_generation(count),
                    |generation| {
                        ga.select_elites(population, generation);
                        black_box(&*generation);
                    },
                    BatchSize::SmallInput,
                );
            });
            let mut rng = Rng::from_seed(42);
            let candidates: Vec<_> = (0..count)
                .map(|i| {
                    // Ties and duplicate candidates are intentional; policy and identity costs
                    // should be visible even if the genetic operators tend to converge.
                    let parent = i % population.len();
                    Candidate::new(population[parent].clone(), parent, None)
                })
                .collect();
            for (name, survival) in SURVIVAL {
                group.bench_function(BenchmarkId::new(format!("survival/{name}"), &id), |b| {
                    b.iter_batched(
                        || (candidates.clone(), population.next_generation(count)),
                        |(candidates, mut next)| {
                            survival.select_survivors(population, candidates, &mut next, &mut rng);
                            next
                        },
                        BatchSize::SmallInput,
                    );
                });
            }
            group.bench_function(BenchmarkId::new("breed into", &id), |b| {
                b.iter_batched_ref(
                    || (population.next_generation(count), Rng::from_seed(42)),
                    |(next, rng)| {
                        reproduction
                            .breed_into(&DefaultEvaluation, &state, next, rates, rng)
                            .unwrap();
                        black_box(&*next);
                    },
                    BatchSize::SmallInput,
                );
            });
            group.bench_function(BenchmarkId::new("state advance", &id), |b| {
                b.iter_batched_ref(
                    || {
                        let population = Population::with_options(
                            initial.clone(),
                            Objective::Maximize,
                            duplicates,
                        )
                        .unwrap();
                        let mut next = population.next_generation(count);
                        for individual in initial.iter().cloned() {
                            next.insert(individual);
                        }
                        (RunState::new(population), next)
                    },
                    |(state, next)| {
                        state.advance(|p| p.advance(next)).unwrap();
                        black_box(&*state);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}
