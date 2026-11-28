use super::fixtures::{Scored, shuffled_individuals};
use criterion::{
    BatchSize, BenchmarkGroup, BenchmarkId, Criterion, Throughput, measurement::Measurement,
};
use rusty_genes::*;
use std::hint::black_box;

pub(super) fn benchmark(c: &mut Criterion) {
    benchmark_selection_strategies(c.benchmark_group("Parent selection (100 individuals)"), 100);
    benchmark_selection_strategies(
        c.benchmark_group("Parent selection (1,000 individuals)"),
        1000,
    );
}

/// Measures the selection work of one generation: creating the sampler of a population and
/// selecting as many pairs of parents as the population has individuals, each pair as
/// `Reproduction::breed` selects it, with the second parent among the other individuals.
fn benchmark_selection_strategies<M: Measurement>(
    mut group: BenchmarkGroup<'_, M>,
    population_size: usize,
) {
    let population = Population::new(shuffled_individuals(population_size)).unwrap();
    let strategies = [
        ("Tournament", SelectionStrategy::Tournament(4)),
        ("RouletteWheel", SelectionStrategy::RouletteWheel),
        ("Boltzmann", SelectionStrategy::Boltzmann(1.0, 0.99)),
        ("Rank", SelectionStrategy::Rank),
        ("Linear", SelectionStrategy::Linear(1.5)),
        ("Elitist", SelectionStrategy::Elitist(0.5)),
    ];

    group.throughput(Throughput::Elements(population_size as u64));

    for (name, strategy) in strategies {
        group.bench_function(name, |b| {
            let mut rng = Rng::from_seed(0);
            let selector = strategy.create_selector::<Scored>().unwrap();
            b.iter(|| {
                let sampler = selector.sampler(&population, 0);
                for _ in 0..population_size {
                    let (first, _) = sampler.select(&mut rng);
                    black_box(sampler.select_other(&mut rng, first));
                }
            });
        });
    }
}

const SELECTORS: [(&str, SelectionStrategy); 6] = [
    ("tournament", SelectionStrategy::Tournament(4)),
    ("roulette", SelectionStrategy::RouletteWheel),
    ("boltzmann", SelectionStrategy::Boltzmann(1.0, 0.99)),
    ("rank", SelectionStrategy::Rank),
    ("linear", SelectionStrategy::Linear(1.5)),
    ("elitist", SelectionStrategy::Elitist(0.5)),
];

pub(super) fn benchmark_sampling_steps(c: &mut Criterion) {
    let mut group = c.benchmark_group("Parent selection setup and sampling");
    for count in [1, 32, 1024] {
        for shape in ["distinct", "tied", "dominant"] {
            let mut individuals = shuffled_individuals(count);
            for individual in &mut individuals {
                if shape == "tied" {
                    individual.score = 1.0;
                } else if shape == "dominant" {
                    individual.score = if individual.id == 0 { 1e20 } else { 0.0 };
                }
            }
            let population = Population::new(individuals).unwrap();
            for (name, strategy) in SELECTORS {
                let selector = strategy.create_selector::<Scored>().unwrap();
                let id = format!("{name}/{shape}/{count}");
                group.throughput(Throughput::Elements(count as u64));
                group.bench_function(BenchmarkId::new("setup", &id), |b| {
                    b.iter(|| selector.sampler(black_box(&population), 17));
                });
                group.throughput(Throughput::Elements(1));
                group.bench_function(BenchmarkId::new("first pair", &id), |b| {
                    b.iter_batched(
                        || (selector.sampler(&population, 17), Rng::from_seed(42)),
                        |(sampler, mut rng)| {
                            let (first, _) = sampler.select(&mut rng);
                            black_box(sampler.select_other(&mut rng, first));
                        },
                        BatchSize::SmallInput,
                    );
                });
                group.throughput(Throughput::Elements(count as u64));
                let sampler = selector.sampler(&population, 17);
                group.bench_function(BenchmarkId::new("pairs", &id), |b| {
                    let mut rng = Rng::from_seed(42);
                    b.iter(|| {
                        for _ in 0..count {
                            let (first, _) = sampler.select(&mut rng);
                            black_box(sampler.select_other(&mut rng, first));
                        }
                    });
                });
            }
        }
    }
    group.finish();
}
