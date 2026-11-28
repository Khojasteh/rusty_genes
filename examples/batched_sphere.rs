// Batched sphere searches for the point closest to the origin inside a bounded hypercube.
//
// By default each genome holds three real coordinates. The score is the sum of their squares, so
// smaller scores are better and the origin has the known minimum of zero.
//
// GenomeModel::batched builds the model from closures. Its evaluator scores the starting
// population and each generation of offspring in one call, as it would when sending a batch to a
// simulator: it reads the points in order and writes one score for each, so every score stays
// with its point. The algorithm allows duplicates, so the population keeps repeated points and a
// point can fill more than one slot.
//
// Crossover chooses coordinates from either parent. Mutation resamples coordinates within
// their bounds, and repair clamps coordinates before evaluation. By default the run stops after
// 1000 generations or 200 generations without improvement. It reports the best point found.
// Run it with:
//
//     cargo run --example batched_sphere
//     cargo run --example batched_sphere -- --dimensions 8 --generations 100

// Reading the command line and printing the result are not part of RustyGenes, so the examples
// share them in these modules.
#[path = "support/report.rs"]
mod report;
#[path = "support/search_options.rs"]
mod search_options;

use report::Report;
use rusty_genes::*;
use search_options::{ProblemOption, SearchOptions};
use std::{
    hash::{Hash, Hasher},
    num::NonZeroUsize,
    sync::atomic::{AtomicUsize, Ordering},
};

/// Runs a fixed-budget search and checks the scores, bounds, and batch count.
fn main() -> Result<(), EvolutionError> {
    // The values here are defaults; run the example with --help to list the options.
    let mut dimensions = NonZeroUsize::new(3).unwrap();
    let Some(search) = SearchOptions::new()
        .with_population_size(100)
        .with_generations(1000)
        .with_stagnation(200)
        .parse(&mut [ProblemOption::new(
            "--dimensions",
            "The number of dimensions in the search space",
            &mut dimensions,
        )])
    else {
        return Ok(());
    };

    // Every coordinate may range over [-5, 5], so the search space is a hypercube centered on the
    // origin, which is a cube for the default three dimensions.
    let bounds = Bounds::new(vec![-5.0..=5.0; dimensions.get()])?;
    // The number of batches scored during the run.
    let batches = AtomicUsize::new(0);

    // The closures borrow the bounds and the batch counter. The model never calls the evaluator
    // with an empty batch.
    let model = GenomeModel::batched(
        |points: Genomes<'_, Point>, squared_distances: &mut [f64], _rng: &mut Rng| {
            batches.fetch_add(1, Ordering::Relaxed);
            // A vectorized or simulator backend can replace this local sum of squares.
            for (point, squared_distance) in points.iter().zip(squared_distances) {
                *squared_distance = point.0.iter().map(|value| value * value).sum();
            }
            Ok(())
        },
        |first: &Point, second: &Point, rng: &mut Rng| {
            Point(uniform_crossover(&first.0, &second.0, rng))
        },
        |point: &mut Point, rng: &mut Rng| {
            // Resamples one coordinate on average.
            let probability = 1.0 / point.0.len() as f64;
            uniform_reset_mutation(&mut point.0, &bounds, probability, rng);
        },
    )
    .with_objective(Objective::Minimize)
    .with_repair(|point: &mut Point, _rng: &mut Rng| {
        // Clamps each coordinate to the same bounds used for initialization and mutation.
        for (value, range) in point.0.iter_mut().zip(bounds.iter()) {
            *value = value.clamp(*range.start(), *range.end());
        }
    });

    // Every offspring is mutated, and each mutation resamples one coordinate on average.
    // Duplicates::Allow keeps equal points as separate individuals instead of keeping only the
    // best copy of each.
    let mut evolution = GeneticAlgorithm::new(model)
        .with_population_size(search.population_size)?
        .with_mutation_rate(1.0)?
        .with_duplicates(Duplicates::Allow)
        .into_evolution()
        .with_seed(search.seed)
        .with_progress(|state| {
            let distance = state.fittest_so_far().score();
            report::progress(
                state,
                "smallest squared distance",
                format_args!("{distance:.8}"),
            );
        });

    // The run stops at the first limit it reaches: the number of generations, the number of
    // generations without improvement, or the time, if one is given. Time is checked between
    // generations, so a run can exceed its time limit.
    // The model has no goal, so the limits alone end the run.
    evolution.set_generation_limit(Some(search.generations));
    evolution.set_stagnation_limit(search.stagnation);
    evolution.set_time_limit(search.time);

    // The starting points sample every coordinate within the bounds.
    let outcome = evolution.run_with(|_, _, rng| {
        let mut coordinates = vec![0.0; bounds.len()];
        uniform_reset_mutation(&mut coordinates, &bounds, 1.0, rng);
        Ok(ScoredGenome::new(Point(coordinates)))
    })?;

    let best = outcome.state().fittest_so_far();
    let batches = batches.load(Ordering::Relaxed);
    // The best point has a valid squared distance and lies within the bounds. The starting
    // population is evaluated in one batch, and the offspring of each generation in another.
    assert!(best.score().is_finite() && best.score() >= 0.0);
    assert!(
        best.genome()
            .0
            .iter()
            .zip(bounds.iter())
            .all(|(value, range)| range.contains(value))
    );
    assert_eq!(batches, outcome.state().generation() + 1);
    let coordinates = best.genome().0.iter().map(|value| format!("{value:.6}"));
    Report::new()
        .section("Best point")
        .row("Coordinates", coordinates.collect::<Vec<_>>().join(", "))
        .row("Squared distance", format_args!("{:.8}", best.score()))
        .run(&outcome)
        .row(
            "Batches",
            format!("{batches}, including the initial population"),
        )
        .print();
    Ok(())
}

/// A candidate's coordinates. The cached score lives separately in `ScoredGenome`.
#[derive(Debug, Clone, PartialEq)]
struct Point(Vec<f64>);

impl Hash for Point {
    /// Hashes coordinates consistently with their floating-point equality.
    fn hash<H: Hasher>(&self, state: &mut H) {
        hash_f64_slice(&self.0, state);
    }
}
