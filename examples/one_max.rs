// OneMax: learning a genetic algorithm by evolving a string of bits towards all ones.
//
// A candidate solution is an individual, and its bit string is its genome. The score counts
// the ones: higher is better, and a string of n bits has the known optimum n. A population is a
// collection of these candidates that the algorithm replaces generation by generation.
//
// The individual defines how to create a random bit string; the model defines how to combine,
// change, and score bit strings. The standard genetic algorithm chooses parents by tournaments
// of three: draw three candidates and take the best.
// Crossover joins parts of two parents. Mutation can flip each bit independently, so it can
// introduce ones that neither parent has. The rates for invoking each operator stay fixed.
//
// Evolution starts with random bit strings, evaluates them, and breeds new generations. The
// model supplies the optimum as a goal; by default, a limit of 1000 generations or 200
// generations without improvement, and an optional time limit, also stop unsuccessful searches.
// The returned solution is the best found across all generations. Run it with:
//
//     cargo run --example one_max
//
// Try a larger problem once you have followed the default run:
//
//     cargo run --release --example one_max -- --bits 10000 --population 500

// Reading the command line and printing the result are not part of RustyGenes, so the examples
// share them in these modules.
#[path = "support/report.rs"]
mod report;
#[path = "support/search_options.rs"]
mod search_options;

use report::Report;
use rusty_genes::*;
use search_options::{ProblemOption, SearchOptions};
use std::hash::{Hash, Hasher};

/// Configures the search, evolves random bit strings, and reports the best score found.
fn main() -> Result<(), EvolutionError> {
    // The values here are defaults; run the example with --help to list the options.
    let mut genome_length = 100;
    let Some(search) = SearchOptions::new()
        .with_population_size(100)
        .with_generations(1000)
        .with_stagnation(200)
        .parse(&mut [ProblemOption::new(
            "--bits",
            "The length of the genome",
            &mut genome_length,
        )])
    else {
        return Ok(());
    };

    // The population explores many solutions at once. The defaults use tournament selection
    // (pick the best of three random candidates), 80% crossover, and 10% mutation. These
    // probabilities apply to a whole candidate, not to each bit; the model defines the changes.
    // Generation zero is the random, evaluated starting population. The progress callback
    // observes it and each later generation before the limits below decide whether another
    // generation is bred.
    let mut evolution = GeneticAlgorithm::new(OneMaxEvolutionModel)
        .with_population_size(search.population_size)?
        .into_evolution()
        .with_seed(search.seed)
        .with_progress(|state| {
            report::progress(state, "most ones", state.fittest_so_far().score());
        });

    // The run stops at the first limit it reaches: the number of generations, the number of
    // generations without improvement, or the time, if one is given. Time is checked between
    // generations, so a run can exceed its time limit.
    // The model's all-ones goal can stop the search sooner, before the callback sees that
    // generation.
    evolution.set_generation_limit(Some(search.generations));
    evolution.set_stagnation_limit(search.stagnation);
    evolution.set_time_limit(search.time);

    let outcome = evolution.run(&genome_length)?;

    // The outcome keeps the best solution from the entire run, even if a later generation
    // loses it. Compare its count of ones with the known optimum, the genome length.
    let best = outcome.state().fittest_so_far();
    Report::new()
        .section("Best bit string")
        .row("Ones", format!("{} of {genome_length}", best.score()))
        .run(&outcome)
        .print();
    Ok(())
}

/// An individual of the OneMax problem.
///
/// The genome is a binary string represented as a vector of booleans, and the score of an
/// evaluated individual is the number of `true` bits. An optimal genome of length `n` has a score
/// of `n`.
///
/// Equality and hashing use only the genome, so an individual equals its evaluated copy, and a
/// population keeps one copy of each genome.
#[derive(Debug, Clone)]
pub struct OneMax {
    /// The candidate solution; each position can be either zero (`false`) or one (`true`).
    genome: Vec<bool>,
    /// The cached number of ones, or NaN until the genome has been evaluated.
    score: f64,
}

impl PartialEq for OneMax {
    /// Compares solutions by their bits, so evaluating a genome does not change its identity.
    fn eq(&self, other: &Self) -> bool {
        self.genome == other.genome
    }
}

impl Eq for OneMax {}

impl Hash for OneMax {
    /// Hashes the same bits equality compares, allowing a population to find duplicate genomes.
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.genome.hash(state);
    }
}

impl OneMax {
    /// Returns the binary string of the individual.
    pub fn genome(&self) -> &[bool] {
        &self.genome
    }
}

impl From<Vec<bool>> for OneMax {
    /// Wraps a bit string with an invalid score; the engine evaluates it before admission.
    fn from(genome: Vec<bool>) -> Self {
        Self {
            genome,
            score: f64::NAN,
        }
    }
}

impl Individual for OneMax {
    /// Returns the cached number of ones, in the problem's own units.
    fn score(&self) -> f64 {
        self.score
    }

    /// A valid individual has a non-empty genome and a finite score.
    fn is_valid(&self) -> bool {
        !self.genome.is_empty() && self.score.is_finite()
    }
}

impl RandomIndividual<usize> for OneMax {
    /// Creates a starting candidate with `length` independently chosen bits.
    fn new_random(length: &usize, rng: &mut Rng) -> Self {
        // Equal chances of zero and one give the initial population a variety of bit strings.
        let genome = (0..*length)
            .map(|_| rng.random_bool(0.5))
            .collect::<Vec<_>>();
        Self::from(genome)
    }
}

/// The problem's operators and scoring rule, shared by every individual in the run.
///
/// The default objective maximizes the score. Parent selection, survival, and the probabilities
/// of applying crossover and mutation belong to the algorithm rather than to this model.
/// By default, a child survives if it is at least as fit as its fitter parent. Elitism also
/// carries a small number of the best individuals unchanged into the next generation.
#[derive(Debug, Default)]
pub struct OneMaxEvolutionModel;

impl EvolutionModel for OneMaxEvolutionModel {
    /// This model breeds and scores the bit-string representation defined above.
    type Individual = OneMax;

    /// The goal is to set every bit, so it equals the genome length of the run. All individuals
    /// in a run must have the same genome length.
    fn goal_score(&self, initial_population: &Population<OneMax>) -> Option<f64> {
        Some(initial_population.fittest().genome.len() as f64)
    }

    /// Joins a prefix of the first parent's bits to a suffix of the second parent's bits.
    ///
    /// The parents must have the same length. Converting the result to `OneMax` leaves its
    /// score invalid until the engine evaluates it.
    fn crossover(&self, parent1: &OneMax, parent2: &OneMax, rng: &mut Rng) -> OneMax {
        PositionalCrossoverStrategy::SinglePoint
            .crossover(&parent1.genome, &parent2.genome, rng)
            .into()
    }

    /// Flips each bit independently with probability `1 / genome length`, so a mutation flips
    /// one bit on average. The score is invalidated until the genome is evaluated again.
    fn mutate(&self, individual: &mut OneMax, rng: &mut Rng) {
        BinaryMutationStrategy::BitFlip.mutate(&mut individual.genome, rng);
        individual.score = f64::NAN;
    }

    /// Scores the individual by the number of `true` bits in its genome. Empty genomes remain
    /// invalid.
    fn evaluate(&self, individual: &mut OneMax, _: &mut Rng) -> Result<(), EvolutionError> {
        let one_bits = individual.genome.iter().filter(|&&one| one).count();
        individual.score = one_bits as f64;
        Ok(())
    }
}
