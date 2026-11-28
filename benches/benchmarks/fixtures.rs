//! Deterministic inputs and models shared by benchmark categories.

use rusty_genes::*;
use std::hash::{Hash, Hasher};

/// A bit string scored by its number of `true` bits, with the representation, operators, and
/// validity of `examples/one_max.rs`, so the benchmarks measure the same work as that example.
#[derive(Debug, Clone)]
pub(super) struct OneMax {
    genome: Vec<bool>,
    score: f64,
}

impl OneMax {
    pub(super) fn genome(&self) -> &[bool] {
        &self.genome
    }
}

impl PartialEq for OneMax {
    fn eq(&self, other: &Self) -> bool {
        self.genome == other.genome
    }
}

impl Hash for OneMax {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.genome.hash(state);
    }
}

impl From<Vec<bool>> for OneMax {
    fn from(genome: Vec<bool>) -> Self {
        Self {
            genome,
            score: f64::NAN,
        }
    }
}

impl Individual for OneMax {
    fn score(&self) -> f64 {
        self.score
    }

    fn is_valid(&self) -> bool {
        !self.genome.is_empty() && self.score.is_finite()
    }
}

impl RandomIndividual<usize> for OneMax {
    fn new_random(length: &usize, rng: &mut Rng) -> Self {
        Self::from(
            (0..*length)
                .map(|_| rng.random_bool(0.5))
                .collect::<Vec<_>>(),
        )
    }
}

/// Breeds OneMax bit strings by single-point crossover and per-bit flips, aiming for all ones.
pub(super) struct OneMaxEvolutionModel;

impl EvolutionModel for OneMaxEvolutionModel {
    type Individual = OneMax;

    fn goal_score(&self, initial_population: &Population<OneMax>) -> Option<f64> {
        Some(initial_population.fittest().genome.len() as f64)
    }

    fn crossover(&self, parent1: &OneMax, parent2: &OneMax, rng: &mut Rng) -> OneMax {
        PositionalCrossoverStrategy::SinglePoint
            .crossover(&parent1.genome, &parent2.genome, rng)
            .into()
    }

    fn mutate(&self, individual: &mut OneMax, rng: &mut Rng) {
        if individual.genome.is_empty() {
            return;
        }
        BinaryMutationStrategy::BitFlip.mutate(&mut individual.genome, rng);
        individual.score = f64::NAN;
    }

    fn evaluate(&self, individual: &mut OneMax, _: &mut Rng) -> Result<(), EvolutionError> {
        individual.score = individual.genome.iter().filter(|&&one| one).count() as f64;
        Ok(())
    }
}

/// Measures the diversity of the OneMax genomes for the diversity-guided algorithm, taking each
/// bit as a coordinate between 0 and 1.
impl DiversityModel for OneMaxEvolutionModel {
    fn diversity(&self, population: &Population<OneMax>) -> f64 {
        let length = population[0].genome().len();
        let bits = population.iter().map(|individual| {
            individual
                .genome()
                .iter()
                .map(|&bit| f64::from(u8::from(bit)))
        });
        distance_to_average_point(bits, (length as f64).sqrt())
    }
}

/// The duplicates rules, by the name of each benchmark case.
pub(super) const DUPLICATES: [(&str, Duplicates); 2] =
    [("deny", Duplicates::Deny), ("allow", Duplicates::Allow)];

/// An individual with a given identity and score, for benchmarks that need no genome. It hashes
/// its identity, or nothing when `hashed` is false, which makes its hash constant.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Scored {
    pub(super) id: usize,
    pub(super) score: f64,
    pub(super) hashed: bool,
}

impl Hash for Scored {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if self.hashed {
            self.id.hash(state);
        }
    }
}

impl Individual for Scored {
    fn score(&self) -> f64 {
        self.score
    }
}

/// Returns `size` individuals with distinct scores, in random order.
pub(super) fn shuffled_individuals(size: usize) -> Vec<Scored> {
    let mut individuals = (0..size)
        .map(|id| Scored {
            id,
            score: id as f64 / size as f64,
            hashed: true,
        })
        .collect::<Vec<_>>();
    Rng::from_seed(0).shuffle(&mut individuals);
    individuals
}

pub(super) fn bits(count: usize, length: usize) -> Vec<OneMax> {
    let mut rng = Rng::from_seed(42);
    (0..count)
        .map(|_| OneMax::new_random(&length, &mut rng))
        .collect()
}

pub(super) fn evaluated_bits(count: usize, length: usize) -> Vec<OneMax> {
    let mut individuals = bits(count, length);
    OneMaxEvolutionModel
        .evaluate_batch(Batch::new(&mut individuals), &mut Rng::from_seed(43))
        .unwrap();
    individuals
}

// Same objective and operators as `OneMaxEvolutionModel`, with neither early-goal stopping
// nor evaluator-side counters. The default evaluator and a serial batch override can thus
// be compared on identical, fixed work.
pub(super) struct DefaultEvaluation;
pub(super) struct SerialEvaluation;

macro_rules! bit_model {
    () => {
        type Individual = OneMax;

        fn crossover(&self, a: &OneMax, b: &OneMax, rng: &mut Rng) -> OneMax {
            OneMaxEvolutionModel.crossover(a, b, rng)
        }

        fn mutate(&self, individual: &mut OneMax, rng: &mut Rng) {
            OneMaxEvolutionModel.mutate(individual, rng);
        }

        fn evaluate(&self, individual: &mut OneMax, rng: &mut Rng) -> Result<(), EvolutionError> {
            OneMaxEvolutionModel.evaluate(individual, rng)
        }
    };
}

impl EvolutionModel for DefaultEvaluation {
    bit_model!();
}

impl EvolutionModel for SerialEvaluation {
    bit_model!();

    fn evaluate_batch(
        &self,
        mut batch: Batch<'_, OneMax>,
        rng: &mut Rng,
    ) -> Result<(), EvolutionError> {
        // Same deterministic scalar objective, so both models perform the same scoring work.
        for individual in batch.iter_mut() {
            self.evaluate(individual, rng)?;
        }
        Ok(())
    }
}

impl DiversityModel for DefaultEvaluation {
    fn diversity(&self, population: &Population<OneMax>) -> f64 {
        OneMaxEvolutionModel.diversity(population)
    }
}
