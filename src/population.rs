use super::*;
use rayon::prelude::*;
use std::{
    hash::{BuildHasher, BuildHasherDefault},
    ops::Deref,
    sync::OnceLock,
};

/// Whether equal genomes may occupy separate places in a population and its generations.
///
/// Equality and hashing describe genome identity, so a duplicate is an individual whose genome
/// equals another's, whatever their scores. An algorithm's
/// [`duplicates`](EvolutionAlgorithm::duplicates) chooses the rule of its runs.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Duplicates {
    /// Equal genomes hold separate places and count separately in parent selection and
    /// statistics. This suits searches in which repeated genomes carry information, such as the
    /// repeated evaluations of a noisy score or the sampling frequencies of a small search space.
    Allow,
    /// Each genome holds at most one place, which keeps the population diverse. A population
    /// keeps the best evaluated copy of equal genomes, and a [`Generation`] keeps the first one
    /// inserted.
    #[default]
    Deny,
}

/// A non-empty collection of valid individuals, ranked by their score.
///
/// A population is never empty, and it holds only valid individuals, sorted by
/// their score from worst to best according to its [`objective`](Population::objective).
/// This is ascending score order for maximization and descending for minimization.
/// By default, individuals are distinct according to [`PartialEq`].
/// [`with_options`](Self::with_options) can instead preserve duplicates.
///
/// A population holds only the individuals of one generation. [`RunState`] also keeps the
/// generation number, stagnation count, elapsed time, and best individual seen so far.
pub struct Population<I: Individual> {
    individuals: Vec<I>,
    stats: OnceLock<PopulatedStats>,
    objective: Objective,
    duplicates: Duplicates,
}

impl<I: Individual> Population<I> {
    /// Creates a new population that maximizes the given individuals' scores.
    ///
    /// Invalid individuals (see [`Individual::is_valid`]) and duplicates are discarded, and the
    /// remaining individuals are sorted by their score.
    /// Deduplication uses [`PartialEq`] across all scores, comparing only individuals with equal
    /// [`Hash`](std::hash::Hash) values (see [`Individual`]).
    ///
    /// # Errors
    /// Returns [`EmptyPopulation`] if no valid individual is given.
    pub fn new(individuals: Vec<I>) -> Result<Self, EmptyPopulation> {
        Self::with_objective(individuals, Objective::Maximize)
    }

    /// Creates a population with an explicit optimization direction.
    ///
    /// Scores and statistics retain the model's original units. Individuals are sorted from
    /// worst to best and deduplicated as in [`new`](Self::new). When equal solutions have
    /// different cached scores, the better evaluation is retained. The objective remains fixed
    /// when the population is [replaced](Self::replace) or [advanced](Self::advance).
    ///
    /// # Errors
    /// Returns [`EmptyPopulation`] if no valid individual is given.
    pub fn with_objective(
        individuals: Vec<I>,
        objective: Objective,
    ) -> Result<Self, EmptyPopulation> {
        Self::with_options(individuals, objective, Duplicates::Deny)
    }

    /// Creates a population with an explicit optimization direction and [`Duplicates`] rule,
    /// both fixed for its life.
    ///
    /// Invalid individuals are always discarded. Under [`Duplicates::Deny`], normalization keeps
    /// the best evaluation of equal genomes. Under [`Duplicates::Allow`], equal genomes retain
    /// separate places and contribute separately to statistics and parent selection. Equal scores
    /// retain their input order.
    ///
    /// # Errors
    /// Returns [`EmptyPopulation`] when no valid individual remains.
    pub fn with_options(
        mut individuals: Vec<I>,
        objective: Objective,
        duplicates: Duplicates,
    ) -> Result<Self, EmptyPopulation> {
        normalize(&mut individuals, objective, duplicates)?;
        Ok(Self {
            individuals,
            stats: OnceLock::new(),
            objective,
            duplicates,
        })
    }

    /// Replaces the individuals of the population with those of `offspring`.
    ///
    /// The individuals in `offspring` are normalized under this population's fixed objective
    /// and [`Duplicates`] rule. When duplicates are allowed, repeated genomes retain separate
    /// places.
    /// Upon success, `offspring` contains the individuals that the population held before.
    ///
    /// A [`Generation`] already enforces validity and its [`Duplicates`] rule, so
    /// [`advance`](Population::advance) replaces the population with one without normalizing it
    /// again.
    ///
    /// # Errors
    /// Returns [`EmptyPopulation`] if `offspring` contains no valid individual.
    /// In that case, the population is left unchanged and `offspring` is left empty.
    pub fn replace(&mut self, offspring: &mut Vec<I>) -> Result<(), EmptyPopulation> {
        normalize(offspring, self.objective, self.duplicates)?;
        std::mem::swap(&mut self.individuals, offspring);
        self.stats = OnceLock::new();
        Ok(())
    }

    /// Creates an empty next generation of this population, which holds at most `size`
    /// individuals under this population's [`Duplicates`] rule.
    pub fn next_generation(&self, size: usize) -> Generation<I> {
        Generation::new(size, self.duplicates)
    }

    /// Replaces the individuals of the population with those of `generation`, which it leaves
    /// empty for the generation after.
    ///
    /// The individuals are sorted under this population's objective. A generation created by
    /// [`next_generation`](Self::next_generation) already holds them under this population's
    /// [`Duplicates`] rule. If this population denies duplicates but `generation` allows them,
    /// as a generation of another population can, only the best evaluated copy of each genome
    /// is kept.
    ///
    /// # Errors
    /// Returns [`EmptyPopulation`] if `generation` is empty. In that case, the
    /// population is left unchanged.
    pub fn advance(&mut self, generation: &mut Generation<I>) -> Result<(), EmptyPopulation> {
        if generation.is_empty() {
            return Err(EmptyPopulation);
        }
        generation.move_into(&mut self.individuals);
        sort(&mut self.individuals, self.objective);
        if self.duplicates == Duplicates::Deny && generation.duplicates() == Duplicates::Allow {
            remove_duplicates(&mut self.individuals);
        }
        self.stats = OnceLock::new();
        Ok(())
    }

    /// Returns the fixed optimization direction by which the population is ranked.
    #[inline]
    pub fn objective(&self) -> Objective {
        self.objective
    }

    /// Returns whether equal genomes may occupy separate places in this population.
    #[inline]
    pub fn duplicates(&self) -> Duplicates {
        self.duplicates
    }

    /// Summarizes the scores of the population in their original units.
    ///
    /// Minimum and maximum mean the numerical extrema, independently of the objective; use
    /// [`fittest`](Self::fittest) for the best individual under that objective.
    ///
    /// The statistics are computed when they are first requested, so runs that do not use them
    /// do not pay for them.
    #[inline]
    pub fn stats(&self) -> &PopulatedStats {
        self.stats.get_or_init(|| {
            PopulatedStats::of_sorted(&self.individuals, I::score)
                .expect("a population is never empty")
        })
    }

    /// Returns the fittest individual in the population.
    #[inline]
    pub fn fittest(&self) -> &I {
        &self.individuals[self.individuals.len() - 1]
    }

    /// Returns the fittest individual in the population while consuming the population.
    #[inline]
    pub fn take_fittest(mut self) -> I {
        self.individuals.pop().expect("a population is never empty")
    }
}

impl<I: Individual> Deref for Population<I> {
    type Target = [I];

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.individuals
    }
}

impl<I: Individual> TryFrom<Vec<I>> for Population<I> {
    type Error = EmptyPopulation;

    #[inline]
    fn try_from(individuals: Vec<I>) -> Result<Self, Self::Error> {
        Self::new(individuals)
    }
}

impl<I: Individual> From<Population<I>> for Vec<I> {
    #[inline]
    fn from(population: Population<I>) -> Self {
        population.individuals
    }
}

/// Removes invalid and duplicate individuals and sorts the rest by score.
///
/// # Errors
/// Returns [`EmptyPopulation`] if no individual remains.
fn normalize<I: Individual>(
    individuals: &mut Vec<I>,
    objective: Objective,
    duplicates: Duplicates,
) -> Result<(), EmptyPopulation> {
    individuals.retain(Individual::is_valid);
    sort(individuals, objective);
    if duplicates == Duplicates::Deny {
        remove_duplicates(individuals);
    }
    if individuals.is_empty() {
        Err(EmptyPopulation)
    } else {
        Ok(())
    }
}

/// Sorts individuals by score from worst to best under `objective`.
fn sort<I: Individual>(individuals: &mut [I], objective: Objective) {
    // A stable sort keeps individuals with equal score in their given order, which keeps runs
    // reproducible.
    individuals.par_sort_by(|a, b| objective.cmp_fitness(a.score(), b.score()));
}

/// Removes duplicate individuals from a vector, keeping the order of the remaining ones and the
/// last of each group of equal individuals. In a vector sorted by score, equal solutions
/// therefore retain their best evaluation.
///
/// Equal individuals have equal hashes, so only individuals with equal hashes are compared, from
/// last to first. The individuals are hashed in parallel.
pub(crate) fn remove_duplicates<I: Individual>(individuals: &mut Vec<I>) {
    let mut order = individuals
        .par_iter()
        .enumerate()
        .map(|(i, individual)| (hash_of(individual), i))
        .collect::<Vec<_>>();
    order.sort_unstable();

    let mut keep = vec![false; individuals.len()];
    let mut kept = Vec::new();
    for group in order.chunk_by(|a, b| a.0 == b.0) {
        kept.clear();
        for &(_, i) in group.iter().rev() {
            if !kept.contains(&&individuals[i]) {
                kept.push(&individuals[i]);
                keep[i] = true;
            }
        }
    }

    let mut keep = keep.into_iter();
    individuals.retain(|_| keep.next() == Some(true));
}

/// Returns the hash by which equal individuals are found, since they have equal hashes.
#[inline]
pub(crate) fn hash_of<I: Individual>(individual: &I) -> u64 {
    BuildHasherDefault::<GeneHasher>::default().hash_one(individual)
}
