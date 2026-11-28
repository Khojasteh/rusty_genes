use super::*;
use rayon::prelude::*;

mod ga;
pub use ga::*;

mod aga;
pub use aga::*;

mod dgga;
pub use dgga::*;

/// The type of individual evolved by an evolutionary algorithm `A`.
pub type IndividualOf<A> = <<A as EvolutionAlgorithm>::Model as EvolutionModel>::Individual;

/// The steps by which an algorithm builds one generation from the preceding population.
///
/// This trait defines the steps of a generation: preparing the algorithm, carrying elites over,
/// breeding offspring, and replacing the population. [`Evolution`] drives these steps from one
/// generation to the next, so an algorithm is usually run by converting it into an [`Evolution`]
/// with [`into_evolution`](EvolutionAlgorithm::into_evolution).
///
/// A [`Reproduction`] provides the breeding step of the algorithms of this library, and can be
/// reused by other algorithms.
pub trait EvolutionAlgorithm {
    /// The evolutionary model the algorithm operates on.
    type Model: EvolutionModel;

    /// Returns a reference to the evolutionary model used by the algorithm.
    fn model(&self) -> &Self::Model;

    /// Returns the number of individuals in a full generation.
    fn population_size(&self) -> usize;

    /// Returns whether equal genomes may occupy separate places in the populations and
    /// generations of a run.
    ///
    /// [`Evolution`] reads this when it forms the initial population, and the rule stays fixed
    /// for that run. The default is [`Duplicates::Deny`].
    fn duplicates(&self) -> Duplicates {
        Duplicates::Deny
    }

    /// Converts the algorithm into an [`Evolution`] that runs it.
    fn into_evolution(self) -> Evolution<Self>
    where
        Self: Sized,
    {
        Evolution::new(self)
    }

    /// Starts a new run, before its starting individuals are created.
    ///
    /// An algorithm that adapts its state during a run resets it here, so that every run
    /// starts as if the algorithm were new. [`Evolution`] calls this method before it reads
    /// the [`population_size`](EvolutionAlgorithm::population_size) or uses the model to create
    /// the starting individuals.
    ///
    /// The algorithm is also responsible for calling [`EvolutionModel::start_run`] on its model.
    fn start_run(&mut self);

    /// Evaluates the starting individuals of a run, without requiring cached scores.
    ///
    /// [`Evolution`] then forms the initial [`Population`] from them under the model's
    /// [`objective`](EvolutionModel::objective), discarding invalid individuals. The default
    /// implementation repairs individuals in parallel, then delegates the ordered batch to
    /// [`EvolutionModel::evaluate_batch`].
    ///
    /// # Errors
    /// Propagates an evaluation error before an initial population is formed.
    fn evaluate_initial(
        &mut self,
        individuals: &mut [IndividualOf<Self>],
        rng: &mut Rng,
    ) -> Result<(), EvolutionError> {
        let model = self.model();
        let streams = rng.split();
        individuals
            .par_iter_mut()
            .enumerate()
            .for_each(|(index, individual)| {
                model.repair(individual, &mut streams.rng(index as u64))
            });
        model.evaluate_batch(Batch::new(individuals), rng)
    }

    /// Prepares the algorithm for breeding the next generation from the population of `state`.
    ///
    /// This method is called once per generation, before any other step of the generation.
    ///
    /// The algorithm is also responsible for calling [`EvolutionModel::prepare`] on its model.
    fn prepare_generation(&mut self, state: &RunState<IndividualOf<Self>>);

    /// Carries the elite individuals of `population` over to the next generation by adding them
    /// to `elites`, which is empty and holds at most
    /// [`population_size`](EvolutionAlgorithm::population_size) individuals.
    ///
    /// Add each elite by [`Generation::insert_member`], so that a survival policy can tell it
    /// apart from another occurrence of the same genome and score. The default implementation
    /// adds the fittest individual.
    fn select_elites(
        &self,
        population: &Population<IndividualOf<Self>>,
        elites: &mut Generation<IndividualOf<Self>>,
    ) {
        elites.insert_member(population, population.len() - 1);
    }

    /// Breeds new individuals from the population of `state` and adds them to `offspring`, up
    /// to its [size](Generation::size), which is the
    /// [`population_size`](EvolutionAlgorithm::population_size).
    ///
    /// `offspring` may already hold elites; add only as many individuals as its capacity allows.
    ///
    /// For a run to be reproducible from its seed, the offspring must depend only on the state
    /// of `rng`, for example by breeding each offspring with its own generator of [`Rng::split`],
    /// as [`Reproduction::breed_into`] does.
    ///
    /// # Errors
    /// Propagates evaluation failures before the current population is replaced.
    fn generate_offspring(
        &self,
        state: &RunState<IndividualOf<Self>>,
        offspring: &mut Generation<IndividualOf<Self>>,
        rng: &mut Rng,
    ) -> Result<(), EvolutionError>;

    /// Replaces the current population with the next generation in `offspring`.
    ///
    /// The default implementation replaces the whole population by [`Population::advance`].
    /// [`Evolution`] records the new generation in the [`RunState`] of the run once the
    /// population is replaced.
    ///
    /// An implementation must either replace the population and return `Ok(())`, or return an
    /// error without changing the population, as [`RunState::advance`] requires.
    ///
    /// # Errors
    /// Returns [`EvolutionError::EmptyPopulation`] if the next generation is empty, leaving the
    /// population unchanged.
    #[inline]
    fn replace_population(
        &self,
        population: &mut Population<IndividualOf<Self>>,
        offspring: &mut Generation<IndividualOf<Self>>,
    ) -> Result<(), EvolutionError> {
        population.advance(offspring).map_err(EvolutionError::from)
    }
}

/// Returns the number of elites for a population of the given size and elitism rate.
#[inline]
fn elite_count(population_size: usize, elitism_rate: f64) -> usize {
    interpolate_usize(0, population_size, elitism_rate)
}

/// Adds up to `count` of the fittest individuals of `population` to `elites`.
#[inline]
fn select_fittest<I: Individual>(
    population: &Population<I>,
    count: usize,
    elites: &mut Generation<I>,
) {
    let start = population.len().saturating_sub(count);
    for index in start..population.len() {
        elites.insert_member(population, index);
    }
}
