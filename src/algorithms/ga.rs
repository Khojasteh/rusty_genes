use super::*;

/// A genetic algorithm with crossover and mutation probabilities fixed for the whole run.
///
/// The algorithm operates on an [`EvolutionModel`], which defines the problem-specific
/// components such as the crossover and mutation operators, and the score function.
///
/// [`GeneticAlgorithm::new`] creates the algorithm with default settings, and the `with_`
/// methods change them, rejecting an invalid value where it is set. The algorithm breeds its
/// offspring by a [`Reproduction`], which selects parents by the mechanism `S` and chooses
/// survivors by the policy `V`; [`with_selector`](GeneticAlgorithm::with_selector) and
/// [`with_survival`](GeneticAlgorithm::with_survival) replace them. Stopping belongs to the
/// model's goal and to the limits and progress callback of the [`Evolution`].
///
/// For rates that depend on each candidate's parents, see [`AdaptiveGeneticAlgorithm`]. For
/// switching between crossover and mutation according to genome diversity, see
/// [`DiversityGuidedGeneticAlgorithm`].
///
/// # Example
/// Runs the algorithm on a OneMax `model`, which counts the `true` bits of a bit string, as in
/// the example of [`Evolution`].
/// ```
/// use rusty_genes::*;
///
/// const ONE_MAX_LENGTH: usize = 100;
/// # // OneMax: count the `true` bits, aiming for a string of 100 bits that are all `true`.
/// # let model = GenomeModel::new(
/// #     |bits: &Vec<bool>, _: &mut Rng| Ok(bits.iter().filter(|&&bit| bit).count() as f64),
/// #     |first: &Vec<bool>, second: &Vec<bool>, rng: &mut Rng| {
/// #         PositionalCrossoverStrategy::SinglePoint.crossover(first, second, rng)
/// #     },
/// #     |bits: &mut Vec<bool>, rng: &mut Rng| BinaryMutationStrategy::BitFlip.mutate(bits, rng),
/// # )
/// # .with_goal(100.0)?;
///
/// let mut ga = GeneticAlgorithm::new(model)
///     .with_crossover_rate(0.7)?
///     .with_mutation_rate(0.2)?
///     .with_selector(LinearSelection::new(1.25)?)
///     .into_evolution()
///     .with_generation_limit(200);
///
/// let random_bits = |rng: &mut Rng| (0..ONE_MAX_LENGTH).map(|_| rng.random_bool(0.5)).collect();
/// let solution = ga
///     .run_with(|_, _, rng| Ok(ScoredGenome::new(random_bits(rng))))?
///     .into_fittest_so_far();
///
/// println!("Best score: {} of {}", solution.score(), ONE_MAX_LENGTH);
/// # Ok::<(), EvolutionError>(())
/// ```
pub struct GeneticAlgorithm<M: EvolutionModel, S = TournamentSelection, V = FamilyCompetition> {
    model: M,
    population_size: usize,
    duplicates: Duplicates,
    elitism_rate: f64,
    rates: FixedRates,
    reproduction: Reproduction<S, V>,
}

impl<M: EvolutionModel> GeneticAlgorithm<M> {
    /// Creates a genetic algorithm that operates on `model` with the default settings.
    ///
    /// # Default Settings
    /// * population size: 100
    /// * duplicates: [`Duplicates::Deny`]
    /// * elitism rate: 0.01
    /// * crossover rate: 0.8
    /// * mutation rate: 0.1
    /// * parent selection: tournaments of three, by [`TournamentSelection`]
    /// * survival: [`FamilyCompetition`]
    pub fn new(model: M) -> Self {
        Self {
            model,
            population_size: 100,
            duplicates: Duplicates::Deny,
            elitism_rate: 0.01,
            rates: FixedRates::constant(0.8, 0.1),
            reproduction: Reproduction::new(TournamentSelection::of_positive_size(3)),
        }
    }
}

impl<M: EvolutionModel, S, V> GeneticAlgorithm<M, S, V> {
    /// Sets the target number of individuals in a full generation.
    ///
    /// A generation may be smaller when survival cannot supply enough valid individuals, such
    /// as under [`Duplicates::Deny`].
    ///
    /// # Errors
    /// Returns [`InvalidParameter`] if `size` is zero.
    pub fn with_population_size(mut self, size: usize) -> Result<Self, InvalidParameter> {
        check_positive_count("population_size", size)?;
        self.population_size = size;
        Ok(self)
    }

    /// Chooses whether equal genomes may occupy separate places in the populations of its runs.
    pub fn with_duplicates(mut self, duplicates: Duplicates) -> Self {
        self.duplicates = duplicates;
        self
    }

    /// Returns the fraction of the population reserved for the fittest current individuals.
    #[inline]
    pub fn elitism_rate(&self) -> f64 {
        self.elitism_rate
    }

    /// Sets the fraction of the population reserved for the fittest current individuals.
    ///
    /// The elite count is rounded down. Zero disables explicit elite carryover, but the survival
    /// policy may still retain parents.
    ///
    /// # Errors
    /// Returns [`InvalidParameter`] unless `rate` is in `[0, 1)`.
    pub fn with_elitism_rate(mut self, rate: f64) -> Result<Self, InvalidParameter> {
        check_ratio("elitism_rate", rate)?;
        self.elitism_rate = rate;
        Ok(self)
    }

    /// Returns the probability of crossing two parents instead of copying the first.
    #[inline]
    pub fn crossover_rate(&self) -> f64 {
        self.rates.crossover()
    }

    /// Sets the probability of crossing two parents instead of copying the first.
    ///
    /// # Errors
    /// Returns [`InvalidParameter`] unless `rate` is in `[0, 1]`.
    pub fn with_crossover_rate(mut self, rate: f64) -> Result<Self, InvalidParameter> {
        self.rates = FixedRates::new(rate, self.rates.mutation())?;
        Ok(self)
    }

    /// Returns the probability of mutating each candidate, including a copied parent.
    #[inline]
    pub fn mutation_rate(&self) -> f64 {
        self.rates.mutation()
    }

    /// Sets the probability of mutating each candidate, including a copied parent.
    ///
    /// # Errors
    /// Returns [`InvalidParameter`] unless `rate` is in `[0, 1]`.
    pub fn with_mutation_rate(mut self, rate: f64) -> Result<Self, InvalidParameter> {
        self.rates = FixedRates::new(self.rates.crossover(), rate)?;
        Ok(self)
    }

    /// Returns the rates at which the offspring are bred.
    #[inline]
    pub fn rates(&self) -> &FixedRates {
        &self.rates
    }

    /// Replaces the mechanism that selects parents, and returns the algorithm.
    pub fn with_selector<T>(self, selector: T) -> GeneticAlgorithm<M, T, V>
    where
        T: SelectionMechanism<M::Individual>,
    {
        GeneticAlgorithm {
            model: self.model,
            population_size: self.population_size,
            duplicates: self.duplicates,
            elitism_rate: self.elitism_rate,
            rates: self.rates,
            reproduction: self.reproduction.with_selector(selector),
        }
    }

    /// Replaces the policy that chooses the survivors, and returns the algorithm.
    pub fn with_survival<W>(self, survival: W) -> GeneticAlgorithm<M, S, W>
    where
        W: SurvivalPolicy<M::Individual>,
    {
        GeneticAlgorithm {
            model: self.model,
            population_size: self.population_size,
            duplicates: self.duplicates,
            elitism_rate: self.elitism_rate,
            rates: self.rates,
            reproduction: self.reproduction.with_survival(survival),
        }
    }

    /// Returns the reproduction that breeds the offspring.
    #[inline]
    pub fn reproduction(&self) -> &Reproduction<S, V> {
        &self.reproduction
    }
}

impl<M, S, V> EvolutionAlgorithm for GeneticAlgorithm<M, S, V>
where
    M: EvolutionModel,
    S: SelectionMechanism<M::Individual>,
    V: SurvivalPolicy<M::Individual>,
{
    type Model = M;

    #[inline]
    fn model(&self) -> &M {
        &self.model
    }

    #[inline]
    fn population_size(&self) -> usize {
        self.population_size
    }

    #[inline]
    fn duplicates(&self) -> Duplicates {
        self.duplicates
    }

    #[inline]
    fn start_run(&mut self) {
        self.model.start_run();
    }

    #[inline]
    fn prepare_generation(&mut self, state: &RunState<M::Individual>) {
        self.model.prepare(state);
    }

    #[inline]
    fn select_elites(
        &self,
        population: &Population<M::Individual>,
        elites: &mut Generation<M::Individual>,
    ) {
        let count = elite_count(self.population_size, self.elitism_rate);
        select_fittest(population, count, elites);
    }

    #[inline]
    fn generate_offspring(
        &self,
        state: &RunState<M::Individual>,
        offspring: &mut Generation<M::Individual>,
        rng: &mut Rng,
    ) -> Result<(), EvolutionError> {
        self.reproduction
            .breed_into(&self.model, state, offspring, &self.rates, rng)
    }
}
