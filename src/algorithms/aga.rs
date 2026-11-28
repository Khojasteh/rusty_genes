use super::*;

/// The adaptive genetic algorithm of Srinivas and Patnaik, in which each candidate is bred at
/// rates that depend on the scores of its parents.
///
/// For a candidate whose fitter parent has the score `f`, in a population whose fittest score is
/// `fmax` and average score is `favg`:
///
/// * Its crossover rate is `k1 * (fmax - f) / (fmax - favg)` if `f` is at least as fit as
///   `favg`, and `k3` otherwise.
/// * Its mutation rate is `k2 * (fmax - f) / (fmax - favg)` if `f` is at least as fit as `favg`,
///   and `k4` otherwise, but at least the minimum mutation rate.
///
/// The constants `k1` to `k4` are the [crossover rate](AdaptiveGeneticAlgorithm::crossover_rate),
/// [mutation rate](AdaptiveGeneticAlgorithm::mutation_rate), and their
/// [subaverage](AdaptiveGeneticAlgorithm::subaverage_crossover_rate)
/// [counterparts](AdaptiveGeneticAlgorithm::subaverage_mutation_rate), whose defaults are the
/// values Srinivas and Patnaik chose. Both rates are 0.0
/// for the fittest individuals, apart from the minimum mutation rate. If all scores are equal,
/// crossover is disabled and mutation uses that minimum. For minimization, the distances are
/// taken towards the lowest score instead.
///
/// A candidate that does not cross over is a copy of its first parent. The score that sets its
/// mutation rate is that of its fittest parent. Each probability applies to the model's operator
/// once per candidate; it does not prescribe a separate probability for every gene.
///
/// [`AdaptiveGeneticAlgorithm::new`] creates the algorithm with default settings, and the `with_`
/// methods change them, rejecting an invalid value where it is set. The algorithm breeds its
/// offspring by a [`Reproduction`], which selects parents by the mechanism `S` and chooses
/// survivors by the policy `V`; [`with_selector`](AdaptiveGeneticAlgorithm::with_selector) and
/// [`with_survival`](AdaptiveGeneticAlgorithm::with_survival) replace them. Stopping belongs to
/// the model's goal and to the limits and progress callback of the [`Evolution`].
///
/// The algorithm operates on an [`EvolutionModel`], which defines the problem-specific
/// components such as the crossover and mutation operators, and the score function.
///
/// # References
/// M. Srinivas and L. M. Patnaik, "Adaptive probabilities of crossover and mutation in genetic
/// algorithms", IEEE Transactions on Systems, Man, and Cybernetics, 24(4), pp. 656-667, 1994.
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
/// let mut evolution = AdaptiveGeneticAlgorithm::new(model)
///     .with_selector(TournamentSelection::new(4)?)
///     .into_evolution()
///     .with_generation_limit(200);
///
/// let random_bits = |rng: &mut Rng| (0..ONE_MAX_LENGTH).map(|_| rng.random_bool(0.5)).collect();
/// let solution = evolution
///     .run_with(|_, _, rng| Ok(ScoredGenome::new(random_bits(rng))))?
///     .into_fittest_so_far();
///
/// println!("Best score: {} of {}", solution.score(), ONE_MAX_LENGTH);
/// # Ok::<(), EvolutionError>(())
/// ```
pub struct AdaptiveGeneticAlgorithm<
    M: EvolutionModel,
    S = RouletteWheelSelection,
    V = FamilyCompetition,
> {
    model: M,
    population_size: usize,
    duplicates: Duplicates,
    elitism_rate: f64,
    rates: AdaptiveRates,
    reproduction: Reproduction<S, V>,
}

/// The constant rates from which the rates of each candidate follow.
#[derive(Debug, Clone, Copy)]
struct AdaptiveRates {
    crossover: f64,
    subaverage_crossover: f64,
    mutation: f64,
    subaverage_mutation: f64,
    minimum_mutation: f64,
}

impl<M: EvolutionModel> AdaptiveGeneticAlgorithm<M> {
    /// Creates an adaptive genetic algorithm that operates on `model` with the default settings.
    ///
    /// # Default Settings
    /// * population size: 100
    /// * duplicates: [`Duplicates::Deny`]
    /// * elitism rate: 0.01
    /// * crossover rate: 1.0
    /// * subaverage crossover rate: 1.0
    /// * mutation rate: 0.5
    /// * subaverage mutation rate: 0.5
    /// * minimum mutation rate: 0.005
    /// * parent selection: [`RouletteWheelSelection`]
    /// * survival: [`FamilyCompetition`]
    pub fn new(model: M) -> Self {
        Self {
            model,
            population_size: 100,
            duplicates: Duplicates::Deny,
            elitism_rate: 0.01,
            rates: AdaptiveRates {
                crossover: 1.0,
                subaverage_crossover: 1.0,
                mutation: 0.5,
                subaverage_mutation: 0.5,
                minimum_mutation: 0.005,
            },
            reproduction: Reproduction::new(RouletteWheelSelection),
        }
    }
}

impl<M: EvolutionModel, S, V> AdaptiveGeneticAlgorithm<M, S, V> {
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

    /// Returns the crossover rate of two parents the fitter of which has the average score
    /// (`k1`).
    #[inline]
    pub fn crossover_rate(&self) -> f64 {
        self.rates.crossover
    }

    /// Sets the crossover rate of two parents the fitter of which has the average score (`k1`).
    ///
    /// The rate of parents the fitter of which is fitter than the average decreases from it in
    /// proportion, to 0.0 for parents that include a fittest individual of the population.
    ///
    /// # Errors
    /// Returns [`InvalidParameter`] unless `rate` is in `[0, 1]`.
    pub fn with_crossover_rate(mut self, rate: f64) -> Result<Self, InvalidParameter> {
        check_probability("crossover_rate", rate)?;
        self.rates.crossover = rate;
        Ok(self)
    }

    /// Returns the crossover rate of two parents that are both less fit than the average
    /// (`k3`).
    #[inline]
    pub fn subaverage_crossover_rate(&self) -> f64 {
        self.rates.subaverage_crossover
    }

    /// Sets the crossover rate of two parents that are both less fit than the average (`k3`).
    ///
    /// # Errors
    /// Returns [`InvalidParameter`] unless `rate` is in `[0, 1]`.
    pub fn with_subaverage_crossover_rate(mut self, rate: f64) -> Result<Self, InvalidParameter> {
        check_probability("subaverage_crossover_rate", rate)?;
        self.rates.subaverage_crossover = rate;
        Ok(self)
    }

    /// Returns the mutation rate of a candidate whose fittest parent has the average score
    /// (`k2`).
    #[inline]
    pub fn mutation_rate(&self) -> f64 {
        self.rates.mutation
    }

    /// Sets the mutation rate of a candidate whose fittest parent has the average score (`k2`).
    ///
    /// The rate of a candidate whose fittest parent is fitter than the average decreases from it
    /// in proportion, to 0.0 for a candidate of a fittest individual of the population.
    ///
    /// # Errors
    /// Returns [`InvalidParameter`] unless `rate` is in `[0, 1]`.
    pub fn with_mutation_rate(mut self, rate: f64) -> Result<Self, InvalidParameter> {
        check_probability("mutation_rate", rate)?;
        self.rates.mutation = rate;
        Ok(self)
    }

    /// Returns the mutation rate of a candidate whose fittest parent is less fit than the
    /// average (`k4`).
    #[inline]
    pub fn subaverage_mutation_rate(&self) -> f64 {
        self.rates.subaverage_mutation
    }

    /// Sets the mutation rate of a candidate whose fittest parent is less fit than the average
    /// (`k4`).
    ///
    /// # Errors
    /// Returns [`InvalidParameter`] unless `rate` is in `[0, 1]`.
    pub fn with_subaverage_mutation_rate(mut self, rate: f64) -> Result<Self, InvalidParameter> {
        check_probability("subaverage_mutation_rate", rate)?;
        self.rates.subaverage_mutation = rate;
        Ok(self)
    }

    /// Returns the mutation rate of every candidate whose rate would otherwise be lower.
    #[inline]
    pub fn minimum_mutation_rate(&self) -> f64 {
        self.rates.minimum_mutation
    }

    /// Sets the mutation rate of every candidate whose rate would otherwise be lower.
    ///
    /// The default is the default mutation rate of Srinivas and Patnaik.
    ///
    /// # Errors
    /// Returns [`InvalidParameter`] unless `rate` is in `[0, 1]`.
    pub fn with_minimum_mutation_rate(mut self, rate: f64) -> Result<Self, InvalidParameter> {
        check_probability("minimum_mutation_rate", rate)?;
        self.rates.minimum_mutation = rate;
        Ok(self)
    }

    /// Replaces the mechanism that selects parents, and returns the algorithm.
    pub fn with_selector<T>(self, selector: T) -> AdaptiveGeneticAlgorithm<M, T, V>
    where
        T: SelectionMechanism<M::Individual>,
    {
        AdaptiveGeneticAlgorithm {
            model: self.model,
            population_size: self.population_size,
            duplicates: self.duplicates,
            elitism_rate: self.elitism_rate,
            rates: self.rates,
            reproduction: self.reproduction.with_selector(selector),
        }
    }

    /// Replaces the policy that chooses the survivors, and returns the algorithm.
    pub fn with_survival<W>(self, survival: W) -> AdaptiveGeneticAlgorithm<M, S, W>
    where
        W: SurvivalPolicy<M::Individual>,
    {
        AdaptiveGeneticAlgorithm {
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

impl<M, S, V> EvolutionAlgorithm for AdaptiveGeneticAlgorithm<M, S, V>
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

    fn generate_offspring(
        &self,
        state: &RunState<M::Individual>,
        offspring: &mut Generation<M::Individual>,
        rng: &mut Rng,
    ) -> Result<(), EvolutionError> {
        let rates = FitnessRates::new(self.rates, state.population());
        self.reproduction
            .breed_into(&self.model, state, offspring, &rates, rng)
    }
}

/// The rates at which the adaptive genetic algorithm breeds the candidates of a population.
struct FitnessRates {
    objective: Objective,
    fittest: f64,
    average: f64,
    constants: AdaptiveRates,
}

impl FitnessRates {
    fn new<I: Individual>(constants: AdaptiveRates, population: &Population<I>) -> Self {
        let stats = population.stats();
        Self {
            objective: population.objective(),
            fittest: population.fittest().score(),
            // When every score is equal, rounding could put the average apart from them.
            average: stats.avg().clamp(stats.min(), stats.max()),
            constants,
        }
    }

    /// Returns the rate of a parent with `score`: `subaverage_rate` if it is less fit than the
    /// average, and otherwise `rate` scaled by its distance to the fittest score, relative to the
    /// distance of the average score to it.
    fn rate(&self, score: f64, rate: f64, subaverage_rate: f64) -> f64 {
        if !self.objective.is_at_least_as_fit(score, self.average) {
            return subaverage_rate;
        }
        let distance = (self.fittest - score).abs();
        let average_distance = (self.fittest - self.average).abs();
        // Scale overflowing differences together, leaving subnormal differences intact.
        let (distance, average_distance) = if average_distance.is_infinite() {
            (
                (self.fittest / 2.0 - score / 2.0).abs(),
                (self.fittest / 2.0 - self.average / 2.0).abs(),
            )
        } else {
            (distance, average_distance)
        };
        if average_distance == 0.0 {
            // Every score is the fittest one.
            0.0
        } else {
            rate * (distance / average_distance).min(1.0)
        }
    }
}

impl<I: Individual> BreedingRates<I> for FitnessRates {
    fn crossover_rate(&self, parent1: &I, parent2: &I) -> f64 {
        let (score1, score2) = (parent1.score(), parent2.score());
        let fitter = if self.objective.is_fitter(score2, score1) {
            score2
        } else {
            score1
        };
        self.rate(
            fitter,
            self.constants.crossover,
            self.constants.subaverage_crossover,
        )
    }

    fn mutation_rate(&self, parent: &I) -> f64 {
        self.rate(
            parent.score(),
            self.constants.mutation,
            self.constants.subaverage_mutation,
        )
        .max(self.constants.minimum_mutation)
    }
}
