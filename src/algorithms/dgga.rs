use super::*;

/// A model that measures the genetic diversity of a population, which the
/// [`DiversityGuidedGeneticAlgorithm`] needs to switch between exploration and exploitation.
///
/// The model measures how far apart its genomes lie. The thresholds of the
/// [`DiversityGuidedGeneticAlgorithm`] are on the scale of the
/// distance-to-average-point measure, which [`distance_to_average_point`] computes for genomes
/// whose genes are coordinates, such as real values or bits.
pub trait DiversityModel: EvolutionModel {
    /// Returns the genetic diversity of `population`, from 0.0 for a population of equal
    /// genomes, normally at most 1.0.
    fn diversity(&self, population: &Population<Self::Individual>) -> f64;
}

/// Measures diversity as the average Euclidean distance to the average point, divided by the
/// search space's diagonal length.
///
/// Every point must have the same number of finite coordinates, and cloning `points` must
/// reproduce the same sequence: one pass finds the average and a second measures distances.
/// Supply a positive, finite `diagonal` for the bounding search space. For coordinate bounds
/// `low[j]..=high[j]`, it is `sqrt(sum((high[j] - low[j])^2))`.
///
/// The result is relative to that diagonal, normally in `[0, 1]`. An empty input or identical
/// points give zero. Coordinates are translated and normalized before averaging; squared
/// normalized deviations can still underflow at extremely small spreads relative to the
/// diagonal. This is the distance-to-average-point measure used by the diversity-guided GA.
///
/// # Example
/// ```
/// use rusty_genes::*;
///
/// // Two opposite corners of the unit square are each half the diagonal from their middle.
/// let points = [[0.0, 0.0], [1.0, 1.0]];
/// let diversity = distance_to_average_point(points.iter().copied(), 2f64.sqrt());
/// assert!((diversity - 0.5).abs() < 1e-12);
/// ```
pub fn distance_to_average_point<P>(points: impl Iterator<Item = P> + Clone, diagonal: f64) -> f64
where
    P: IntoIterator<Item = f64>,
{
    let mut count = 0;
    let mut average = Vec::new();
    for point in points.clone() {
        if count == 0 {
            // Translate from the first point before normalizing, so large offsets and tiny
            // coordinate units do not overflow sums or round away the normalized mean.
            average.extend(point.into_iter().map(|x| (x, 0.0)));
        } else {
            for ((origin, sum), x) in average.iter_mut().zip(point) {
                *sum += (x - *origin) / diagonal;
            }
        }
        count += 1;
    }
    if count == 0 {
        return 0.0;
    }
    let count = count as f64;
    for (_, sum) in &mut average {
        *sum /= count;
    }
    // With a bounding diagonal, normalization bounds deviations before squaring. This avoids
    // overflow at large coordinate scales without the per-coordinate cost of a scaled norm.
    let squared_deviations = |point: P| {
        average
            .iter()
            .zip(point)
            .map(|((origin, mean), x)| ((x - origin) / diagonal - mean).powi(2))
    };
    let mut rows = points.map(squared_deviations);
    let mut distances = -0.0;
    while let Some(first) = rows.next() {
        let Some(second) = rows.next() else {
            distances += first.sum::<f64>().sqrt();
            break;
        };
        // Independent point sums can occupy separate SIMD lanes without regrouping additions.
        let (a, b) =
            if first.size_hint().0 == average.len() && second.size_hint().0 == average.len() {
                first
                    .zip(second)
                    .fold((-0.0, -0.0), |(a, b), (x, y)| (a + x, b + y))
            } else {
                (first.sum::<f64>(), second.sum::<f64>())
            };
        distances += a.sqrt();
        distances += b.sqrt();
    }
    distances / count
}

/// The diversity-guided genetic algorithm of Ursem, which alternates between exploiting the
/// population by crossover and exploring the search space by mutation, as its genetic diversity
/// falls and rises.
///
/// Each run resets to exploitation, then checks the initial population's diversity before
/// breeding. In exploitation, candidates are bred by crossover when two parents are available,
/// and none is mutated. When the diversity of a generation falls below the
/// [low threshold](DiversityGuidedGeneticAlgorithm::low_diversity), it explores:
/// every candidate is a mutated copy of its parent, and none is crossed over. When the diversity
/// rises above the [high threshold](DiversityGuidedGeneticAlgorithm::high_diversity),
/// it exploits again. Between the thresholds, it keeps its current mode.
///
/// The diversity is that of the genomes, which the model measures as a [`DiversityModel`]; the
/// default thresholds are those Ursem used with the distance-to-average-point measure of
/// [`distance_to_average_point`] on real-valued genomes.
///
/// [`DiversityGuidedGeneticAlgorithm::new`] creates the algorithm with default settings, and the
/// `with_` methods change them, rejecting an invalid value where it is set. The algorithm breeds
/// its offspring by a [`Reproduction`], which selects parents by the mechanism `S` and chooses
/// survivors by the policy `V`; [`with_selector`](DiversityGuidedGeneticAlgorithm::with_selector)
/// and [`with_survival`](DiversityGuidedGeneticAlgorithm::with_survival) replace them. Both apply
/// in both phases, unlike in Ursem's algorithm, whose exploration applies no selection. Stopping
/// belongs to the model's goal and to the limits and progress callback of the [`Evolution`].
///
/// # Discrete genomes
/// By default, populations remove duplicate genomes. Several distinct real-valued genomes can lie
/// very close together; distinct bit strings or permutations remain separated by
/// discrete changes. Their measured diversity can therefore stay above the default low
/// threshold of 0.000005 even after the search has stopped improving. Crossover alone may then
/// fail to produce new solutions. A population reduced to a single genome has zero diversity.
///
/// Choose thresholds on the scale of the model's measure and genome length. For example,
/// [`distance_to_average_point`] for two `n`-bit genomes differing in one bit is
/// `1 / (2 * sqrt(n))`: 0.05 for 100 bits. Larger populations of nearby bit strings can have
/// greater diversity; the example below uses a low threshold of 0.15. Observe the diversity of
/// near-converged populations when choosing a threshold for another problem or measure.
///
/// # References
/// R. K. Ursem, "Diversity-guided evolutionary algorithms", Parallel Problem Solving from
/// Nature VII, Lecture Notes in Computer Science 2439, pp. 462-471, 2002.
///
/// # Example
/// Runs the algorithm on a OneMax model, which counts the `true` bits of a bit string,
/// measuring the diversity of its bit strings by [`distance_to_average_point`].
/// ```
/// use rusty_genes::*;
///
/// # /// Counts the `true` bits of a bit string.
/// # struct OneMax;
/// #
/// # impl EvolutionModel for OneMax {
/// #     type Individual = ScoredGenome<Vec<bool>>;
/// #
/// #     fn crossover(&self, a: &Self::Individual, b: &Self::Individual, rng: &mut Rng) -> Self::Individual {
/// #         ScoredGenome::new(PositionalCrossoverStrategy::SinglePoint.crossover(a.genome(), b.genome(), rng))
/// #     }
/// #
/// #     fn mutate(&self, individual: &mut Self::Individual, rng: &mut Rng) {
/// #         BinaryMutationStrategy::BitFlip.mutate(individual.genome_mut(), rng);
/// #     }
/// #
/// #     fn evaluate(&self, individual: &mut Self::Individual, _: &mut Rng) -> Result<(), EvolutionError> {
/// #         let ones = individual.genome().iter().filter(|&&bit| bit).count();
/// #         individual.set_score(ones as f64);
/// #         Ok(())
/// #     }
/// # }
/// #
/// // Each bit of a genome is a coordinate between 0 and 1.
/// impl DiversityModel for OneMax {
///     fn diversity(&self, population: &Population<ScoredGenome<Vec<bool>>>) -> f64 {
///         let length = population[0].genome().len();
///         let bits = population.iter().map(|individual| {
///             individual.genome().iter().map(|&bit| f64::from(u8::from(bit)))
///         });
///         distance_to_average_point(bits, (length as f64).sqrt())
///     }
/// }
///
/// const ONE_MAX_LENGTH: usize = 100;
///
/// let mut evolution = DiversityGuidedGeneticAlgorithm::new(OneMax)
///     .with_diversity_thresholds(0.15, 0.25)?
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
pub struct DiversityGuidedGeneticAlgorithm<
    M: DiversityModel,
    S = TournamentSelection,
    V = FamilyCompetition,
> {
    model: M,
    population_size: usize,
    duplicates: Duplicates,
    elitism_rate: f64,
    low_diversity: f64,
    high_diversity: f64,
    exploring: bool,
    reproduction: Reproduction<S, V>,
}

/// The rates of the exploitation phase, which enables crossover and disables mutation.
const EXPLOITATION: FixedRates = FixedRates::constant(1.0, 0.0);

/// The rates of the exploration phase, which mutates every candidate.
const EXPLORATION: FixedRates = FixedRates::constant(0.0, 1.0);

impl<M: DiversityModel> DiversityGuidedGeneticAlgorithm<M> {
    /// Creates a diversity-guided genetic algorithm that operates on `model` with the default
    /// settings.
    ///
    /// The diversity thresholds are those of Ursem's experiments with the
    /// distance-to-average-point measure on real-valued genomes. For genomes of discrete genes,
    /// raise the low threshold; see
    /// [discrete genomes](DiversityGuidedGeneticAlgorithm#discrete-genomes).
    ///
    /// # Default Settings
    /// * population size: 100
    /// * duplicates: [`Duplicates::Deny`]
    /// * elitism rate: 0.01
    /// * low diversity: 0.000005
    /// * high diversity: 0.25
    /// * parent selection: tournaments of two, by [`TournamentSelection`]
    /// * survival: [`FamilyCompetition`]
    pub fn new(model: M) -> Self {
        Self {
            model,
            population_size: 100,
            duplicates: Duplicates::Deny,
            elitism_rate: 0.01,
            low_diversity: 5e-6,
            high_diversity: 0.25,
            exploring: false,
            reproduction: Reproduction::new(TournamentSelection::of_positive_size(2)),
        }
    }
}

impl<M: DiversityModel, S, V> DiversityGuidedGeneticAlgorithm<M, S, V> {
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

    /// Returns the diversity below which the algorithm switches from exploitation to
    /// exploration (`d_low`).
    #[inline]
    pub fn low_diversity(&self) -> f64 {
        self.low_diversity
    }

    /// Returns the diversity above which the algorithm switches from exploration to
    /// exploitation (`d_high`).
    #[inline]
    pub fn high_diversity(&self) -> f64 {
        self.high_diversity
    }

    /// Sets the diversity `low` below which the algorithm switches from exploitation to
    /// exploration (`d_low`), and the diversity `high` above which it switches back (`d_high`).
    ///
    /// The thresholds are set together because each limits the other. The default low threshold
    /// suits real-valued genomes, which can converge on one point. Several distinct discrete
    /// genomes, such as bits or permutations, can remain above it even after convergence,
    /// preventing exploration; see
    /// [discrete genomes](DiversityGuidedGeneticAlgorithm#discrete-genomes).
    ///
    /// # Errors
    /// Returns [`InvalidParameter`] unless `low` and `high` are in `[0, 1]` and
    /// `low` does not exceed `high`.
    pub fn with_diversity_thresholds(
        mut self,
        low: f64,
        high: f64,
    ) -> Result<Self, InvalidParameter> {
        check_probability("low_diversity", low)?;
        check_probability("high_diversity", high)?;
        if low > high {
            return Err(InvalidParameter {
                name: "low_diversity",
                constraint: "must not exceed high_diversity",
            });
        }
        self.low_diversity = low;
        self.high_diversity = high;
        Ok(self)
    }

    /// Returns whether the algorithm explores the search space by mutation in the current
    /// generation, rather than exploiting the population by crossover.
    #[inline]
    pub fn is_exploring(&self) -> bool {
        self.exploring
    }

    /// Returns the rates at which the offspring of the current generation are bred.
    #[inline]
    pub fn rates(&self) -> &FixedRates {
        if self.exploring {
            &EXPLORATION
        } else {
            &EXPLOITATION
        }
    }

    /// Replaces the mechanism that selects parents, and returns the algorithm.
    pub fn with_selector<T>(self, selector: T) -> DiversityGuidedGeneticAlgorithm<M, T, V>
    where
        T: SelectionMechanism<M::Individual>,
    {
        DiversityGuidedGeneticAlgorithm {
            model: self.model,
            population_size: self.population_size,
            duplicates: self.duplicates,
            elitism_rate: self.elitism_rate,
            low_diversity: self.low_diversity,
            high_diversity: self.high_diversity,
            exploring: self.exploring,
            reproduction: self.reproduction.with_selector(selector),
        }
    }

    /// Replaces the policy that chooses the survivors, and returns the algorithm.
    pub fn with_survival<W>(self, survival: W) -> DiversityGuidedGeneticAlgorithm<M, S, W>
    where
        W: SurvivalPolicy<M::Individual>,
    {
        DiversityGuidedGeneticAlgorithm {
            model: self.model,
            population_size: self.population_size,
            duplicates: self.duplicates,
            elitism_rate: self.elitism_rate,
            low_diversity: self.low_diversity,
            high_diversity: self.high_diversity,
            exploring: self.exploring,
            reproduction: self.reproduction.with_survival(survival),
        }
    }

    /// Returns the reproduction that breeds the offspring.
    #[inline]
    pub fn reproduction(&self) -> &Reproduction<S, V> {
        &self.reproduction
    }
}

impl<M, S, V> EvolutionAlgorithm for DiversityGuidedGeneticAlgorithm<M, S, V>
where
    M: DiversityModel,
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
        self.exploring = false;
        self.model.start_run();
    }

    fn prepare_generation(&mut self, state: &RunState<M::Individual>) {
        let diversity = self.model.diversity(state.population());
        if self.exploring && diversity > self.high_diversity {
            self.exploring = false;
        } else if !self.exploring && diversity < self.low_diversity {
            self.exploring = true;
        }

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
            .breed_into(&self.model, state, offspring, self.rates(), rng)
    }
}
