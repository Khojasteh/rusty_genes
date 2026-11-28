use super::*;
use std::sync::{Mutex, OnceLock, PoisonError};

/// Parent-selection rules for a population ordered from worst to best under its objective.
///
/// Tournament and rank-based rules depend only on ordering. Roulette-wheel and Boltzmann
/// selection derive weights from the numerical scores.
///
/// Every strategy gives individuals with equal scores equal chances of being selected.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum SelectionStrategy {
    /// The tournament selection strategy runs a "tournament" among a few individuals chosen at
    /// random from the population and selects the winner (the one with the best score). The
    /// parameter is the number of individuals in a tournament. See [`TournamentSelection`].
    Tournament(usize /* size */),

    /// Selects proportionally to score-derived weights, accounting for negative scores and
    /// minimization. See [`RouletteWheelSelection`].
    RouletteWheel,

    /// The Boltzmann selection strategy selects individuals with a probability that is a function
    /// of their score and a decreasing "temperature". The first parameter is the initial
    /// temperature, and the second one is the cooling rate. See [`BoltzmannSelection`].
    Boltzmann(f64 /* temperature */, f64 /* cooling rate */),

    /// The rank selection strategy selects individuals with a probability proportional to their
    /// rank in the population sorted from worst to best. See [`RankSelection`].
    Rank,

    /// The linear selection strategy selects individuals with a probability that is a linear
    /// function of their rank. The parameter is the selective pressure. See [`LinearSelection`].
    Linear(f64 /* selective pressure */),

    /// The elitist selection strategy selects uniformly among a top portion of the population.
    /// The parameter is the ratio of the population that is excluded from the selection. See
    /// [`ElitistSelection`].
    Elitist(f64 /* ratio */),
}

impl SelectionStrategy {
    /// Validates the parameters of the strategy.
    ///
    /// # Errors
    /// Returns [`EvolutionError::InvalidParameter`] if a parameter of the strategy is invalid.
    pub fn validate(&self) -> Result<(), EvolutionError> {
        match *self {
            Self::Tournament(size) => TournamentSelection::new(size).map(drop),
            Self::RouletteWheel | Self::Rank => Ok(()),
            Self::Boltzmann(temperature, cooling_rate) => {
                BoltzmannSelection::new(temperature, cooling_rate).map(drop)
            }
            Self::Linear(pressure) => LinearSelection::new(pressure).map(drop),
            Self::Elitist(ratio) => ElitistSelection::new(ratio).map(drop),
        }
    }

    /// Creates the selection mechanism of the strategy.
    ///
    /// # Errors
    /// Returns [`EvolutionError::InvalidParameter`] if a parameter of the strategy is invalid.
    pub fn create_selector<I: Individual>(
        &self,
    ) -> Result<Box<dyn SelectionMechanism<I>>, EvolutionError> {
        Ok(match *self {
            Self::Tournament(size) => Box::new(TournamentSelection::new(size)?),
            Self::RouletteWheel => Box::new(RouletteWheelSelection::new()),
            Self::Rank => Box::new(RankSelection::new()),
            Self::Linear(pressure) => Box::new(LinearSelection::new(pressure)?),
            Self::Elitist(ratio) => Box::new(ElitistSelection::new(ratio)?),
            Self::Boltzmann(temperature, cooling_rate) => {
                Box::new(BoltzmannSelection::new(temperature, cooling_rate)?)
            }
        })
    }
}

/// Builds a population-specific sampler for selecting parents.
///
/// A mechanism selects from a population through the [`Sampler`] it creates for that
/// population, which holds what the mechanism derives from the population, such as the
/// probability of selecting each individual.
///
/// The mechanism is part of algorithms that may be moved to other threads, so it must be
/// [`Send`] and [`Sync`].
/// Populations are ordered from worst to best. A custom mechanism comparing numerical scores
/// directly must respect [`Population::objective`].
pub trait SelectionMechanism<I: Individual>: Send + Sync {
    /// Creates a sampler that selects individuals of `population`, which is generation number
    /// `generation` of its run.
    ///
    /// The algorithms of this library create a sampler for each generation. A mechanism whose
    /// selection changes during a run, such as [`BoltzmannSelection`], changes it by
    /// `generation`, so a new run, which starts at generation zero, selects as if the mechanism
    /// were new.
    fn sampler<'a>(
        &'a self,
        population: &'a Population<I>,
        generation: usize,
    ) -> Box<dyn Sampler<'a, I> + 'a>;
}

/// Selects individuals of the population that a [`SelectionMechanism`] created it for.
///
/// The sampler is shared by the threads that breed offspring in parallel, so it must be [`Sync`].
pub trait Sampler<'a, I: Individual>: Sync {
    /// Returns the population the sampler selects from.
    fn population(&self) -> &'a Population<I>;

    /// Selects a parent, returning its index and the individual at that index.
    fn select(&self, rng: &mut Rng) -> (usize, &'a I);

    /// Selects an individual of the population other than the one at index `excluded`.
    ///
    /// Returns its index and reference, or [`None`] for a population of one individual.
    ///
    /// The other individuals are selected with the probabilities that
    /// [`select`](Sampler::select) gives them, in proportion, as if selecting until another
    /// individual is selected. If `select` gives none of them a chance, they are equally likely.
    /// The individuals of a population are distinct, so the selected individual differs from the
    /// excluded one. For populations of at least two individuals, an out-of-bounds `excluded`
    /// leaves the selection unrestricted, as in `select`.
    ///
    /// Built-in samplers override this method to sample that conditional distribution. The
    /// default for custom samplers approximates it by trying `select` up to three times, then
    /// falling back to a uniform choice among the other individuals.
    #[inline]
    fn select_other(&self, rng: &mut Rng, excluded: usize) -> Option<(usize, &'a I)> {
        let population = self.population();
        if population.len() < 2 {
            return None;
        }
        for _ in 0..SELECT_OTHER_TRIES {
            let (index, individual) = self.select(rng);
            if index != excluded {
                return Some((index, individual));
            }
        }
        let index = uniform_other(population.len(), excluded, rng);
        Some((index, &population[index]))
    }
}

/// The number of times that [`Sampler::select_other`] selects by default before it selects
/// uniformly among the other individuals.
const SELECT_OTHER_TRIES: usize = 3;

/// Returns a sampler of the indices in `range` of a population, which is never empty.
#[inline]
fn uniform_indices(range: std::ops::Range<usize>) -> UniformIndices {
    UniformIndices::new(range).expect("the range of selectable individuals is never empty")
}

/// Returns an index of `0..len` other than `excluded`, chosen uniformly. `len` must be at least
/// two.
#[inline]
fn uniform_other(len: usize, excluded: usize, rng: &mut Rng) -> usize {
    let index = rng.random_range(0..len - 1);
    if index < excluded { index } else { index + 1 }
}

/// Samples indices with probabilities proportional to non-negative weights.
///
/// Weights that are negative or not finite count as zero. If no weight is positive, every index
/// is equally likely.
struct WeightedIndex {
    cumulative_weights: Vec<f64>,
}

impl WeightedIndex {
    fn new(weights: impl Iterator<Item = f64>) -> Self {
        let mut largest: f64 = 0.0;
        let mut cumulative_weights = weights
            .map(|weight| {
                let weight = if weight > 0.0 && weight.is_finite() {
                    weight
                } else {
                    0.0
                };
                largest = largest.max(weight);
                weight
            })
            .collect::<Vec<_>>();
        if largest > 0.0 {
            let mut total = 0.0;
            for weight in &mut cumulative_weights {
                total += *weight / largest;
                *weight = total;
            }
        }
        Self { cumulative_weights }
    }

    fn sample(&self, rng: &mut Rng) -> usize {
        let len = self.cumulative_weights.len();
        let total = self.cumulative_weights.last().copied().unwrap_or(0.0);
        if total > 0.0 && total.is_finite() {
            let target = rng.random_f64() * total;
            let index = self.cumulative_weights.partition_point(|&c| c <= target);
            index.min(len - 1)
        } else {
            rng.random_range(0..len)
        }
    }

    /// Samples an index other than `excluded`, which must be one of at least two indices, with
    /// probabilities proportional to the weights of the other indices. If none of them has a
    /// positive weight, every other index is equally likely.
    fn sample_other(&self, rng: &mut Rng, excluded: usize) -> usize {
        let cumulative = &self.cumulative_weights;
        let len = cumulative.len();
        // The weights of the indices before the excluded one add up to `before`, and those of the
        // indices after it to `after`.
        let before = excluded
            .checked_sub(1)
            .map_or(0.0, |previous| cumulative[previous]);
        let end = cumulative[excluded];
        let total = cumulative[len - 1];
        let after = total - end;
        let others = before + after;
        if !(others > 0.0 && others.is_finite()) {
            return uniform_other(len, excluded, rng);
        }

        // The target is found among the weights before the excluded index, or else among those
        // after it, skipping the weight of the excluded index. When rounding puts the target at
        // the end of either part, the last index with a positive weight in that part is taken.
        let target = rng.random_f64() * others;
        if target < before || after <= 0.0 {
            let earlier = &cumulative[..excluded];
            let index = earlier.partition_point(|&c| c <= target);
            if index < excluded {
                index
            } else {
                earlier.partition_point(|&c| c < before)
            }
        } else {
            let later = &cumulative[excluded + 1..];
            let target = end + (target - before);
            let index = later.partition_point(|&c| c <= target);
            let index = if index < later.len() {
                index
            } else {
                later.partition_point(|&c| c < total)
            };
            excluded + 1 + index
        }
    }
}

/// Selects individuals of a population with probabilities proportional to weights.
struct WeightedSampler<'a, I: Individual> {
    population: &'a Population<I>,
    weights: WeightedIndex,
    without_fittest: Option<WeightedIndex>,
}

impl<'a, I: Individual> WeightedSampler<'a, I> {
    /// Creates a sampler whose weights are those of the individuals of `population`, in order.
    fn boxed(
        population: &'a Population<I>,
        weights: impl Iterator<Item = f64>,
    ) -> Box<dyn Sampler<'a, I> + 'a> {
        Box::new(Self {
            population,
            weights: WeightedIndex::new(weights),
            without_fittest: None,
        })
    }

    /// Creates a sampler from a weight builder that scales scores using the given slice.
    fn boxed_from_scores(
        population: &'a Population<I>,
        build_weights: impl Fn(&[I]) -> WeightedIndex,
    ) -> Box<dyn Sampler<'a, I> + 'a> {
        let fittest = population.len() - 1;
        let weights = build_weights(population);
        // If the remaining cumulative weight is subnormal or zero, the fittest score
        // has cost the other weights precision. Rescale those scores on their own.
        let without_fittest = (fittest > 1
            && weights.cumulative_weights[fittest - 1] < f64::MIN_POSITIVE)
            .then(|| build_weights(&population[..fittest]));
        Box::new(Self {
            population,
            weights,
            without_fittest,
        })
    }
}

impl<'a, I: Individual> Sampler<'a, I> for WeightedSampler<'a, I> {
    #[inline]
    fn population(&self) -> &'a Population<I> {
        self.population
    }

    #[inline]
    fn select(&self, rng: &mut Rng) -> (usize, &'a I) {
        let index = self.weights.sample(rng);
        (index, &self.population[index])
    }

    #[inline]
    fn select_other(&self, rng: &mut Rng, excluded: usize) -> Option<(usize, &'a I)> {
        if self.population.len() < 2 {
            return None;
        }
        if excluded >= self.population.len() {
            return Some(self.select(rng));
        }
        if excluded == self.population.len() - 1 {
            if let Some(weights) = &self.without_fittest {
                let index = weights.sample(rng);
                return Some((index, &self.population[index]));
            }
        }
        let index = self.weights.sample_other(rng, excluded);
        Some((index, &self.population[index]))
    }
}

/// Returns the mean position of the group of equal scores that each individual of `population`
/// belongs to, in the order of the population.
///
/// Averaging a weight that is linear in the position over each group gives the weight at this
/// position, so equal scores get equal weights while the total weight stays the same.
fn tied_positions<I: Individual>(population: &Population<I>) -> impl Iterator<Item = f64> + '_ {
    score_groups(population).flat_map(|group| {
        let mean = group.start as f64 + (group.len() - 1) as f64 / 2.0;
        std::iter::repeat_n(mean, group.len())
    })
}

/// Returns the probability of a tournament of `size` candidates selecting each individual of
/// `population`, in the order of the population.
///
/// The winner of a tournament is in the group of equal scores at the positions `start..end` when
/// every candidate is before `end` but not every one is before `start`, and the individuals of
/// the group are equally likely to win.
fn tournament_probabilities<I: Individual>(
    population: &[I],
    size: usize,
) -> impl Iterator<Item = f64> + '_ {
    let len = population.len() as f64;
    let all_before = move |position: usize| (position as f64 / len).powf(size as f64);
    // Each group starts where the group before it ends, so each power is computed once.
    let mut all_before_start = all_before(0);
    score_groups(population).flat_map(move |group| {
        let all_before_end = all_before(group.end);
        let probability = (all_before_end - all_before_start) / group.len() as f64;
        all_before_start = all_before_end;
        std::iter::repeat_n(probability, group.len())
    })
}

/// Returns the positions of each group of equal scores of `population`, in its order.
fn score_groups<I: Individual>(
    population: &[I],
) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
    let mut start = 0;
    population
        .chunk_by(|a, b| a.score() == b.score())
        .map(move |group| {
            let positions = start..start + group.len();
            start = positions.end;
            positions
        })
}

/// Selects the fittest of a fixed number of uniform draws with replacement.
///
/// The tournament selection method draws a fixed number of random candidates from the
/// population, with replacement, and selects the best candidate under its objective. Of
/// candidates with equal scores, the one drawn first wins, so individuals with equal scores
/// have equal chances.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TournamentSelection {
    size: usize,
}

impl TournamentSelection {
    /// Creates a new instance with the given tournament size.
    ///
    /// # Errors
    /// Returns [`EvolutionError::InvalidParameter`] if `size` is zero.
    pub fn new(size: usize) -> Result<Self, EvolutionError> {
        Self::check_size(size)?;
        Ok(Self { size })
    }

    /// Gets the tournament size.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Sets the tournament size.
    ///
    /// # Errors
    /// Returns [`EvolutionError::InvalidParameter`] if `size` is zero.
    pub fn set_size(&mut self, size: usize) -> Result<(), EvolutionError> {
        Self::check_size(size)?;
        self.size = size;
        Ok(())
    }

    fn check_size(size: usize) -> Result<(), EvolutionError> {
        if size == 0 {
            return Err(EvolutionError::invalid_parameter(
                "tournament size",
                "must be positive",
            ));
        }
        Ok(())
    }
}

impl<I: Individual> SelectionMechanism<I> for TournamentSelection {
    #[inline]
    fn sampler<'a>(
        &'a self,
        population: &'a Population<I>,
        _: usize,
    ) -> Box<dyn Sampler<'a, I> + 'a> {
        Box::new(TournamentSampler {
            population,
            size: self.size,
            indices: uniform_indices(0..population.len()),
            probabilities: OnceLock::new(),
            without_fittest: OnceLock::new(),
        })
    }
}

/// The sampler of a [`TournamentSelection`].
struct TournamentSampler<'a, I: Individual> {
    population: &'a Population<I>,
    size: usize,
    indices: UniformIndices,
    // The probability of each individual winning a tournament, computed when another individual
    // is first selected.
    probabilities: OnceLock<WeightedIndex>,
    // Conditioning on the sole fittest individual not winning keeps the other probabilities
    // representable even when their unconditional probabilities underflow.
    without_fittest: OnceLock<WeightedIndex>,
}

impl<'a, I: Individual> Sampler<'a, I> for TournamentSampler<'a, I> {
    #[inline]
    fn population(&self) -> &'a Population<I> {
        self.population
    }

    #[inline]
    fn select(&self, rng: &mut Rng) -> (usize, &'a I) {
        let population = self.population;
        let objective = population.objective();
        let mut winner = self.indices.sample(rng);
        for _ in 1..self.size {
            let index = self.indices.sample(rng);
            if objective.is_fitter(population[index].score(), population[winner].score()) {
                winner = index;
            }
        }
        (winner, &population[winner])
    }

    fn select_other(&self, rng: &mut Rng, excluded: usize) -> Option<(usize, &'a I)> {
        let population = self.population;
        if population.len() < 2 {
            return None;
        }
        if excluded >= population.len() {
            return Some(self.select(rng));
        }
        if excluded == population.len() - 1
            && population[excluded - 1].score() != population[excluded].score()
        {
            // The sole fittest individual loses exactly when no draw selects it. Conditional
            // on that event, each draw is uniform among the remaining individuals.
            let probabilities = self.without_fittest.get_or_init(|| {
                WeightedIndex::new(tournament_probabilities(&population[..excluded], self.size))
            });
            let index = probabilities.sample(rng);
            return Some((index, &population[index]));
        }
        // Repeating tournaments until another individual wins can take many of them when the
        // excluded one wins most, so the other individual is drawn by the chances of winning.
        let probabilities = self
            .probabilities
            .get_or_init(|| WeightedIndex::new(tournament_probabilities(population, self.size)));
        let index = probabilities.sample_other(rng, excluded);
        Some((index, &population[index]))
    }
}

/// Selects proportionally to non-negative weights derived from scores and the objective.
///
/// Score-proportionate selection is defined for non-negative scores only. If the
/// population has a negative score, the scores are shifted by the lowest one, so the
/// probabilities become proportional to the distance from the least fit individual, which is
/// never selected unless all individuals have the same score. If all weights are zero, every
/// individual is equally likely to be selected.
/// Differences are formed before scaling to preserve nearby scores. When their range would
/// overflow, scores are halved first. Weights are scaled before summing to avoid overflow.
/// For minimization the same rule is applied to the negated scores internally: weights are
/// proportional to `max(0, maximum score) - score`. Stored scores are unchanged.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RouletteWheelSelection;

impl RouletteWheelSelection {
    /// Creates a new instance.
    pub fn new() -> Self {
        Self
    }
}

impl<I: Individual> SelectionMechanism<I> for RouletteWheelSelection {
    #[inline]
    fn sampler<'a>(
        &'a self,
        population: &'a Population<I>,
        _: usize,
    ) -> Box<dyn Sampler<'a, I> + 'a> {
        let objective = population.objective();
        let offset = objective.as_maximized(population[0].score()).min(0.0);
        WeightedSampler::boxed_from_scores(population, |individuals| {
            let best = objective.as_maximized(individuals[individuals.len() - 1].score());
            let factor = if (best - offset).is_infinite() {
                0.5
            } else {
                1.0
            };
            WeightedIndex::new(individuals.iter().map(|individual| {
                objective.as_maximized(individual.score()) * factor - offset * factor
            }))
        })
    }
}

/// Selects by exponentially weighted scores at a generation-dependent temperature.
///
/// In Boltzmann selection, the probability of selecting an individual with score `f` is
/// proportional to `exp(f / T)`, where `T` is the temperature. A high temperature makes the
/// probabilities more uniform, which encourages exploration, while a low temperature favors the
/// fittest individuals, which encourages exploitation.
/// For minimization probabilities are proportional to `exp(-f / T)`, using the score in its
/// original units. The temperature therefore has the same units as the score.
///
/// A population of generation zero, the first of a run, is selected from at the initial
/// temperature, and the temperature is multiplied by the cooling rate once for each later
/// generation, bounded to the positive finite `f64` range. Weights are scaled relative to
/// the fittest individual. If excluding that individual leaves weights too small to sample
/// accurately, selection recomputes them relative to the fittest remaining individual.
#[derive(Debug)]
pub struct BoltzmannSelection {
    initial_temperature: f64,
    cooling_rate: f64,
    // The last generation whose temperature was computed, and that temperature, from which the
    // temperature of the next generation takes one cooling step.
    cooled: Mutex<(usize, f64)>,
}

impl BoltzmannSelection {
    /// Starts at `temperature` in score units, multiplying it by `cooling_rate` per generation.
    ///
    /// Both values must be positive and finite. A cooling rate below 1 cools, 1 keeps the
    /// temperature fixed, and a value above 1 heats the selection towards uniform probabilities.
    ///
    /// # Errors
    /// Returns [`EvolutionError::InvalidParameter`] if a parameter is invalid.
    pub fn new(temperature: f64, cooling_rate: f64) -> Result<Self, EvolutionError> {
        Self::check_positive("temperature", temperature)?;
        Self::check_positive("cooling rate", cooling_rate)?;
        Ok(Self {
            initial_temperature: temperature,
            cooling_rate,
            cooled: Mutex::new((0, temperature)),
        })
    }

    /// Gets the initial temperature, at which a population of generation zero is selected from.
    pub fn initial_temperature(&self) -> f64 {
        self.initial_temperature
    }

    /// Returns the initial temperature cooled once for each step to `generation`.
    ///
    /// Repeated calls for the same generation do not cool again. Asking for an earlier
    /// generation recomputes from the initial temperature; results are bounded to positive,
    /// finite `f64` values even after underflow or overflow.
    pub fn temperature_at(&self, generation: usize) -> f64 {
        let mut cooled = self.cooled.lock().unwrap_or_else(PoisonError::into_inner);
        if generation < cooled.0 {
            *cooled = (0, self.initial_temperature);
        }
        while cooled.0 < generation {
            cooled.1 = (cooled.1 * self.cooling_rate).clamp(f64::from_bits(1), f64::MAX);
            cooled.0 += 1;
        }
        cooled.1
    }

    /// Gets the cooling rate.
    pub fn cooling_rate(&self) -> f64 {
        self.cooling_rate
    }

    /// Sets the cooling rate.
    ///
    /// # Errors
    /// Returns [`EvolutionError::InvalidParameter`] if `cooling_rate` is not positive and finite.
    pub fn set_cooling_rate(&mut self, cooling_rate: f64) -> Result<(), EvolutionError> {
        Self::check_positive("cooling rate", cooling_rate)?;
        self.cooling_rate = cooling_rate;
        *self
            .cooled
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner) = (0, self.initial_temperature);
        Ok(())
    }

    fn check_positive(name: &'static str, value: f64) -> Result<(), EvolutionError> {
        if value > 0.0 && value.is_finite() {
            Ok(())
        } else {
            Err(EvolutionError::invalid_parameter(
                name,
                "must be positive and finite",
            ))
        }
    }
}

/// A copy starts from the same parameters.
impl Clone for BoltzmannSelection {
    fn clone(&self) -> Self {
        Self {
            initial_temperature: self.initial_temperature,
            cooling_rate: self.cooling_rate,
            cooled: Mutex::new((0, self.initial_temperature)),
        }
    }
}

/// Instances are equal when their parameters are equal.
impl PartialEq for BoltzmannSelection {
    fn eq(&self, other: &Self) -> bool {
        self.initial_temperature == other.initial_temperature
            && self.cooling_rate == other.cooling_rate
    }
}

impl<I: Individual> SelectionMechanism<I> for BoltzmannSelection {
    #[inline]
    fn sampler<'a>(
        &'a self,
        population: &'a Population<I>,
        generation: usize,
    ) -> Box<dyn Sampler<'a, I> + 'a> {
        // Subtracting the best score gives non-positive exponents in either direction.
        let temperature = self.temperature_at(generation);
        let objective = population.objective();
        WeightedSampler::boxed_from_scores(population, |individuals| {
            let best = objective.as_maximized(individuals[individuals.len() - 1].score());
            WeightedIndex::new(individuals.iter().map(|individual| {
                let score = objective.as_maximized(individual.score());
                let difference = score - best;
                let exponent = if difference.is_finite() {
                    difference / temperature
                } else {
                    score / temperature - best / temperature
                };
                exponent.exp()
            }))
        })
    }
}

/// Selects proportionally to fitness rank, sharing tied ranks equally.
///
/// In rank selection, the probability of selecting an individual is proportional to its rank
/// in the population sorted by score, where the least fit individual has rank 1 and the
/// fittest has rank `n`. Individuals with equal scores share the average of their ranks.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RankSelection;

impl RankSelection {
    /// Creates a new instance.
    pub fn new() -> Self {
        Self
    }
}

impl<I: Individual> SelectionMechanism<I> for RankSelection {
    #[inline]
    fn sampler<'a>(
        &'a self,
        population: &'a Population<I>,
        _: usize,
    ) -> Box<dyn Sampler<'a, I> + 'a> {
        // The population is sorted from worst to best, so the rank is the position plus one.
        WeightedSampler::boxed(
            population,
            tied_positions(population).map(|position| position + 1.0),
        )
    }
}

/// Selects uniformly from the fittest portion, sharing chances across a boundary tie.
///
/// Elitist selection excludes the least fit portion of the population, given by the ratio, and
/// selects uniformly among the remaining, fittest individuals. At least the fittest individual
/// always remains selectable. When individuals with equal scores are on both sides of the
/// excluded portion, they share the chances of those among them that remain, so each of them is
/// selectable with an equal, reduced chance.
///
/// A high exclusion ratio leaves fewer distinct parents selectable through
/// [`Sampler::select`]; [`Sampler::select_other`] still supplies a different parent when possible.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElitistSelection {
    ratio: f64,
}

impl ElitistSelection {
    /// Creates a new instance.
    ///
    /// # Errors
    /// Returns [`EvolutionError::InvalidParameter`] if `ratio` is not between 0.0 (inclusive)
    /// and 1.0 (exclusive).
    pub fn new(ratio: f64) -> Result<Self, EvolutionError> {
        check_ratio("elitist selection ratio", ratio)?;
        Ok(Self { ratio })
    }

    /// Gets the ratio of the population that is excluded from the selection.
    pub fn ratio(&self) -> f64 {
        self.ratio
    }

    /// Sets the ratio of the population that is excluded from the selection, which takes
    /// effect from the next population.
    ///
    /// # Errors
    /// Returns [`EvolutionError::InvalidParameter`] if `ratio` is not between 0.0 (inclusive)
    /// and 1.0 (exclusive).
    pub fn set_ratio(&mut self, ratio: f64) -> Result<(), EvolutionError> {
        check_ratio("elitist selection ratio", ratio)?;
        self.ratio = ratio;
        Ok(())
    }
}

impl<I: Individual> SelectionMechanism<I> for ElitistSelection {
    #[inline]
    fn sampler<'a>(
        &'a self,
        population: &'a Population<I>,
        _: usize,
    ) -> Box<dyn Sampler<'a, I> + 'a> {
        let selection_bound = interpolate_usize(0, population.len(), self.ratio);
        let (tied_start, tied_end) = if selection_bound > 0 {
            let previous_score = population[selection_bound - 1].score();
            let score = population[selection_bound].score();
            if previous_score == score {
                (
                    population[..selection_bound]
                        .partition_point(|individual| individual.score() != score),
                    selection_bound
                        + population[selection_bound..]
                            .partition_point(|individual| individual.score() == score),
                )
            } else {
                (selection_bound, selection_bound)
            }
        } else {
            (selection_bound, selection_bound)
        };
        Box::new(ElitistSampler {
            population,
            indices: uniform_indices(selection_bound..population.len()),
            tied_start,
            tied_end,
        })
    }
}

/// The sampler of an [`ElitistSelection`].
struct ElitistSampler<'a, I: Individual> {
    population: &'a Population<I>,
    indices: UniformIndices,
    // The positions of the individuals whose score equals the score at the selection bound,
    // when some of them are below the bound; otherwise both are the bound.
    tied_start: usize,
    tied_end: usize,
}

impl<'a, I: Individual> Sampler<'a, I> for ElitistSampler<'a, I> {
    #[inline]
    fn population(&self) -> &'a Population<I> {
        self.population
    }

    #[inline]
    fn select(&self, rng: &mut Rng) -> (usize, &'a I) {
        let mut index = self.indices.sample(rng);
        // A selectable individual tied with excluded ones stands for any of them.
        if index < self.tied_end {
            index = rng.random_range(self.tied_start..self.tied_end);
        }
        (index, &self.population[index])
    }

    fn select_other(&self, rng: &mut Rng, excluded: usize) -> Option<(usize, &'a I)> {
        let len = self.population.len();
        if len < 2 {
            return None;
        }
        // The individuals from `tied_start` on are selectable. When the excluded one is the only
        // one, the others are equally likely; otherwise, it is selected at most half of the time,
        // so selecting until another individual is selected takes at most two selections on
        // average.
        if self.tied_start == len - 1 && excluded == len - 1 {
            let index = uniform_other(len, excluded, rng);
            return Some((index, &self.population[index]));
        }
        loop {
            let selected = self.select(rng);
            if selected.0 != excluded {
                return Some(selected);
            }
        }
    }
}

/// Selects by a linear rank weight controlled by selective pressure in `[1, 2]`.
///
/// Linear selection is a variant of rank selection in which the selection probability is a
/// linear function of the rank, controlled by the selective pressure `s` between 1.0 and 2.0,
/// inclusive. The fittest individual is `s` times as likely to be selected as an average
/// individual, and the least fit one is `2 - s` times as likely. A pressure of 1.0 selects
/// uniformly, and higher values result in stronger selection pressure. Individuals with equal
/// scores share the average of their probabilities.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearSelection {
    pressure: f64,
}

impl LinearSelection {
    /// Creates a new instance with the given selective pressure.
    ///
    /// # Errors
    /// Returns [`EvolutionError::InvalidParameter`] if `pressure` is not between 1.0 and 2.0,
    /// inclusive.
    pub fn new(pressure: f64) -> Result<Self, EvolutionError> {
        Self::check_pressure(pressure)?;
        Ok(Self { pressure })
    }

    /// Gets the selective pressure.
    pub fn pressure(&self) -> f64 {
        self.pressure
    }

    /// Sets the selective pressure, which takes effect from the next population.
    ///
    /// # Errors
    /// Returns [`EvolutionError::InvalidParameter`] if `pressure` is not between 1.0 and 2.0,
    /// inclusive.
    pub fn set_pressure(&mut self, pressure: f64) -> Result<(), EvolutionError> {
        Self::check_pressure(pressure)?;
        self.pressure = pressure;
        Ok(())
    }

    fn check_pressure(pressure: f64) -> Result<(), EvolutionError> {
        if (1.0..=2.0).contains(&pressure) {
            Ok(())
        } else {
            Err(EvolutionError::invalid_parameter(
                "selective pressure",
                "must be between 1.0 and 2.0, inclusive",
            ))
        }
    }
}

impl<I: Individual> SelectionMechanism<I> for LinearSelection {
    #[inline]
    fn sampler<'a>(
        &'a self,
        population: &'a Population<I>,
        _: usize,
    ) -> Box<dyn Sampler<'a, I> + 'a> {
        // The population is sorted from worst to best.
        let n = population.len();
        let last = n.saturating_sub(1).max(1) as f64;
        let s = self.pressure;
        WeightedSampler::boxed(
            population,
            tied_positions(population)
                .map(move |position| (2.0 - s) + 2.0 * (s - 1.0) * position / last),
        )
    }
}
