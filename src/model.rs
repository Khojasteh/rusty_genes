use super::*;
use rayon::prelude::*;

/// The problem-specific representation, operators, and scoring rule used by an algorithm.
///
/// Implement this trait when the problem needs custom individuals, model state, or evaluation.
/// For a simple hashable genome, [`GenomeModel`] can instead compose the operations from closures.
/// The model describes how to combine (crossover), vary (mutation), refine (local search), repair,
/// and evaluate solutions. The algorithm decides when to apply these operations, for example
/// through [`Reproduction`].
///
/// The model is shared by the threads that breed new individuals in parallel, so it must be
/// [`Sync`].
pub trait EvolutionModel: Sync {
    /// The type of individual used by the model.
    type Individual: Individual;

    /// Whether lower or higher scores are better for this problem.
    ///
    /// The default is [`Objective::Maximize`]. Return [`Objective::Minimize`] to evaluate
    /// individuals directly in units such as cost, distance, or error, without negating or
    /// normalizing their scores. [`Evolution`] reads this when forming the initial population;
    /// the objective stays fixed for that run, including after [`prepare`](Self::prepare).
    fn objective(&self) -> Objective {
        Objective::Maximize
    }

    /// Returns the optional score at which a run has achieved its goal.
    ///
    /// Called once with the evaluated initial population, so goals may depend on the problem
    /// instance, such as a OneMax genome's length. The returned goal stays fixed for that run.
    /// The default is [`None`], leaving termination entirely to the limits and the progress
    /// callback of the [`Evolution`].
    ///
    /// A goal must be finite; a run panics otherwise. [`Evolution`] stops with
    /// [`StopReason::GoalReached`] before
    /// breeding another generation when the best score is at least the goal for maximization
    /// or at most the goal for minimization. The progress callback does not observe the
    /// generation that reaches the goal; the [`Outcome`] of the run holds it.
    fn goal_score(&self, _initial_population: &Population<Self::Individual>) -> Option<f64> {
        None
    }

    /// Combines two parents into a new candidate, which need not have an evaluated score.
    ///
    /// [`Reproduction`] calls this with distinct parent positions, then improves, repairs, and
    /// evaluates the candidate before its survival policy considers it. Use only `rng` for random choices
    /// when the run must be reproducible from its seed.
    fn crossover(
        &self,
        parent1: &Self::Individual,
        parent2: &Self::Individual,
        rng: &mut Rng,
    ) -> Self::Individual;

    /// Varies a candidate in place to explore solutions that crossover alone may not produce.
    ///
    /// The engine evaluates it afterward; its cached score may be stale during mutation. A
    /// mutation that depends on an operation that can fail, such as a call to a service, can
    /// leave the candidate unchanged when the operation fails; work whose failure must end the
    /// run belongs in [`evaluate`](Self::evaluate).
    fn mutate(&self, individual: &mut Self::Individual, rng: &mut Rng);

    /// Optionally refines a candidate by local search before its final evaluation.
    ///
    /// [`Reproduction`] calls this on every candidate, including copied parents, after any
    /// mutation. Its score may be stale or invalid at this point; a search that uses scores
    /// must evaluate its own trial solutions. The default leaves the candidate unchanged.
    fn improve(&self, _individual: &mut Self::Individual, _rng: &mut Rng) {}

    /// Restores problem constraints before a candidate is evaluated.
    ///
    /// The built-in algorithms repair every initial individual and every offspring. Offspring
    /// are repaired after mutation and local improvement. A repair may change the genome, so
    /// its cached score is not reliable until evaluation completes. The default does nothing.
    /// If a candidate cannot be repaired, evaluation can mark it invalid; an unavailable
    /// evaluator should instead return an error.
    fn repair(&self, _individual: &mut Self::Individual, _rng: &mut Rng) {}

    /// Computes and caches the score that [`Individual::score`] will return.
    ///
    /// Store the score in the problem's own units. Whether lower or higher scores are better
    /// is determined by [`objective`](Self::objective). An individual that is not a valid
    /// solution should be evaluated in a way that makes
    /// [`Individual::is_valid`] return [`false`].
    /// Use `rng` for stochastic scoring to keep a seeded run independent of thread scheduling.
    /// An infeasible solution can receive a non-finite score and still return `Ok(())`.
    ///
    /// # Errors
    /// Return an error when scoring cannot be performed, for example when a simulator fails.
    /// This aborts the run before the candidate population is committed.
    fn evaluate(
        &self,
        individual: &mut Self::Individual,
        rng: &mut Rng,
    ) -> Result<(), EvolutionError>;

    /// Evaluates one ordered batch of repaired individuals.
    ///
    /// The default calls [`evaluate`](Self::evaluate) in parallel, with an independent random
    /// stream per position. All calls complete; if several fail, the error at the lowest index
    /// is returned. An empty batch does no work and consumes no randomness.
    ///
    /// Override this for a serial simulator, a vectorized objective, or a batched service.
    /// Update scores in place and preserve each genome and its position in the [`Batch`].
    /// Offspring lineage refers to those positions. If a scoring backend returns results out
    /// of order, write them to their original positions. Both initialization and [`Reproduction`]
    /// use this hook, including single-candidate breeding.
    ///
    /// # Errors
    /// An error aborts the run before survival or population replacement. The supplied scratch
    /// individuals may have been partially evaluated; external evaluator effects are not
    /// rolled back. A custom override owns its error ordering and reproducibility contract.
    fn evaluate_batch(
        &self,
        batch: Batch<'_, Self::Individual>,
        rng: &mut Rng,
    ) -> Result<(), EvolutionError> {
        evaluate_individually(batch, rng, |individual, rng| self.evaluate(individual, rng))
    }

    /// Starts a new run, before its starting individuals are created.
    ///
    /// A model that adapts its own state during a run, such as in [`prepare`](Self::prepare),
    /// resets it here, so that every run starts as if the model were new. The algorithms of this
    /// library call this method from [`EvolutionAlgorithm::start_run`]. The default
    /// implementation performs no operation.
    fn start_run(&mut self) {}

    /// Prepares the model for breeding the next generation from the population of `state`.
    ///
    /// The algorithms of this library call this method once per generation, before breeding.
    /// Use this to adjust model settings, such as mutation strength, to the current population
    /// or progress. Surviving parents retain their cached scores: the built-in algorithms do not
    /// automatically reevaluate the population when model state changes. The default does nothing.
    fn prepare(&mut self, _state: &RunState<Self::Individual>) {}
}

/// Evaluates a batch in parallel with one stream per position and returns the first error in
/// input order after all evaluations finish.
#[inline]
pub(crate) fn evaluate_individually<I: Send>(
    mut batch: Batch<'_, I>,
    rng: &mut Rng,
    evaluate: impl Fn(&mut I, &mut Rng) -> Result<(), EvolutionError> + Sync,
) -> Result<(), EvolutionError> {
    if batch.is_empty() {
        return Ok(());
    }
    let streams = rng.split();
    let results = batch
        .par_iter_mut()
        .enumerate()
        .map(|(index, individual)| evaluate(individual, &mut streams.rng(index as u64)))
        .collect::<Vec<_>>();
    results.into_iter().collect()
}

/// An ordered batch of individuals that [`EvolutionModel::evaluate_batch`] scores.
///
/// A batch reads like a slice, through [`as_slice`](Self::as_slice), and gives mutable access to
/// each individual in its position, but it has no method that moves individuals between
/// positions, such as sorting or swapping. The engine relies on the positions to attach each
/// score to the parents of its candidate.
///
/// Mutable access allows an evaluator to replace or move individuals. Keep the original genomes
/// in their positions and write each score to the position of its genome.
///
/// # Example
/// ```
/// use rusty_genes::*;
///
/// let mut individuals = [ScoredGenome::new(3), ScoredGenome::new(4)];
/// let mut batch = Batch::new(&mut individuals);
/// // Read the whole batch, such as to build one request to a service.
/// let request = batch.iter().map(|individual| *individual.genome()).collect::<Vec<i32>>();
/// // Write each result in the position of its individual.
/// for (individual, result) in batch.iter_mut().zip(request) {
///     individual.set_score(f64::from(result * result));
/// }
/// assert_eq!(individuals.map(|individual| individual.score()), [9.0, 16.0]);
/// ```
///
/// A batch has no method that reorders it:
/// ```compile_fail,E0599
/// # use rusty_genes::*;
/// fn sort(mut batch: Batch<'_, ScoredGenome<i32>>) {
///     batch.sort_by_key(|individual| *individual.genome());
/// }
/// ```
#[derive(Debug)]
pub struct Batch<'a, I> {
    individuals: &'a mut [I],
}

impl<'a, I> Batch<'a, I> {
    /// Creates a batch of `individuals` in their order.
    #[inline]
    pub fn new(individuals: &'a mut [I]) -> Self {
        Self { individuals }
    }

    /// Returns the number of individuals in the batch.
    #[inline]
    pub fn len(&self) -> usize {
        self.individuals.len()
    }

    /// Returns [`true`] if the batch has no individuals.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.individuals.is_empty()
    }

    /// Returns the individuals in their order as a read-only slice.
    #[inline]
    pub fn as_slice(&self) -> &[I] {
        self.individuals
    }

    /// Returns the individuals in their order.
    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, I> {
        self.individuals.iter()
    }

    /// Returns the individual at `index`, or [`None`] if `index` is out of bounds, to update it
    /// in place.
    #[inline]
    pub fn get_mut(&mut self, index: usize) -> Option<&mut I> {
        self.individuals.get_mut(index)
    }

    /// Returns the individuals in their order, to update each in place.
    #[inline]
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, I> {
        self.individuals.iter_mut()
    }

    /// Returns the individuals in their order as a parallel iterator, to update each in place
    /// on several threads.
    #[inline]
    pub fn par_iter_mut(&mut self) -> impl IndexedParallelIterator<Item = &mut I>
    where
        I: Send,
    {
        self.individuals.par_iter_mut()
    }

    /// Returns a batch of the same individuals for a shorter time, such as to pass it to
    /// another model's [`evaluate_batch`](EvolutionModel::evaluate_batch) and read the scores
    /// afterwards.
    #[inline]
    pub fn reborrow(&mut self) -> Batch<'_, I> {
        Batch::new(self.individuals)
    }
}
