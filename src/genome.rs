use crate::{
    Batch, EvolutionError, EvolutionModel, Individual, InvalidParameter, Objective, Population,
    Rng, check_finite, model::evaluate_individually,
};
use rayon::prelude::*;
use std::{
    hash::{Hash, Hasher},
    iter::FusedIterator,
    marker::PhantomData,
    ops::Index,
};

/// A genome and its cached scalar evaluation.
///
/// Equality and hashing use only the genome, so evaluating a solution does not change its
/// identity. New genomes have no valid score. Mutable access through [`genome_mut`](Self::genome_mut)
/// invalidates the cached score before returning the genome.
///
/// `G` can be a string, collection, tree, or application-specific structure. To use this wrapper
/// as an [`Individual`], the genome must implement `Clone`, `PartialEq`, `Hash`, `Send`, and `Sync`.
/// Use [`GenomeModel`] to supply its evaluation and variation through closures.
#[derive(Debug, Clone)]
pub struct ScoredGenome<G> {
    genome: G,
    score: f64,
}

impl<G> ScoredGenome<G> {
    /// Wraps an unevaluated genome. Its score is NaN until [`set_score`](Self::set_score) is called.
    pub fn new(genome: G) -> Self {
        Self {
            genome,
            score: f64::NAN,
        }
    }

    /// Borrows the solution without changing its cached evaluation.
    pub fn genome(&self) -> &G {
        &self.genome
    }

    /// Invalidates the cached evaluation, then borrows the solution for modification.
    ///
    /// The score becomes NaN even if the caller ultimately leaves the genome unchanged.
    pub fn genome_mut(&mut self) -> &mut G {
        self.score = f64::NAN;
        &mut self.genome
    }

    /// Stores an evaluation in the model's units.
    ///
    /// A non-finite score makes this individual invalid and excludes it from populations.
    pub fn set_score(&mut self, score: f64) {
        self.score = score;
    }

    /// Takes the solution, discarding its cached evaluation.
    pub fn into_genome(self) -> G {
        self.genome
    }
}

impl<G> From<G> for ScoredGenome<G> {
    fn from(genome: G) -> Self {
        Self::new(genome)
    }
}

impl<G: PartialEq> PartialEq for ScoredGenome<G> {
    fn eq(&self, other: &Self) -> bool {
        self.genome == other.genome
    }
}

impl<G: Eq> Eq for ScoredGenome<G> {}

impl<G: Hash> Hash for ScoredGenome<G> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.genome.hash(state);
    }
}

impl<G: Clone + PartialEq + Hash + Send + Sync> Individual for ScoredGenome<G> {
    fn score(&self) -> f64 {
        self.score
    }
}

/// An evolutionary model composed from operations on a genome.
///
/// The evaluator returns a score in the problem's own units. Crossover creates a genome, mutation
/// modifies one, and an optional repair operation restores problem-specific constraints before
/// evaluation. [`ScoredGenome`] owns the cached score and invalidates it whenever the genome may
/// change.
///
/// [`new`](Self::new) takes an evaluator that scores one genome, which the model calls in
/// parallel for a batch. [`batched`](Self::batched) takes one that scores a whole batch in a
/// single call, such as a vectorized objective or a batched service.
///
/// Closures may borrow problem data; they need not be `'static`. They must be `Sync` because the
/// engine may call them in parallel. Use only the supplied [`Rng`] for random choices when seeded
/// reproducibility is required. Stateful adaptation, custom validity, and specialized batch
/// evaluation can be implemented directly through [`EvolutionModel`].
///
/// # Example
/// A binary problem can provide its objective and operators without defining an individual type.
/// ```
/// use rusty_genes::*;
///
/// let weights = [2.0, 3.0];
/// let model = GenomeModel::new(
///     |genes: &Vec<bool>, _rng: &mut Rng| {
///         Ok(genes.iter().zip(weights).filter_map(|(&on, weight)| on.then_some(weight)).sum())
///     },
///     |first: &Vec<bool>, _second: &Vec<bool>, _rng: &mut Rng| first.clone(),
///     |genes: &mut Vec<bool>, rng: &mut Rng| {
///         if !genes.is_empty() {
///             let index = rng.random_range(0..genes.len());
///             genes[index] = !genes[index];
///         }
///     },
/// );
/// let mut candidate = ScoredGenome::new(vec![false, true]);
/// model.evaluate(&mut candidate, &mut Rng::from_seed(7))?;
/// assert_eq!(candidate.score(), 3.0);
/// # Ok::<(), EvolutionError>(())
/// ```
pub struct GenomeModel<G, E, C, M, R = fn(&mut G, &mut Rng)> {
    evaluate: E,
    crossover: C,
    mutation: M,
    repair: R,
    objective: Objective,
    goal: Option<f64>,
    genome: PhantomData<fn() -> G>,
}

impl<G, E, C, M> GenomeModel<G, E, C, M>
where
    E: Fn(&G, &mut Rng) -> Result<f64, EvolutionError> + Sync,
    C: Fn(&G, &G, &mut Rng) -> G + Sync,
    M: Fn(&mut G, &mut Rng) + Sync,
{
    /// Composes a maximizing model with no goal score and no repair operation, which scores
    /// each genome by `evaluate`.
    ///
    /// Evaluation errors propagate to the caller of the evolution run. To reject a candidate
    /// without aborting a run, return a non-finite score such as `Ok(f64::NAN)`. The model
    /// invalidates the cached score of each genome before scoring it, so a failed evaluation
    /// leaves no old valid score.
    pub fn new(evaluate: E, crossover: C, mutation: M) -> Self {
        Self {
            evaluate,
            crossover,
            mutation,
            repair: |_, _| {},
            objective: Objective::Maximize,
            goal: None,
            genome: PhantomData,
        }
    }
}

impl<G, F, C, M> GenomeModel<G, BatchEvaluator<F>, C, M>
where
    F: Fn(Genomes<'_, G>, &mut [f64], &mut Rng) -> Result<(), EvolutionError> + Sync,
    C: Fn(&G, &G, &mut Rng) -> G + Sync,
    M: Fn(&mut G, &mut Rng) + Sync,
{
    /// Composes a maximizing model with no goal score and no repair operation, which scores
    /// each batch of genomes in one call of `evaluate_batch`.
    ///
    /// `evaluate_batch` receives the [`Genomes`] of a batch in order, read in place without
    /// copying, and a slice of as many scores, each NaN until it is set. Set the score at each
    /// position to the score of the genome at that position. A score left NaN, or set to another
    /// non-finite value, rejects its genome without aborting the run. The genomes cannot be
    /// changed or reordered, so each score stays with its candidate. The model scores a single
    /// genome as a batch of one.
    ///
    /// An error from `evaluate_batch` propagates to the caller of the evolution run. A failed
    /// batch leaves the cached scores of its genomes as they were.
    ///
    /// # Example
    /// ```
    /// use rusty_genes::*;
    ///
    /// let model = GenomeModel::batched(
    ///     |genomes: Genomes<'_, Vec<i32>>, scores: &mut [f64], _rng: &mut Rng| {
    ///         for (genome, score) in genomes.iter().zip(scores) {
    ///             *score = genome.iter().sum::<i32>().into();
    ///         }
    ///         Ok(())
    ///     },
    ///     |first: &Vec<i32>, _second: &Vec<i32>, _rng: &mut Rng| first.clone(),
    ///     |genes: &mut Vec<i32>, _rng: &mut Rng| genes.reverse(),
    /// );
    /// let mut candidates = [ScoredGenome::new(vec![1, 2]), ScoredGenome::new(vec![3])];
    /// model.evaluate_batch(Batch::new(&mut candidates), &mut Rng::from_seed(7))?;
    /// assert_eq!(candidates.map(|candidate| candidate.score()), [3.0, 3.0]);
    /// # Ok::<(), EvolutionError>(())
    /// ```
    pub fn batched(evaluate_batch: F, crossover: C, mutation: M) -> Self {
        Self {
            evaluate: BatchEvaluator(evaluate_batch),
            crossover,
            mutation,
            repair: |_, _| {},
            objective: Objective::Maximize,
            goal: None,
            genome: PhantomData,
        }
    }
}

impl<G, E, C, M, R> GenomeModel<G, E, C, M, R> {
    /// Chooses whether lower or higher evaluations are better, preserving their original units.
    pub fn with_objective(mut self, objective: Objective) -> Self {
        self.objective = objective;
        self
    }

    /// Stops runs when their best evaluation reaches or passes this score in the chosen direction.
    ///
    /// # Errors
    /// Returns [`InvalidParameter`] if `goal` is not finite.
    pub fn with_goal(mut self, goal: f64) -> Result<Self, InvalidParameter> {
        check_finite("goal", goal)?;
        self.goal = Some(goal);
        Ok(self)
    }

    /// Supplies an operation that restores genome constraints before evaluation.
    ///
    /// Repair receives mutable access and therefore invalidates the cached evaluation. It may
    /// borrow problem data under the same rules as the other model operations.
    pub fn with_repair<T>(self, repair: T) -> GenomeModel<G, E, C, M, T>
    where
        T: Fn(&mut G, &mut Rng) + Sync,
    {
        GenomeModel {
            evaluate: self.evaluate,
            crossover: self.crossover,
            mutation: self.mutation,
            repair,
            objective: self.objective,
            goal: self.goal,
            genome: PhantomData,
        }
    }
}

impl<G, E, C, M, R> EvolutionModel for GenomeModel<G, E, C, M, R>
where
    G: Clone + PartialEq + Hash + Send + Sync,
    E: GenomeEvaluation<G>,
    C: Fn(&G, &G, &mut Rng) -> G + Sync,
    M: Fn(&mut G, &mut Rng) + Sync,
    R: Fn(&mut G, &mut Rng) + Sync,
{
    type Individual = ScoredGenome<G>;

    fn objective(&self) -> Objective {
        self.objective
    }

    fn goal_score(&self, _initial_population: &Population<Self::Individual>) -> Option<f64> {
        self.goal
    }

    fn crossover(
        &self,
        parent1: &Self::Individual,
        parent2: &Self::Individual,
        rng: &mut Rng,
    ) -> Self::Individual {
        ScoredGenome::new((self.crossover)(parent1.genome(), parent2.genome(), rng))
    }

    fn mutate(&self, individual: &mut Self::Individual, rng: &mut Rng) {
        (self.mutation)(individual.genome_mut(), rng);
    }

    fn repair(&self, individual: &mut Self::Individual, rng: &mut Rng) {
        (self.repair)(individual.genome_mut(), rng);
    }

    fn evaluate(
        &self,
        individual: &mut Self::Individual,
        rng: &mut Rng,
    ) -> Result<(), EvolutionError> {
        individual.score = f64::NAN;
        let score = self.evaluate.evaluate(individual, rng)?;
        individual.set_score(score);
        Ok(())
    }

    fn evaluate_batch(
        &self,
        batch: Batch<'_, Self::Individual>,
        rng: &mut Rng,
    ) -> Result<(), EvolutionError> {
        self.evaluate.evaluate_batch(batch, rng)
    }
}

/// How a [`GenomeModel`] scores its genomes: by a closure that scores one genome,
/// `Fn(&G, &mut Rng) -> Result<f64, EvolutionError>`, as [`GenomeModel::new`] takes, or by a
/// [`BatchEvaluator`], as [`GenomeModel::batched`] creates.
///
/// This trait is implemented only for these types.
pub trait GenomeEvaluation<G>: sealed::GenomeEvaluation<G> + Sync {}

impl<G: Send + Sync, F> GenomeEvaluation<G> for F where
    F: Fn(&G, &mut Rng) -> Result<f64, EvolutionError> + Sync
{
}

impl<G, F> GenomeEvaluation<G> for BatchEvaluator<F> where
    F: Fn(Genomes<'_, G>, &mut [f64], &mut Rng) -> Result<(), EvolutionError> + Sync
{
}

/// The evaluator of a [`GenomeModel`] created by [`GenomeModel::batched`], which scores a batch
/// of genomes in one call.
#[derive(Debug, Clone, Copy)]
pub struct BatchEvaluator<F>(F);

/// The genomes of a batch in order, which the evaluator of [`GenomeModel::batched`] reads.
///
/// The genomes are read in place, without copying, and cannot be changed or reordered.
/// Index a genome by its position, or iterate over them, in order or in parallel.
///
/// # Example
/// ```
/// use rusty_genes::*;
///
/// let candidates = [ScoredGenome::new(2), ScoredGenome::new(5)];
/// let genomes = Genomes::new(&candidates);
/// assert_eq!((genomes.len(), genomes[1]), (2, 5));
/// assert_eq!(genomes.iter().sum::<i32>(), 7);
/// ```
#[derive(Debug)]
pub struct Genomes<'a, G> {
    individuals: &'a [ScoredGenome<G>],
}

impl<G> Clone for Genomes<'_, G> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<G> Copy for Genomes<'_, G> {}

impl<'a, G> Genomes<'a, G> {
    /// Creates a view of the genomes of `individuals` in their order.
    #[inline]
    pub fn new(individuals: &'a [ScoredGenome<G>]) -> Self {
        Self { individuals }
    }

    /// Returns the number of genomes.
    #[inline]
    pub fn len(&self) -> usize {
        self.individuals.len()
    }

    /// Returns [`true`] if there are no genomes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.individuals.is_empty()
    }

    /// Returns the genome at `index`, or [`None`] if `index` is out of bounds.
    #[inline]
    pub fn get(&self, index: usize) -> Option<&'a G> {
        self.individuals.get(index).map(ScoredGenome::genome)
    }

    /// Returns the genomes in their order.
    #[inline]
    pub fn iter(&self) -> GenomesIter<'a, G> {
        GenomesIter(self.individuals.iter())
    }

    /// Returns the genomes in their order as a parallel iterator, such as to zip them with the
    /// scores of the batch.
    #[inline]
    pub fn par_iter(&self) -> impl IndexedParallelIterator<Item = &'a G>
    where
        G: Sync,
    {
        self.individuals.par_iter().map(ScoredGenome::genome)
    }
}

impl<G> Index<usize> for Genomes<'_, G> {
    type Output = G;

    /// Returns the genome at `index`.
    ///
    /// # Panics
    /// Panics if `index` is out of bounds.
    #[inline]
    fn index(&self, index: usize) -> &G {
        self.individuals[index].genome()
    }
}

impl<'a, G> IntoIterator for Genomes<'a, G> {
    type Item = &'a G;
    type IntoIter = GenomesIter<'a, G>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// An iterator over [`Genomes`] in their order.
#[derive(Debug, Clone)]
pub struct GenomesIter<'a, G>(std::slice::Iter<'a, ScoredGenome<G>>);

impl<'a, G> Iterator for GenomesIter<'a, G> {
    type Item = &'a G;

    #[inline]
    fn next(&mut self) -> Option<&'a G> {
        self.0.next().map(ScoredGenome::genome)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}

impl<G> DoubleEndedIterator for GenomesIter<'_, G> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.0.next_back().map(ScoredGenome::genome)
    }
}

impl<G> ExactSizeIterator for GenomesIter<'_, G> {}

impl<G> FusedIterator for GenomesIter<'_, G> {}

mod sealed {
    use super::*;

    pub trait GenomeEvaluation<G> {
        /// Returns the score of the genome of `individual`.
        fn evaluate(
            &self,
            individual: &ScoredGenome<G>,
            rng: &mut Rng,
        ) -> Result<f64, EvolutionError>;

        /// Scores `batch` in order, as [`EvolutionModel::evaluate_batch`] does.
        fn evaluate_batch(
            &self,
            batch: Batch<'_, ScoredGenome<G>>,
            rng: &mut Rng,
        ) -> Result<(), EvolutionError>;
    }

    impl<G: Send + Sync, F> GenomeEvaluation<G> for F
    where
        F: Fn(&G, &mut Rng) -> Result<f64, EvolutionError> + Sync,
    {
        fn evaluate(
            &self,
            individual: &ScoredGenome<G>,
            rng: &mut Rng,
        ) -> Result<f64, EvolutionError> {
            self(individual.genome(), rng)
        }

        fn evaluate_batch(
            &self,
            batch: Batch<'_, ScoredGenome<G>>,
            rng: &mut Rng,
        ) -> Result<(), EvolutionError> {
            evaluate_individually(batch, rng, |individual, rng| {
                individual.score = f64::NAN;
                let score = self(individual.genome(), rng)?;
                individual.set_score(score);
                Ok(())
            })
        }
    }

    impl<G, F> GenomeEvaluation<G> for BatchEvaluator<F>
    where
        F: Fn(Genomes<'_, G>, &mut [f64], &mut Rng) -> Result<(), EvolutionError> + Sync,
    {
        fn evaluate(
            &self,
            individual: &ScoredGenome<G>,
            rng: &mut Rng,
        ) -> Result<f64, EvolutionError> {
            let mut score = [f64::NAN];
            (self.0)(
                Genomes::new(std::slice::from_ref(individual)),
                &mut score,
                rng,
            )?;
            Ok(score[0])
        }

        fn evaluate_batch(
            &self,
            mut batch: Batch<'_, ScoredGenome<G>>,
            rng: &mut Rng,
        ) -> Result<(), EvolutionError> {
            if batch.is_empty() {
                return Ok(());
            }
            let mut scores = vec![f64::NAN; batch.len()];
            (self.0)(Genomes::new(batch.as_slice()), &mut scores, rng)?;
            for (individual, score) in batch.iter_mut().zip(scores) {
                individual.set_score(score);
            }
            Ok(())
        }
    }
}
