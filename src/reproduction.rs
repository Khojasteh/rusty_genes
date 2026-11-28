use super::*;
use rayon::prelude::*;

/// Breeds the next generation of a population: it selects parents, combines and varies them with
/// the operators of an [`EvolutionModel`] into candidates, and lets a [`SurvivalPolicy`] choose
/// the next generation from the population and the candidates.
///
/// Each candidate is bred as follows:
/// 1. Two parents are selected, the second among the other individuals by
///    [`Sampler::select_other`]. With the probability of their
///    [crossover rate](BreedingRates::crossover_rate), the candidate is bred by crossing them
///    over. Otherwise, and in a population of a single individual, the candidate is a copy of
///    the first parent.
/// 2. With the probability of its [mutation rate](BreedingRates::mutation_rate), the candidate
///    is mutated.
/// 3. The candidate is improved, repaired, and then evaluated in a batch before survival.
///
/// The algorithm breeding with the reproduction gives it the rates. The reproduction selects
/// parents by the mechanism `S` and chooses survivors by the policy `V`, which is
/// [`FamilyCompetition`] for a new reproduction. A mechanism or policy chosen at run time, such as
/// the boxed mechanism that [`SelectionStrategy::create_selector`] creates, can be used as a
/// `Box<dyn SelectionMechanism<I>>` or `Box<dyn SurvivalPolicy<I>>`.
#[derive(Debug, Clone, PartialEq)]
pub struct Reproduction<S, V = FamilyCompetition> {
    selector: S,
    survival: V,
}

impl<S> Reproduction<S> {
    /// Creates a reproduction that selects parents by `selector` and chooses survivors by
    /// [`FamilyCompetition`].
    pub fn new(selector: S) -> Self {
        Self {
            selector,
            survival: FamilyCompetition,
        }
    }
}

impl<S, V> Reproduction<S, V> {
    /// Replaces the mechanism that selects parents, and returns the reproduction.
    pub fn with_selector<T>(self, selector: T) -> Reproduction<T, V> {
        Reproduction {
            selector,
            survival: self.survival,
        }
    }

    /// Replaces the survival policy, and returns the reproduction.
    pub fn with_survival<W>(self, survival: W) -> Reproduction<S, W> {
        Reproduction {
            selector: self.selector,
            survival,
        }
    }

    /// Returns the mechanism that selects parents.
    #[inline]
    pub fn selector(&self) -> &S {
        &self.selector
    }

    /// Returns the policy that chooses the survivors.
    #[inline]
    pub fn survival(&self) -> &V {
        &self.survival
    }

    /// Breeds and evaluates one candidate, recording its parents' indices in the population.
    ///
    /// `parents` is a sampler created by [`SelectionMechanism::sampler`] for the population
    /// to breed from. `rates` supplies probabilities based on the selected parents; `model`
    /// supplies crossover, mutation, local search, and evaluation.
    ///
    /// The returned candidate may be invalid. This method applies no survival policy; its
    /// caller decides whether the candidate or a parent joins the next generation.
    ///
    /// # Errors
    /// Propagates an error from the model's batch evaluator.
    pub fn breed<'a, I, M>(
        &self,
        model: &M,
        parents: &dyn Sampler<'a, I>,
        rates: &(impl BreedingRates<I> + ?Sized),
        rng: &mut Rng,
    ) -> Result<Candidate<I>, EvolutionError>
    where
        I: Individual + 'a,
        M: EvolutionModel<Individual = I> + ?Sized,
    {
        let mut candidate = self.breed_unevaluated(model, parents, rates, rng);
        model.evaluate_batch(
            Batch::new(std::slice::from_mut(&mut candidate.individual)),
            rng,
        )?;
        Ok(candidate)
    }

    /// Selects parents and applies crossover, mutation, improvement, and repair without
    /// evaluating the result.
    ///
    /// Use this to assemble custom batches while retaining the built-in breeding rules and
    /// parent lineage. Evaluate each candidate before passing it to a survival policy. Its
    /// cached score can be stale, including when it was copied from a parent.
    pub fn breed_unevaluated<'a, I, M>(
        &self,
        model: &M,
        parents: &dyn Sampler<'a, I>,
        rates: &(impl BreedingRates<I> + ?Sized),
        rng: &mut Rng,
    ) -> Candidate<I>
    where
        I: Individual + 'a,
        M: EvolutionModel<Individual = I> + ?Sized,
    {
        let population = parents.population();
        let (first, parent1) = parents.select(rng);
        let second = parents
            .select_other(rng, first)
            .filter(|(_, parent2)| rng.random_bool(rates.crossover_rate(parent1, parent2)));

        let (mut individual, fittest_parent, other_parent) = match second {
            Some((second, parent2)) => {
                let child = model.crossover(parent1, parent2, rng);
                if population
                    .objective()
                    .is_fitter(parent2.score(), parent1.score())
                {
                    (child, second, Some(first))
                } else {
                    (child, first, Some(second))
                }
            }
            None => (parent1.clone(), first, None),
        };

        if rng.random_bool(rates.mutation_rate(&population[fittest_parent])) {
            model.mutate(&mut individual, rng);
        }

        model.improve(&mut individual, rng);
        model.repair(&mut individual, rng);

        Candidate {
            individual,
            fittest_parent,
            other_parent,
        }
    }

    /// Breeds candidates from the population of `state` in parallel, then lets the survival
    /// policy fill `next`.
    ///
    /// The parents are selected by a sampler that the selector creates for the population and
    /// the [generation](RunState::generation) of `state`.
    /// `next` may already hold elites. As many candidates are bred as it lacks individuals to its
    /// [size](Generation::size), and the survival policy chooses the rest of the next
    /// generation from the population and the candidates. A generation holds only valid and
    /// distinct individuals, so `next` stays smaller than its size when the policy finds no more
    /// of them, such as when the problem has fewer solutions than the size.
    ///
    /// The candidates are bred in parallel, each with its own generator of [`Rng::split`], and
    /// the survival policy receives them in the order of those generators, with a generator of
    /// its own. The result therefore depends only on the state of `rng`, not on how the work is
    /// scheduled on threads, as long as the rates and the policy depend only on what they
    /// receive, and the model uses only the supplied generators for its random choices.
    /// The complete ordered batch is evaluated once, with a separate random stream, before
    /// survival runs. The model's batch override must preserve genome identity.
    ///
    /// # Errors
    /// An evaluation error leaves `next` unchanged and prevents survival; model or external side
    /// effects are not undone.
    pub fn breed_into<I, M>(
        &self,
        model: &M,
        state: &RunState<I>,
        next: &mut Generation<I>,
        rates: &(impl BreedingRates<I> + Sync + ?Sized),
        rng: &mut Rng,
    ) -> Result<(), EvolutionError>
    where
        I: Individual,
        M: EvolutionModel<Individual = I> + ?Sized,
        S: SelectionMechanism<I>,
        V: SurvivalPolicy<I>,
    {
        let population = state.population();
        let count = next.size().saturating_sub(next.len());
        if count == 0 {
            return Ok(());
        }
        let parents = self.selector.sampler(population, state.generation());
        let streams = rng.split();
        let drafts = (0..count)
            .into_par_iter()
            .map(|index| {
                self.breed_unevaluated(model, &*parents, rates, &mut streams.rng(index as u64))
            })
            .collect::<Vec<_>>();
        let (mut individuals, lineage): (Vec<_>, Vec<_>) = drafts
            .into_iter()
            .map(|candidate| {
                let (individual, parent, other) = candidate.into_parts();
                (individual, (parent, other))
            })
            .unzip();
        model.evaluate_batch(Batch::new(&mut individuals), &mut streams.rng(count as u64))?;
        let candidates = individuals
            .into_iter()
            .zip(lineage)
            .map(|(individual, (parent, other))| Candidate::new(individual, parent, other))
            .collect();
        self.survival.select_survivors(
            population,
            candidates,
            next,
            &mut streams.rng(count as u64 + 1),
        );
        Ok(())
    }
}

/// The probabilities at which a [`Reproduction`] breeds each candidate by crossover, and mutates
/// it.
///
/// An algorithm decides the rates and gives them to the reproduction for each breeding. The
/// rates may depend on the parents of a candidate, such as the rates of the
/// [`AdaptiveGeneticAlgorithm`], or be the same for every candidate, as [`FixedRates`] are.
/// A rate is a probability between 0.0 and 1.0.
pub trait BreedingRates<I: Individual> {
    /// Returns the probability of breeding a candidate by crossing over `parent1` and `parent2`,
    /// rather than copying `parent1`.
    fn crossover_rate(&self, parent1: &I, parent2: &I) -> f64;

    /// Returns the probability of mutating a candidate whose fittest parent is `parent`: the
    /// parent it is a copy of, or the fitter of the two parents it was crossed over from.
    fn mutation_rate(&self, parent: &I) -> f64;
}

/// The same crossover and mutation rates for every candidate.
///
/// # Example
/// ```
/// use rusty_genes::*;
///
/// let rates = FixedRates::new(0.8, 0.1)?;
/// assert_eq!((rates.crossover(), rates.mutation()), (0.8, 0.1));
/// assert!(FixedRates::new(1.5, 0.1).is_err());
/// # Ok::<(), EvolutionError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FixedRates {
    crossover: f64,
    mutation: f64,
}

impl FixedRates {
    /// Sets the probabilities of crossover and mutation for every candidate.
    ///
    /// Crossover requires at least two individuals. Mutation can apply to either a crossed-over
    /// candidate or a copied parent, independently of whether crossover occurred.
    ///
    /// # Errors
    /// Returns [`InvalidParameter`] unless both rates are between 0.0 and 1.0,
    /// inclusive.
    pub fn new(crossover: f64, mutation: f64) -> Result<Self, InvalidParameter> {
        check_probability("crossover_rate", crossover)?;
        check_probability("mutation_rate", mutation)?;
        Ok(Self::constant(crossover, mutation))
    }

    /// Creates rates that are known to be valid.
    pub(crate) const fn constant(crossover: f64, mutation: f64) -> Self {
        Self {
            crossover,
            mutation,
        }
    }

    /// Returns the probability of a candidate being bred by crossover from two parents.
    #[inline]
    pub fn crossover(&self) -> f64 {
        self.crossover
    }

    /// Returns the probability of a candidate being mutated.
    #[inline]
    pub fn mutation(&self) -> f64 {
        self.mutation
    }
}

impl<I: Individual> BreedingRates<I> for FixedRates {
    #[inline]
    fn crossover_rate(&self, _: &I, _: &I) -> f64 {
        self.crossover
    }

    #[inline]
    fn mutation_rate(&self, _: &I) -> f64 {
        self.mutation
    }
}

/// An individual bred as a candidate for the next generation, by a [`Reproduction`] or a custom
/// breeding step, with the parents it was bred from. A candidate produced by
/// [`Reproduction::breed_unevaluated`] must be evaluated before survival.
#[derive(Debug, Clone)]
pub struct Candidate<I: Individual> {
    individual: I,
    fittest_parent: usize,
    other_parent: Option<usize>,
}

impl<I: Individual> Candidate<I> {
    /// Creates a candidate for the next generation of a population, bred from the individuals at
    /// the given indices of that population.
    ///
    /// # Arguments
    /// * `individual` - The individual, which must be evaluated before survival.
    /// * `fittest_parent` - The index of the parent it was copied from, or of the fitter of the
    ///   two parents it was bred from.
    /// * `other_parent` - The index of the other parent of a candidate bred from two parents, or
    ///   [`None`] for a candidate copied from one parent.
    ///
    /// A custom breeding step creates its candidates by this function, so that a
    /// [`SurvivalPolicy`] can choose the next generation from them. [`FamilyCompetition`] and
    /// [`PlaceCompetition`] compare a candidate with its fittest parent, and panic if
    /// `fittest_parent` is not an index of the population.
    #[inline]
    pub fn new(individual: I, fittest_parent: usize, other_parent: Option<usize>) -> Self {
        Self {
            individual,
            fittest_parent,
            other_parent,
        }
    }

    /// Returns the individual, which may be unevaluated or invalid.
    #[inline]
    pub fn individual(&self) -> &I {
        &self.individual
    }

    /// Borrows the individual for evaluation. Preserve its genome and position when lineage
    /// will be used by a survival policy.
    #[inline]
    pub fn individual_mut(&mut self) -> &mut I {
        &mut self.individual
    }

    /// Consumes the candidate without losing its parent indices, for custom batch pipelines.
    #[inline]
    pub fn into_parts(self) -> (I, usize, Option<usize>) {
        (self.individual, self.fittest_parent, self.other_parent)
    }

    /// Returns the index in the population of the fittest parent of the candidate: the parent
    /// it was copied from, or the fitter of the two parents it was bred from, or the first one
    /// when they are equally fit.
    #[inline]
    pub fn fittest_parent(&self) -> usize {
        self.fittest_parent
    }

    /// Returns the index in the population of the other parent of a candidate bred from two
    /// parents, or [`None`] for a candidate copied from one parent.
    #[inline]
    pub fn other_parent(&self) -> Option<usize> {
        self.other_parent
    }

    /// Returns the contained individual with its current evaluation state, consuming the
    /// candidate.
    #[inline]
    pub fn into_individual(self) -> I {
        self.individual
    }
}
