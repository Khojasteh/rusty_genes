use super::*;
use rayon::prelude::*;
use std::{
    ops::ControlFlow,
    time::{Duration, Instant},
};

/// Runs an algorithm from its initial population until its goal, a limit, or its progress
/// callback stops it.
///
/// Choose an initialization method: [`run`](Self::run) for a random individual type,
/// [`run_with`](Self::run_with) for a model-aware factory, [`evolve_individual`](Self::evolve_individual)
/// for a known solution and its mutated copies, or [`evolve_population`](Self::evolve_population)
/// for a supplied collection of candidates.
///
/// Each run keeps its population and progress in a [`RunState`]. Before another generation is
/// bred, the run checks the state in this order:
///
/// 1. The model's [goal](EvolutionModel::goal_score) stops the run with
///    [`StopReason::GoalReached`] once the best score reaches it.
/// 2. The optional progress callback, set by [`with_progress`](Self::with_progress), observes
///    the state. It can report progress, record history, or stop the run with a reason of its
///    own.
/// 3. The limits set by [`with_generation_limit`](Self::with_generation_limit),
///    [`with_stagnation_limit`](Self::with_stagnation_limit), and
///    [`with_time_limit`](Self::with_time_limit) stop the run as soon as one is reached, as
///    [`Limits::check`] decides.
///
/// A run without a goal, a limit, or a callback that stops it does not end. A successful run
/// returns an [`Outcome`] with its final state and [`StopReason`].
///
/// # Reproducibility
/// Without a seed, every run is seeded from the operating system. With a seed, set by
/// [`with_seed`](Evolution::with_seed), every run starts from the same random state, so runs of
/// the same algorithm and model from the same input produce the same result with the same
/// source version of this library, on any number of threads. This holds as long as the
/// initializer, model, and algorithm are deterministic apart from their supplied random
/// generators, the algorithm and model reset
/// the state they adapt during a run in [`EvolutionAlgorithm::start_run`] and
/// [`EvolutionModel::start_run`], which every run calls before it creates its starting
/// individuals, and neither a time limit nor the progress callback stops the run by its
/// [elapsed time](RunState::elapsed).
///
/// # Example
/// Runs the genetic algorithm on OneMax, which searches for a string of bits that are all
/// `true`.
/// ```
/// use rusty_genes::*;
///
/// // Count the `true` bits; a string of 50 bits reaches the goal when all are `true`.
/// let model = GenomeModel::new(
///     |bits: &Vec<bool>, _: &mut Rng| Ok(bits.iter().filter(|&&bit| bit).count() as f64),
///     |first: &Vec<bool>, second: &Vec<bool>, rng: &mut Rng| {
///         PositionalCrossoverStrategy::SinglePoint.crossover(first, second, rng)
///     },
///     |bits: &mut Vec<bool>, rng: &mut Rng| BinaryMutationStrategy::BitFlip.mutate(bits, rng),
/// )
/// .with_goal(50.0)?;
/// let mut evolution = GeneticAlgorithm::new(model)
///     .into_evolution()
///     .with_seed(42)
///     .with_generation_limit(100)
///     .with_progress(|state| println!("{}: {}", state.generation(), state.fittest_so_far().score()));
///
/// let best = evolution
///     .run_with(|_, _, rng| Ok(ScoredGenome::new((0..50).map(|_| rng.random_bool(0.5)).collect())))?
///     .into_fittest_so_far();
/// assert_eq!(best.genome().len(), 50);
/// # Ok::<(), EvolutionError>(())
/// ```
pub struct Evolution<A: EvolutionAlgorithm, P = fn(&RunState<IndividualOf<A>>)> {
    algorithm: A,
    seed: Option<u64>,
    limits: Limits,
    progress: P,
}

impl<A: EvolutionAlgorithm> Evolution<A> {
    /// Creates an `Evolution` that runs `algorithm`, without a seed, limits, or a progress
    /// callback.
    #[inline]
    pub fn new(algorithm: A) -> Self {
        Self {
            algorithm,
            seed: None,
            limits: Limits::new(),
            progress: |_| {},
        }
    }
}

impl<A: EvolutionAlgorithm, P> Evolution<A, P> {
    /// Sets the seed of the runs, and returns the `Evolution`.
    #[inline]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Returns the seed of the runs, if any.
    #[inline]
    pub fn seed(&self) -> Option<u64> {
        self.seed
    }

    /// Sets the seed of the runs, or removes it with [`None`], so that runs are seeded from the
    /// operating system.
    #[inline]
    pub fn set_seed(&mut self, seed: Option<u64>) {
        self.seed = seed;
    }

    /// Stops the runs at generation `count`, so that at most `count` generations are bred after
    /// the initial population, and returns the `Evolution`.
    #[inline]
    pub fn with_generation_limit(mut self, count: usize) -> Self {
        self.limits.generations = Some(count);
        self
    }

    /// Returns the most generations that a run breeds after the initial population, if limited.
    #[inline]
    pub fn generation_limit(&self) -> Option<usize> {
        self.limits.generations
    }

    /// Sets the most generations that a run breeds after the initial population, or removes
    /// the limit with [`None`].
    #[inline]
    pub fn set_generation_limit(&mut self, count: Option<usize>) {
        self.limits.generations = count;
    }

    /// Stops the runs once `count` generations have passed without improving the
    /// [fittest individual so far](RunState::fittest_so_far), and returns the `Evolution`.
    #[inline]
    pub fn with_stagnation_limit(mut self, count: usize) -> Self {
        self.limits.stagnation = Some(count);
        self
    }

    /// Returns the most generations that a run passes without improvement, if limited.
    #[inline]
    pub fn stagnation_limit(&self) -> Option<usize> {
        self.limits.stagnation
    }

    /// Sets the most generations that a run passes without improvement, or removes the limit
    /// with [`None`].
    #[inline]
    pub fn set_stagnation_limit(&mut self, count: Option<usize>) {
        self.limits.stagnation = count;
    }

    /// Stops each run once it has taken at least `duration` and returns the `Evolution`.
    ///
    /// Elapsed time includes initialization and progress callbacks. The runner checks the
    /// clock after the callback and before breeding, so a generation already in progress can
    /// overrun the budget. The number of generations that fit depends on runtime performance.
    #[inline]
    pub fn with_time_limit(mut self, duration: Duration) -> Self {
        self.limits.time = Some(duration);
        self
    }

    /// Returns the most time that a run takes, if limited.
    #[inline]
    pub fn time_limit(&self) -> Option<Duration> {
        self.limits.time
    }

    /// Sets the most time that a run takes, or removes the limit with [`None`].
    #[inline]
    pub fn set_time_limit(&mut self, duration: Option<Duration>) {
        self.limits.time = duration;
    }

    /// Sets the callback that observes the progress of the runs, and returns the `Evolution`
    /// with it, replacing any callback set before.
    ///
    /// The callback observes the [state](RunState) of a run with the initial population and
    /// every later one, before another generation is bred, unless the goal has been reached.
    /// It returns `()` to let the run continue, or a [`ControlFlow`]: `Continue(())` to let it
    /// continue, or `Break` with a [`StopReason`] to stop it before the limits are checked. The
    /// callback may borrow its environment, such as a vector that collects history, for as
    /// long as the `Evolution` is used.
    ///
    /// # Example
    /// ```
    /// use rusty_genes::*;
    /// use std::ops::ControlFlow;
    ///
    /// # let model = GenomeModel::new(
    /// #     |bits: &Vec<bool>, _: &mut Rng| Ok(bits.iter().filter(|&&bit| bit).count() as f64),
    /// #     |first: &Vec<bool>, _: &Vec<bool>, _: &mut Rng| first.clone(),
    /// #     |bits: &mut Vec<bool>, rng: &mut Rng| BinaryMutationStrategy::FlipOneBit.mutate(bits, rng),
    /// # );
    /// let mut best_scores = Vec::new();
    /// let outcome = GeneticAlgorithm::new(model)
    ///     .into_evolution()
    ///     .with_seed(7)
    ///     .with_progress(|state| {
    ///         best_scores.push(state.fittest_so_far().score());
    ///         if state.fittest_so_far().score() >= 8.0 {
    ///             ControlFlow::Break(StopReason::Custom("eight ones".into()))
    ///         } else {
    ///             ControlFlow::Continue(())
    ///         }
    ///     })
    ///     .with_generation_limit(1000)
    ///     .run_with(|_, _, _| Ok(ScoredGenome::new(vec![false; 10])))?;
    /// assert_eq!(best_scores.len(), outcome.state().generation() + 1);
    /// # Ok::<(), EvolutionError>(())
    /// ```
    #[inline]
    pub fn with_progress<Q, O>(self, progress: Q) -> Evolution<A, Q>
    where
        Q: FnMut(&RunState<IndividualOf<A>>) -> O,
        O: ProgressOutcome,
    {
        Evolution {
            algorithm: self.algorithm,
            seed: self.seed,
            limits: self.limits,
            progress,
        }
    }

    /// Returns a reference to the algorithm.
    #[inline]
    pub fn algorithm(&self) -> &A {
        &self.algorithm
    }

    /// Returns a mutable reference to the algorithm.
    #[inline]
    pub fn algorithm_mut(&mut self) -> &mut A {
        &mut self.algorithm
    }

    /// Consumes the `Evolution` and returns the algorithm.
    #[inline]
    pub fn into_algorithm(self) -> A {
        self.algorithm
    }

    /// Evolves a random starting population until the goal, the progress callback, or a limit
    /// stops the run.
    ///
    /// `args` is passed to [`RandomIndividual::new_random`] for each starting individual, such
    /// as a genome length or search bounds. The algorithm evaluates these individuals before
    /// generation zero is formed.
    ///
    /// The model's [`goal_score`](EvolutionModel::goal_score) is read once after the initial
    /// population has been evaluated. If present, the run stops with
    /// [`StopReason::GoalReached`] as soon as its best score is at least that goal for
    /// maximization or at most that goal for minimization, without calling the progress
    /// callback for the generation that reaches it.
    ///
    /// Otherwise, the [progress callback](Self::with_progress) observes the state of the run
    /// with the initial population and every later one, and then the limits are checked, before
    /// another generation is bred.
    ///
    /// The [`Outcome`] holds the final state of the run, including the fittest individual of
    /// any generation, and the reason it stopped.
    ///
    /// # Errors
    /// Returns [`EvolutionError::EmptyPopulation`] if no valid individual could be generated, or
    /// if a generation ends up with no valid individual.
    /// Propagates evaluator errors before the next population is committed; external model
    /// effects are not rolled back. An error returns no [`Outcome`].
    pub fn run<T, O>(&mut self, args: &T) -> Result<Outcome<IndividualOf<A>>, EvolutionError>
    where
        T: Sync,
        IndividualOf<A>: RandomIndividual<T>,
        P: FnMut(&RunState<IndividualOf<A>>) -> O,
        O: ProgressOutcome,
    {
        self.run_with(|_, _, rng| Ok(IndividualOf::<A>::new_random(args, rng)))
    }

    /// Creates a starting population with a model-aware factory, then runs the algorithm.
    ///
    /// `initialize` receives the model after its run reset, a zero-based slot index, and a
    /// separate random stream for that slot. It is called in parallel once per configured
    /// population slot. Results retain slot order, independently of scheduling. Use the index
    /// to mix heuristic seeds and random candidates; the individual type need not implement
    /// [`RandomIndividual`]. Initial scores need not be valid: repair and batch evaluation run
    /// before the initial population is formed.
    ///
    /// # Errors
    /// If initialization fails, all factory calls finish and the lowest-index error is returned
    /// before evaluation or the progress callback. Evaluator and population errors propagate as
    /// in [`run`](Self::run). Factory and model side effects are not rolled back.
    pub fn run_with<S, O>(
        &mut self,
        initialize: S,
    ) -> Result<Outcome<IndividualOf<A>>, EvolutionError>
    where
        S: Fn(&A::Model, usize, &mut Rng) -> Result<IndividualOf<A>, EvolutionError> + Sync,
        P: FnMut(&RunState<IndividualOf<A>>) -> O,
        O: ProgressOutcome,
    {
        self.evolve(|algorithm, rng| {
            let streams = rng.split();
            let model = algorithm.model();
            let results = (0..algorithm.population_size())
                .into_par_iter()
                .map(|index| initialize(model, index, &mut streams.rng(index as u64)))
                .collect::<Vec<_>>();
            results.into_iter().collect()
        })
    }

    /// Starts from a known solution and its mutated copies, until the goal, the progress
    /// callback, or a limit stops the run.
    ///
    /// The original is retained in the initial set. Copies are varied by
    /// [`EvolutionModel::mutate`], and the algorithm evaluates every starting individual,
    /// including the original, rather than trusting its cached score. Stopping and the outcome
    /// work as in [`run`](Self::run).
    ///
    /// # Errors
    /// Returns [`EvolutionError::EmptyPopulation`] if the initial population has no valid
    /// individual, or if a generation ends up with no valid individual.
    /// Evaluator errors propagate before the next population is committed; external model
    /// effects are not rolled back. An error returns no [`Outcome`].
    pub fn evolve_individual<O>(
        &mut self,
        individual: IndividualOf<A>,
    ) -> Result<Outcome<IndividualOf<A>>, EvolutionError>
    where
        P: FnMut(&RunState<IndividualOf<A>>) -> O,
        O: ProgressOutcome,
    {
        let starting_individuals = |algorithm: &A, rng: &mut Rng| {
            let streams = rng.split();
            let model = algorithm.model();
            let copies = algorithm.population_size().saturating_sub(1);
            let mut individuals = Vec::with_capacity(copies + 1);
            individuals.par_extend((0..copies).into_par_iter().map(|index| {
                let mut copy = individual.clone();
                model.mutate(&mut copy, &mut streams.rng(index as u64));
                copy
            }));
            individuals.push(individual);
            Ok(individuals)
        };
        self.evolve(starting_individuals)
    }

    /// Evolves caller-supplied individuals until the goal, the progress callback, or a limit
    /// stops the run.
    ///
    /// The algorithm evaluates the starting individuals, so cached scores are not required.
    /// Stopping and the outcome work as in [`run`](Self::run).
    ///
    /// # Errors
    /// Returns [`EvolutionError::EmptyPopulation`] if the initial population has no valid
    /// individual, or if a generation ends up with no valid individual.
    /// Propagates evaluator errors before the next population is committed; external model
    /// effects are not rolled back. An error returns no [`Outcome`].
    pub fn evolve_population<O>(
        &mut self,
        initial_population: Vec<IndividualOf<A>>,
    ) -> Result<Outcome<IndividualOf<A>>, EvolutionError>
    where
        P: FnMut(&RunState<IndividualOf<A>>) -> O,
        O: ProgressOutcome,
    {
        self.evolve(|_, _| Ok(initial_population))
    }

    fn new_rng(&self) -> Rng {
        self.seed.map_or_else(Rng::from_entropy, Rng::from_seed)
    }

    /// Runs the algorithm from the individuals that `starting_individuals` creates with the
    /// generator of the run, once the algorithm has started the run.
    fn evolve<S, O>(
        &mut self,
        starting_individuals: S,
    ) -> Result<Outcome<IndividualOf<A>>, EvolutionError>
    where
        S: FnOnce(&A, &mut Rng) -> Result<Vec<IndividualOf<A>>, EvolutionError>,
        P: FnMut(&RunState<IndividualOf<A>>) -> O,
        O: ProgressOutcome,
    {
        let started = Instant::now();
        let mut rng = self.new_rng();
        let limits = self.limits;
        let progress = &mut self.progress;
        let algorithm = &mut self.algorithm;
        algorithm.start_run();
        let mut initial_population = starting_individuals(algorithm, &mut rng)?;
        algorithm.evaluate_initial(&mut initial_population, &mut rng)?;
        let population = Population::with_options(
            initial_population,
            algorithm.model().objective(),
            algorithm.duplicates(),
        )?;
        let goal_score = algorithm.model().goal_score(&population);
        if let Some(goal) = goal_score {
            assert!(
                goal.is_finite(),
                "the goal score of the model must be finite, but is {goal}"
            );
        }
        let mut state = RunState::started_at(population, started);
        let mut offspring = state
            .population()
            .next_generation(algorithm.population_size());

        let reason = loop {
            if goal_score.is_some_and(|goal| {
                state
                    .population()
                    .objective()
                    .is_goal_reached(state.fittest_so_far().score(), goal)
            }) {
                break StopReason::GoalReached;
            }
            if let ControlFlow::Break(reason) = progress(&state).into_control_flow() {
                break reason;
            }
            if let ControlFlow::Break(reason) = limits.check(&state) {
                break reason;
            }
            offspring.clear();
            algorithm.prepare_generation(&state);
            algorithm.select_elites(state.population(), &mut offspring);
            algorithm.generate_offspring(&state, &mut offspring, &mut rng)?;
            state.advance(|population| algorithm.replace_population(population, &mut offspring))?;
        };

        Ok(Outcome { state, reason })
    }
}

impl<A: EvolutionAlgorithm> From<A> for Evolution<A> {
    #[inline]
    fn from(algorithm: A) -> Self {
        Self::new(algorithm)
    }
}

/// The result of a run of an [`Evolution`]: its final state, and why it stopped.
pub struct Outcome<I: Individual> {
    state: RunState<I>,
    reason: StopReason,
}

impl<I: Individual> Outcome<I> {
    /// Returns the state of the run when it stopped.
    #[inline]
    pub fn state(&self) -> &RunState<I> {
        &self.state
    }

    /// Returns why the run stopped.
    #[inline]
    pub fn reason(&self) -> &StopReason {
        &self.reason
    }

    /// Returns the state of the run when it stopped while consuming the outcome.
    #[inline]
    pub fn into_state(self) -> RunState<I> {
        self.state
    }

    /// Returns the fittest individual of any generation of the run while consuming the outcome.
    #[inline]
    pub fn into_fittest_so_far(self) -> I {
        self.state.into_fittest_so_far()
    }
}
