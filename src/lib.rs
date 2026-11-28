//! RustyGenes runs genetic algorithms over a problem model you define: how a solution is
//! represented, scored, combined, and varied. It provides three algorithms, built-in operators
//! for permutations, bit strings, and real-valued vectors, parallel breeding and evaluation, and
//! [seeded, reproducible runs](#reproducibility-and-parallel-execution). Scores are maximized or
//! minimized in their own units.
//!
//! # Example: eight queens
//!
//! Place eight queens on a chessboard so that no two attack each other. Store the row of
//! each queen in a vector indexed by column. A permutation of the eight row numbers places
//! exactly one queen in each row and column, leaving only diagonal attacks to count.
//! [`ScoredGenome`] stores the permutation and its score. [`GenomeModel`] defines evaluation,
//! crossover, and mutation as closures.
//!
//! ```rust
//! use rusty_genes::*;
//!
//! fn main() -> Result<(), EvolutionError> {
//!     const SIZE: usize = 8;
//!     let model = GenomeModel::new(
//!         |rows: &Vec<usize>, _: &mut Rng| {
//!             let mut attacks = 0;
//!             for (column, &row) in rows.iter().enumerate() {
//!                 for (other_column, &other_row) in rows[..column].iter().enumerate() {
//!                     if row.abs_diff(other_row) == column - other_column {
//!                         attacks += 1;
//!                     }
//!                 }
//!             }
//!             Ok(f64::from(attacks))
//!         },
//!         |first: &Vec<usize>, second: &Vec<usize>, rng: &mut Rng| {
//!             PermutationCrossoverStrategy::Order.crossover(first, second, rng)
//!         },
//!         |rows: &mut Vec<usize>, rng: &mut Rng| {
//!             PermutationMutationStrategy::Swap.mutate(rows, rng);
//!         },
//!     )
//!     .with_objective(Objective::Minimize)
//!     .with_goal(0.0)?;
//!
//!     let mut evolution = GeneticAlgorithm::new(model)
//!         .into_evolution()
//!         .with_seed(42)
//!         .with_generation_limit(100);
//!     let outcome = evolution.run_with(|_, _, rng| {
//!         let mut rows: Vec<_> = (0..SIZE).collect();
//!         rng.shuffle(&mut rows);
//!         Ok(ScoredGenome::new(rows))
//!     })?;
//!     println!("Stopped: {}", outcome.reason());
//!     let best = outcome.into_fittest_so_far();
//!     println!("Queen rows by column: {:?}", best.genome());
//!     println!("Attacking pairs: {}", best.score());
//!     Ok(())
//! }
//! ```
//!
//! - Two queens share a diagonal when their row distance equals their column distance.
//!   The evaluator counts each pair once, and [`Objective::Minimize`] favors fewer attacks.
//! - [`PermutationCrossoverStrategy::Order`] combines two permutations while keeping every row
//!   represented. [`PermutationMutationStrategy::Swap`] exchanges the rows assigned to two
//!   columns.
//! - [`Evolution::run_with`] shuffles the row numbers for each starting candidate. The runner
//!   evaluates those candidates to form generation zero.
//! - The run stops at zero attacking pairs or after 100 generations. [`Outcome`] provides the
//!   stopping reason, final state, and best board seen across the run.
//!
//! # Types and the generation loop
//!
//! | Concept | Represented by |
//! | --- | --- |
//! | Candidate solution | An [`Individual`]: a genome with its cached score and validity, or [`ScoredGenome<G>`](ScoredGenome) for a hashable genome `G`. |
//! | Problem | An [`EvolutionModel`]: crossover, mutation, local improvement, repair, and evaluation. [`GenomeModel`] builds one from closures. |
//! | Fitness | An `f64` score in the problem's units, ranked by the model's [`Objective`]. |
//! | Population | A [`Population`] of valid individuals, ranked from worst to best, with statistics in [`PopulatedStats`]. [`Stats`] summarizes other values. |
//! | Next generation | A [`Generation`] that collects survivors up to its capacity under a [`Duplicates`] rule. |
//! | Search | An [`EvolutionAlgorithm`], such as [`GeneticAlgorithm`], run by [`Evolution`]. |
//!
//! The starting candidates are repaired and evaluated to form generation zero. Each later
//! generation of a built-in algorithm then:
//!
//! 1. Copies any elites, the fittest individuals, into the next generation.
//! 2. Selects parents and breeds each candidate by crossover or by copying a parent, followed by
//!    mutation, at the rates the algorithm sets.
//! 3. Applies [`EvolutionModel::improve`] and [`EvolutionModel::repair`] to each candidate.
//! 4. Evaluates the candidates as one batch with [`EvolutionModel::evaluate_batch`].
//! 5. Lets the [`SurvivalPolicy`] choose the rest of the next generation from the population
//!    and the candidates.
//!
//! # Representations and operators
//!
//! The algorithms are independent of the genome representation; the model's crossover,
//! mutation, and repair maintain what makes a solution valid. The built-in operators cover
//! four representations:
//!
//! | Genome | Crossover | Mutation |
//! | --- | --- | --- |
//! | Permutation | [`PermutationCrossoverStrategy`] | [`PermutationMutationStrategy`] |
//! | Bit string | [`PositionalCrossoverStrategy`] | [`BinaryMutationStrategy`] |
//! | Real-valued vector | [`PositionalCrossoverStrategy`] | [`RealMutationStrategy`] |
//! | Categories or integer codes | [`PositionalCrossoverStrategy`] | [`CategoricalMutationStrategy`] |
//!
//! Trees, variable-length sequences, mixed records, and other representations need a custom
//! crossover and mutation.
//!
//! - **Crossover.** Parents must have the same length. A [`PermutationCrossoverStrategy`]
//!   requires parents with the same genes and keeps every gene in the offspring; its
//!   [`crossover_with_repetition`](PermutationCrossoverStrategy::crossover_with_repetition)
//!   handles genes that repeat with a meaningful occurrence order. A
//!   [`PositionalCrossoverStrategy`] takes each gene from either parent by position, so it can
//!   change how often a gene occurs, and accepts any `Clone` genes.
//! - **Mutation.** Every [`PermutationMutationStrategy`] keeps the number of copies of each gene.
//!   A [`CategoricalMutationStrategy`] can change those counts: `Duplicate` copies one gene over
//!   another, and `RandomReset` draws new genes from a set of allowed values.
//!   [`BinaryMutationStrategy`], [`RealMutationStrategy`], and `RandomReset` change each gene
//!   with probability `1 / length`, while strategies such as `FlipOneBit` change a fixed number
//!   of genes. Standalone functions such as [`bit_flip_mutation`], [`flip_k_bits_mutation`],
//!   [`gaussian_mutation`], and [`random_reset_mutation`] take a custom probability or count.
//!   Real-valued mutation places each changed value within the interval of its dimension, which
//!   [`Bounds`] holds and checks once, when the bounds are created.
//!
//! [`ScoredGenome<G>`](ScoredGenome) is an individual when `G` implements `Clone`, `PartialEq`,
//! `Hash`, `Send`, and `Sync`; its identity is the genome alone. `Vec<f64>` does not implement `Hash`,
//! so a real-valued genome needs a wrapper type whose equality and hashing use [`hash_f64_slice`]
//! or [`hash_f64`]. Implement [`Individual`] directly for custom validity or score storage.
//!
//! # Algorithms and their settings
//!
//! | Algorithm | Crossover and mutation |
//! | --- | --- |
//! | [`GeneticAlgorithm`] | Fixed probabilities. |
//! | [`AdaptiveGeneticAlgorithm`] | Probabilities adapted to the fitness of the selected parents. |
//! | [`DiversityGuidedGeneticAlgorithm`] | Crossover alone or mutation alone, switched by the population diversity that a [`DiversityModel`] measures. |
//!
//! Each algorithm's `new` documents its default settings, and its `with_` methods change one
//! setting at a time, returning [`InvalidParameter`] for a value outside its range. For example,
//! this algorithm breeds 50 individuals per generation and selects parents by tournaments of
//! four:
//!
//! ```rust
//! use rusty_genes::*;
//! # let model = GenomeModel::new(
//! #     |bits: &Vec<bool>, _: &mut Rng| Ok(bits.iter().filter(|&&bit| bit).count() as f64),
//! #     |first: &Vec<bool>, second: &Vec<bool>, rng: &mut Rng| {
//! #         PositionalCrossoverStrategy::SinglePoint.crossover(first, second, rng)
//! #     },
//! #     |bits: &mut Vec<bool>, rng: &mut Rng| BinaryMutationStrategy::BitFlip.mutate(bits, rng),
//! # );
//!
//! let algorithm = GeneticAlgorithm::new(model)
//!     .with_population_size(50)?
//!     .with_selector(TournamentSelection::new(4)?);
//! assert_eq!(algorithm.population_size(), 50);
//!
//! let invalid = algorithm.with_crossover_rate(1.5);
//! assert!(matches!(invalid, Err(InvalidParameter { name: "crossover_rate", .. })));
//! # Ok::<(), EvolutionError>(())
//! ```
//!
//! A mutation rate is the probability of applying the model's mutation to a candidate; the
//! mutation operator decides how many genes it changes. Besides [`TournamentSelection`], parents
//! can be selected by rank with [`RankSelection`], [`LinearSelection`], and [`ElitistSelection`],
//! and by score values with [`RouletteWheelSelection`] and [`BoltzmannSelection`]. A
//! [`SelectionStrategy`] describes any of them as a value, for example one read from a
//! configuration, and [`SelectionStrategy::create_selector`] creates its mechanism, boxed, which
//! [`GeneticAlgorithm::with_selector`] accepts like any other mechanism.
//!
//! By default, [`FamilyCompetition`] keeps a candidate that is at least as fit as its fitter
//! parent. Under [`Duplicates::Deny`], the default, a population can have fewer members than the
//! configured size when too few distinct valid individuals survive. An algorithm's
//! `with_duplicates`, such as [`GeneticAlgorithm::with_duplicates`], with [`Duplicates::Allow`]
//! keeps repeated genomes as separate members.
//!
//! # Objectives, stopping, and results
//!
//! Scores are maximized by default. [`Objective::Minimize`], set by
//! [`GenomeModel::with_objective`] or [`EvolutionModel::objective`], minimizes a cost, distance,
//! or error instead. A run has a single scalar objective and accepts finite scores in their
//! original units, including negative values.
//!
//! [`EvolutionModel::goal_score`] stops a run when the best score reaches it. The limits of an
//! [`Evolution`], set by [`Evolution::with_generation_limit`],
//! [`Evolution::with_stagnation_limit`], and [`Evolution::with_time_limit`], stop a run after a
//! set number of generations, a stretch without improvement, or an elapsed time. The time limit
//! is checked between generations. When a generation reaches the goal, the runner returns its
//! outcome before calling the progress callback for that generation.
//!
//! [`RunState`] holds the current population, generation number, elapsed time, stagnation
//! count, and best individual seen so far. An optional progress callback, set by
//! [`Evolution::with_progress`], inspects it before the limits are checked, and can return a
//! [`StopReason`] to stop the run. On success, [`Outcome::reason`] gives the reason the run
//! stopped, and [`Outcome::into_fittest_so_far`] returns the best individual.
//!
//! # Starting candidates
//!
//! | Method | Starting candidates |
//! | --- | --- |
//! | [`Evolution::run_with`] | Created by a factory from the model, a slot index, and a random generator, for random or heuristic seeds. |
//! | [`Evolution::run`] | Random individuals of a type that implements [`RandomIndividual`]. |
//! | [`Evolution::evolve_individual`] | One known solution and mutated copies of it. |
//! | [`Evolution::evolve_population`] | A supplied collection of candidates. |
//!
//! Starting candidates need no valid cached scores, since they are repaired and evaluated before
//! they form generation zero. A factory should make its random choices with the supplied
//! [`Rng`]. A factory error stops the run before any candidate is evaluated.
//!
//! # Extension points
//!
//! [`GenomeModel`] covers evaluation, crossover, mutation, and an optional
//! [`repair`](GenomeModel::with_repair); [`GenomeModel::batched`] scores whole batches with one
//! call. Implementing [`EvolutionModel`] directly also allows the following hooks.
//!
//! - Reset run-specific state with [`EvolutionModel::start_run`].
//! - Adapt model settings between generations with [`EvolutionModel::prepare`].
//! - Refine candidates with [`EvolutionModel::improve`] (local search) and enforce constraints
//!   with [`EvolutionModel::repair`].
//! - Write the score with [`EvolutionModel::evaluate`], or override
//!   [`EvolutionModel::evaluate_batch`] for a serial simulator or vectorized evaluator.
//!
//! A score can be stale during variation, so local search that compares scores must evaluate
//! its own trial solutions. A non-finite score marks a [`ScoredGenome`] individual as an infeasible
//! solution. [`EvolutionError::evaluation`] instead reports that scoring could not be
//! performed, such as when a simulator fails; the error stops the run before survival and
//! population replacement, without an [`Outcome`] and without undoing the evaluator's side
//! effects. A batch override receives a [`Batch`], which keeps the candidates in their
//! positions because parent indices refer to them; it must update the scores without changing
//! the genomes.
//!
//! An algorithm's `with_selector`, such as [`GeneticAlgorithm::with_selector`], replaces parent
//! selection with a [`SelectionMechanism`] that builds a [`Sampler`] for each population, and its
//! `with_survival` replaces survivor choice with a [`SurvivalPolicy`]. Besides the default [`FamilyCompetition`], the built-in
//! policies are [`PlaceCompetition`], in which candidates compete for their parents' places, and
//! [`Generational`], in which valid candidates fill the places regardless of their scores.
//!
//! A custom breeding pipeline creates candidates with [`Reproduction::breed_unevaluated`] and
//! takes their parent indices with [`Candidate::into_parts`]. [`BreedingRates`] decides when
//! reproduction applies crossover and mutation, and [`FixedRates`] uses constant probabilities.
//! An implementation of [`EvolutionAlgorithm`] defines different generation steps; its
//! documentation describes each hook and how to keep the population's objective and duplicate
//! policy.
//!
//! # Reproducibility and parallel execution
//!
//! The built-in runner initializes and breeds candidates in parallel. Models must be `Sync`,
//! and individuals must be `Send + Sync`. The default batch evaluator runs scalar evaluations
//! in parallel. A custom batch evaluator can process the candidates sequentially.
//!
//! A run is repeatable when it is seeded by [`Evolution::with_seed`] and every randomized hook
//! uses the supplied [`Rng`]. With the same source version, inputs, and seed, a deterministic
//! model, initializer, and algorithm give the same result on any number of threads, provided
//! that their adapted state is reset at the start of each run and the stopping decisions are
//! the same. Time-based stopping and external nondeterminism can make the result differ. With a
//! stochastic evaluator, each score is a single observation; an evaluator that needs an
//! estimate aggregates repeated observations itself.
//!
//! Custom parallel work stays repeatable when [`Rng::split`] creates [`RngStreams`] and each
//! work item takes its generator by index.
//!
//! # Cargo features
//!
//! - `rand-0_10` implements the random-number generator traits of `rand` 0.10 for [`Rng`],
//!   allowing it to be used with that crate's distributions and other functions.

#![deny(unsafe_code)]
// Fail documentation examples on warnings, which doctests otherwise allow for unused code.
#![doc(test(attr(deny(warnings))))]

mod algorithms;
mod error;
mod evolution;
mod generation;
mod genome;
mod individual;
mod model;
mod objective;
mod operators;
mod population;
mod reproduction;
mod rng;
mod run_state;
mod stats;
mod stopping;

pub use algorithms::*;
pub use error::*;
pub use evolution::*;
pub use generation::*;
pub use genome::*;
pub use individual::*;
pub use model::*;
pub use objective::*;
pub use operators::*;
pub use population::*;
pub use reproduction::*;
pub use rng::*;
pub use run_state::*;
pub use stats::*;
pub use stopping::*;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

/// Returns the value at `ratio` of the way from `min` to `max`, rounded down. `max` must not be
/// less than `min`.
#[inline]
pub(crate) fn interpolate_usize(min: usize, max: usize, ratio: f64) -> usize {
    (min as f64 + (max - min) as f64 * ratio) as usize
}
