# Architecture and extension boundaries

RustyGenes performs synchronous, generational, single-objective evolutionary search. A model
owns problem-specific representation and operators; an algorithm owns search policy; an
`Evolution` owns the lifetime of a run. Scores are finite `f64` values in the problem's units,
ordered by `Objective::Maximize` or `Objective::Minimize`.

## Responsibilities

| Component | Owns | Extension point |
| --- | --- | --- |
| `Individual` / `ScoredGenome<G>` | Genome identity, validity, cached score | Custom individual, or a hashable genome wrapped in `ScoredGenome` |
| `EvolutionModel` / `GenomeModel` | Crossover, mutation, local improvement, repair, evaluation, model reset/adaptation | Implement the trait, or compose genome operations from closures |
| `EvolutionAlgorithm` | Search settings (population size, elitism, breeding rates or diversity thresholds, duplicates rule), generation preparation, elite carryover, offspring creation, replacement | Change settings with the built-in algorithms' `with_` methods, or implement another algorithm while reusing the runner and reproduction |
| `Reproduction<S, V>` | Parent selection by `S`, survival by `V`, ordered candidate batches, lineage, evaluation-before-survival | Replace the selector or policy with an algorithm's `with_selector`/`with_survival`, boxed for a run-time choice; use `breed_unevaluated` for a custom pipeline |
| `SelectionMechanism` / `Sampler` | Population-dependent parent sampling | Implement a selector without changing the algorithms |
| `SurvivalPolicy` | Which evaluated candidates and parents continue | Implement a policy over the fixed population and bounded next generation |
| `Population` / `Generation` | Validity, duplicates rule, capacity, ranking | Create the next generation with `next_generation`; `replace` and `advance` keep the population's rule |
| `Evolution` / `RunState` / `Limits` | Initialization, run randomness, progress counters, best-so-far, goal, callback, and limit stopping | Supply a model-aware initializer, limits, and an optional progress callback |
| `Rng` | Splittable deterministic streams | Use supplied streams in every randomized hook |

These components live in the correspondingly named files in `src/`; the three built-in
algorithms live in `src/algorithms`, and operator implementations in `src/operators`.

An algorithm holds its settings and its `Reproduction`, whose selection mechanism and survival
policy are type parameters of the algorithm, with defaults. `with_selector` and `with_survival`
return the algorithm with the new types. A mechanism or policy chosen at run time, such as the
boxed mechanism that `SelectionStrategy::create_selector` creates, is used as a `Box<dyn ...>`,
which implements the same trait.

## Run lifecycle

Initialization follows this order:

1. Reset the algorithm and model through `start_run`.
2. Obtain starting individuals from `run`, `run_with`, `evolve_individual`, or `evolve_population`.
3. Repair starting candidates, then evaluate their ordered batch.
4. Form a nonempty population under its fixed objective and the algorithm's duplicates rule.
5. Read the model's optional goal, then record generation zero.

Each subsequent generation follows this order:

1. Check the goal, then the progress callback, then the limits against the current state.
2. Prepare the model/algorithm and copy elites into the next-generation buffer.
3. Select parents and create candidates in parallel. Each candidate follows crossover or copy,
   optional mutation, local improvement, and repair.
4. Evaluate the complete ordered candidate batch.
5. Select survivors, commit the next population, and update history.

The goal is checked before the progress callback, so a goal-reaching generation is returned in
the `Outcome` without being passed to that callback. The callback observes a generation before
the limits are checked, so it also sees the generation at which a limit stops the run, and a
reason it returns takes precedence over a limit. `Evolution` keeps its limits in a `Limits`,
which a custom runner can also check against its own `RunState`. A generation limit counts generations
after generation zero. Time limits are observed between generations; they do not interrupt an
active evaluation.

## Representation and score ownership

`ScoredGenome<G>` is a convenience for ordinary hashable genomes. Its equality and hashing exclude
the cached score. `genome_mut` sets the score to NaN before returning mutable access, so
`GenomeModel` invalidates the score of every candidate it mutates or repairs. Evaluation
handles failure in one of two ways:

- Scoring one genome invalidates its score first. `EvolutionModel::evaluate` does this for every
  `GenomeModel`, and so does `evaluate_batch` for a model made by `GenomeModel::new`, genome by
  genome. A failed evaluation therefore leaves no old valid score.
- The batch evaluator of `GenomeModel::batched` commits scores only when the whole batch
  succeeds. A failed batch leaves each cached score as it was, which was computed for the same
  genome, because changing a genome invalidates its score.

A failed evaluation ends a run, so neither way affects which candidates survive. Direct
`Individual` implementations own these obligations themselves.

An application-defined tree, variable-length sequence, or mixed record can be a genome. Its
operators decide how to maintain its structural constraints. Built-in positional crossovers
require equal-length slices; they are not variable-length or tree crossover algorithms.
Floating-point collections need an identity wrapper with hashing consistent with their equality;
`hash_f64` and `hash_f64_slice` handle signed zeros. See `examples/batched_sphere.rs`.

Use `GenomeModel` for independent evaluator and variation closures, including closures that
borrow problem data. `GenomeModel::batched` takes a batch evaluator that reads the genomes in
order through `Genomes`, in place without copying, and writes one score for each, so it cannot
reorder or change them. Implement
`EvolutionModel` directly for adaptive state, specialized validity, or batch evaluation that
needs whole individuals. This retains one engine instead of creating a separate runner for each
representation.

## Evaluation and failures

`evaluate_batch` is the scheduling boundary for scoring. The default invokes `evaluate` in
parallel with independent streams and returns the first error in input order after all calls
complete. An override can serialize access to a simulator or submit one vectorized request.
An override receives a `Batch` with mutable access to each individual. The evaluator must
preserve the genomes and their order because parent indices remain attached to candidate
positions. If a scoring backend returns results out of order, use the original candidate indices
when writing scores back to the batch.

An infeasible candidate is a completed evaluation with an invalid score or validity state;
survival can fall back to parents. An `Evaluation` error means scoring was unavailable and
aborts before survival or population replacement. Crossover and mutation cannot fail: an
operator that receives invalid input, such as parents of different lengths, panics, because
the model controls its genomes. `run_with` initialization failures
surface before evaluation and progress observation. Scratch values may be partially updated,
and model state, RNG state, or external effects are not rolled back. A failed run returns an
error without an outcome; retain desired snapshots in the progress callback if needed.

Models remain `Sync`, and individuals remain `Send + Sync`. A batch override can execute
sequentially, but a resource that is not `Sync` still needs appropriate ownership or
synchronization. The hook is synchronous: async polling, remote transport, retries, GPU
integration, and cancellation inside a batch belong to application adapters.

## Population semantics

The algorithm decides whether a population may hold equal genomes, through
`EvolutionAlgorithm::duplicates`, which is `Duplicates::Deny` by default; the built-in
algorithms set it with `with_duplicates`. Under `Deny`, initial and replacement-vector
normalization sorts by fitness and retains the best evaluated occurrence of each genome.
`Generation` instead keeps the first accepted occurrence so a survival policy controls insertion
priority.

`Duplicates::Allow` keeps all valid occurrences. Equal genomes occupy separate positions,
can be selected as separate parents, and contribute separately to statistics. In this mode
`PlaceCompetition` allows a new evaluation of the same genome to compete for a parent's place.
Each population member still joins the next generation at most once: the built-in survival
policies do not add another copy of a member that the next generation already holds as an
elite. The algorithms add elites by `Generation::insert_member`, which records the member each
copy was taken from, so that an elite counts as that occurrence of a repeated genome rather than
another with the same score. Allowing duplicates does not guarantee a full generation when candidate validity or a
custom survival policy leaves too few survivors.

`Evolution` reads the algorithm's rule when it forms the initial population, and the rule is
then fixed on the population, the only holder of the rule during a run. `next_generation`
creates each generation under the population's rule, and `replace` and `advance` preserve it: if
a generation of another population allows duplicates that this population denies, `advance`
keeps only the best copy of each genome. `Generation::new(size, duplicates)` creates a
generation under any rule, for code that assembles generations itself.

## Reproducibility

The runner and reproduction assign streams by input/candidate index. Breeding, evaluation,
and survival have separate streams. Indexed collection retains logical order, and sorting is
stable for equal scores. The same source version, inputs, seed, deterministic reset/adaptation
hooks, and stopping decisions therefore produce the same observations across thread counts.
Custom batch evaluators must preserve these properties themselves. Elapsed-time stopping or
uncontrolled external state removes that guarantee.

Stochastic evaluation is supported, but score observations are not estimates with uncertainty.
The engine neither aggregates repeated samples nor reevaluates surviving parents automatically,
including when a model changes its state in `prepare`. Best-so-far means the best stored
observation under the configured scalar objective. `RunState` stores the current population and
summary counters, not every preceding population; retain any additional history in the callback.

## Boundaries for future algorithms

Pareto optimization needs a fitness/ranking/archive design across population ordering,
selection, survivor choice, history, and stopping. A vector of objectives cannot be substituted
for `f64` in only the evaluator while preserving those contracts. Similarly, checkpoint/resume,
island migration, and asynchronous steady-state evolution require lifecycle changes beyond
the current generation loop. These are separate extensions; the present public API does not
claim to implement them.
