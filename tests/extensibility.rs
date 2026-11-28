use rusty_genes::*;
use std::cell::Cell;
use std::hash::{Hash, Hasher};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

/// A genome with its cached score. Equality and hashing use only the genome.
#[derive(Debug, Clone)]
struct Scored<G> {
    genome: G,
    score: f64,
}

impl<G> Scored<G> {
    /// Wraps a genome that has not been evaluated.
    fn new(genome: G) -> Self {
        Self {
            genome,
            score: f64::NAN,
        }
    }

    fn genome(&self) -> &G {
        &self.genome
    }

    /// Invalidates the cached score, then borrows the genome for modification.
    fn genome_mut(&mut self) -> &mut G {
        self.score = f64::NAN;
        &mut self.genome
    }

    fn set_score(&mut self, score: f64) {
        self.score = score;
    }
}

impl<G: PartialEq> PartialEq for Scored<G> {
    fn eq(&self, other: &Self) -> bool {
        self.genome == other.genome
    }
}

impl<G: Hash> Hash for Scored<G> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.genome.hash(state);
    }
}

impl<G: Clone + PartialEq + Hash + Send + Sync> Individual for Scored<G> {
    fn score(&self) -> f64 {
        self.score
    }
}

type Number = Scored<i32>;

fn evaluated(value: i32) -> Number {
    let mut individual = Number::new(value);
    individual.set_score(f64::from(value));
    individual
}

fn genetic_algorithm<M: EvolutionModel>(model: M, size: usize) -> GeneticAlgorithm<M> {
    GeneticAlgorithm::new(model)
        .with_population_size(size)
        .and_then(|algorithm| algorithm.with_elitism_rate(0.0))
        .and_then(|algorithm| algorithm.with_crossover_rate(0.0))
        .and_then(|algorithm| algorithm.with_mutation_rate(1.0))
        .unwrap()
}

fn snapshot(individuals: &[Number]) -> Vec<(i32, u64)> {
    individuals
        .iter()
        .map(|individual| (*individual.genome(), individual.score().to_bits()))
        .collect()
}

/// A batch-only evaluator makes accidental calls to the scalar hook observable errors.
struct BatchOnly {
    batches: Mutex<Vec<Vec<i32>>>,
    fail_on: Option<usize>,
}

impl BatchOnly {
    fn new(fail_on: Option<usize>) -> Self {
        Self {
            batches: Mutex::new(Vec::new()),
            fail_on,
        }
    }
}

impl EvolutionModel for BatchOnly {
    type Individual = Number;

    fn crossover(&self, a: &Number, b: &Number, _: &mut Rng) -> Number {
        Number::new(a.genome() + b.genome())
    }

    fn mutate(&self, individual: &mut Number, _: &mut Rng) {
        *individual.genome_mut() += 10;
    }

    fn evaluate(&self, _: &mut Number, _: &mut Rng) -> Result<(), EvolutionError> {
        Err(EvolutionError::evaluation("scalar hook bypassed the batch"))
    }

    fn evaluate_batch(
        &self,
        mut batch: Batch<'_, Number>,
        _: &mut Rng,
    ) -> Result<(), EvolutionError> {
        let call = {
            let mut batches = self.batches.lock().unwrap();
            let call = batches.len();
            batches.push(batch.iter().map(|i| *i.genome()).collect());
            call
        };
        for individual in batch.iter_mut() {
            individual.set_score(f64::from(*individual.genome()));
        }
        if self.fail_on == Some(call) {
            Err(EvolutionError::evaluation("batch unavailable"))
        } else {
            Ok(())
        }
    }
}

#[test]
fn initialization_and_each_generation_use_one_complete_batch() {
    let mut evolution = genetic_algorithm(BatchOnly::new(None), 4)
        .with_elitism_rate(0.25)
        .unwrap()
        .into_evolution()
        .with_seed(13)
        .with_generation_limit(2);
    let outcome = evolution
        .evolve_population((1..=4).map(Number::new).collect())
        .unwrap();

    assert_eq!(outcome.state().generation(), 2);
    let batches = evolution.algorithm().model().batches.lock().unwrap();
    assert_eq!(batches[0], [1, 2, 3, 4]);
    assert_eq!(batches.iter().map(Vec::len).collect::<Vec<_>>(), [4, 3, 3]);
}

#[test]
fn an_initial_evaluation_failure_returns_before_progress() {
    let observations = Cell::new(0);
    let mut evolution = genetic_algorithm(BatchOnly::new(Some(0)), 2)
        .into_evolution()
        .with_seed(0)
        .with_generation_limit(1)
        .with_progress(|_| observations.set(observations.get() + 1));
    let result = evolution.evolve_population(vec![Number::new(1), Number::new(2)]);

    assert_eq!(
        result.err(),
        Some(EvolutionError::evaluation("batch unavailable"))
    );
    assert_eq!(observations.get(), 0);
    assert_eq!(
        *evolution.algorithm().model().batches.lock().unwrap(),
        [vec![1, 2]]
    );
}

struct CountingSurvival(Arc<AtomicUsize>);

impl SurvivalPolicy<Number> for CountingSurvival {
    fn select_survivors(
        &self,
        _: &Population<Number>,
        candidates: Vec<Candidate<Number>>,
        next: &mut Generation<Number>,
        _: &mut Rng,
    ) {
        self.0.fetch_add(1, Ordering::Relaxed);
        for candidate in candidates {
            next.insert(candidate.into_individual());
        }
    }
}

#[test]
fn failed_offspring_evaluation_preserves_elites_and_does_not_call_survival() {
    let model = BatchOnly::new(Some(0));
    let survival_calls = Arc::new(AtomicUsize::new(0));
    let reproduction = Reproduction::new(TournamentSelection::new(2).unwrap())
        .with_survival(CountingSurvival(survival_calls.clone()));
    let state = RunState::new(Population::new(vec![evaluated(1), evaluated(2)]).unwrap());
    let mut next = Generation::new(3);
    next.insert(evaluated(2));
    let before = snapshot(&next);
    let population_before = snapshot(state.population());
    let result = reproduction.breed_into(
        &model,
        &state,
        &mut next,
        &FixedRates::new(0.0, 1.0).unwrap(),
        &mut Rng::from_seed(1),
    );

    assert_eq!(result, Err(EvolutionError::evaluation("batch unavailable")));
    assert_eq!(survival_calls.load(Ordering::Relaxed), 0);
    assert_eq!(snapshot(&next), before);
    assert_eq!(snapshot(state.population()), population_before);
    assert_eq!(model.batches.lock().unwrap()[0].len(), 2);
}

struct Noisy;

impl EvolutionModel for Noisy {
    type Individual = Number;

    fn crossover(&self, a: &Number, b: &Number, _: &mut Rng) -> Number {
        Number::new((a.genome() + b.genome()) / 2)
    }

    fn mutate(&self, individual: &mut Number, rng: &mut Rng) {
        *individual.genome_mut() += rng.random_range(1..11) as i32;
    }

    fn evaluate(&self, individual: &mut Number, rng: &mut Rng) -> Result<(), EvolutionError> {
        individual.set_score(f64::from(*individual.genome()) + rng.random_f64());
        Ok(())
    }
}

fn noisy_run(threads: usize, seed: u64) -> Vec<Vec<(i32, u64)>> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(|| {
            let algorithm = genetic_algorithm(Noisy, 8).with_survival(Generational);
            let mut observations = Vec::new();
            algorithm
                .into_evolution()
                .with_seed(seed)
                .with_generation_limit(3)
                .with_progress(|state| observations.push(snapshot(state.population())))
                .evolve_population((0..8).map(Number::new).collect())
                .unwrap();
            observations
        })
}

#[test]
fn seeded_stochastic_evaluation_reproduces_genomes_and_score_bits_across_threads() {
    let serial = noisy_run(1, 17);
    assert_eq!(serial.len(), 4);
    assert_eq!(serial, noisy_run(4, 17));
    assert_ne!(serial, noisy_run(4, 18));
}

struct SeveralFailures(AtomicUsize);

impl EvolutionModel for SeveralFailures {
    type Individual = Number;

    fn crossover(&self, a: &Number, _: &Number, _: &mut Rng) -> Number {
        a.clone()
    }

    fn mutate(&self, _: &mut Number, _: &mut Rng) {}

    fn evaluate(&self, individual: &mut Number, _: &mut Rng) -> Result<(), EvolutionError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        match *individual.genome() {
            17 | 42 => Err(EvolutionError::evaluation(individual.genome().to_string())),
            value => {
                individual.set_score(f64::from(value));
                Ok(())
            }
        }
    }
}

#[test]
fn default_batch_finishes_all_evaluations_and_returns_the_first_error_in_input_order() {
    for threads in [1, 4] {
        let model = SeveralFailures(AtomicUsize::new(0));
        let mut individuals = [99, 17, 8, 42].map(Number::new);
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| model.evaluate_batch(Batch::new(&mut individuals), &mut Rng::from_seed(9)));
        assert_eq!(result, Err(EvolutionError::evaluation("17")));
        assert_eq!(model.0.load(Ordering::Relaxed), 4);
        assert_eq!(individuals[0].score(), 99.0);
        assert_eq!(individuals[2].score(), 8.0);
    }
}

struct Repaired(Mutex<Vec<i32>>);

impl EvolutionModel for Repaired {
    type Individual = Number;

    fn crossover(&self, a: &Number, _: &Number, _: &mut Rng) -> Number {
        a.clone()
    }

    fn mutate(&self, individual: &mut Number, _: &mut Rng) {
        *individual.genome_mut() = -5;
    }

    fn improve(&self, individual: &mut Number, _: &mut Rng) {
        assert_eq!(*individual.genome(), -5, "improvement must follow mutation");
        *individual.genome_mut() = -7;
    }

    fn repair(&self, individual: &mut Number, _: &mut Rng) {
        let repaired = individual.genome().abs();
        *individual.genome_mut() = repaired;
    }

    fn evaluate(&self, individual: &mut Number, _: &mut Rng) -> Result<(), EvolutionError> {
        let value = *individual.genome();
        if value < 0 {
            return Err(EvolutionError::evaluation("unrepaired candidate"));
        }
        self.0.lock().unwrap().push(value);
        individual.set_score(f64::from(value));
        Ok(())
    }
}

#[test]
fn repair_handles_initial_seeds_and_runs_after_offspring_improvement() {
    let mut evolution = genetic_algorithm(Repaired(Mutex::new(Vec::new())), 1)
        .into_evolution()
        .with_seed(0)
        .with_generation_limit(1);
    let outcome = evolution.evolve_population(vec![Number::new(-3)]).unwrap();

    assert_eq!(*evolution.algorithm().model().0.lock().unwrap(), [3, 7]);
    assert_eq!(
        snapshot(outcome.state().population()),
        [(7, 7.0f64.to_bits())]
    );
}

struct Initialized {
    base: i32,
    evaluations: AtomicUsize,
}

type Seed = Scored<(usize, i32, u64)>;

impl EvolutionModel for Initialized {
    type Individual = Seed;

    fn start_run(&mut self) {
        self.base = 40;
    }

    fn crossover(&self, a: &Seed, _: &Seed, _: &mut Rng) -> Seed {
        a.clone()
    }

    fn mutate(&self, _: &mut Seed, _: &mut Rng) {}

    fn evaluate(&self, individual: &mut Seed, _: &mut Rng) -> Result<(), EvolutionError> {
        self.evaluations.fetch_add(1, Ordering::Relaxed);
        individual.set_score(individual.genome().0 as f64);
        Ok(())
    }
}

fn factory_run(threads: usize, seed: u64) -> Vec<(usize, i32, u64)> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(|| {
            let model = Initialized {
                base: -1,
                evaluations: AtomicUsize::new(0),
            };
            let mut evolution = genetic_algorithm(model, 8)
                .into_evolution()
                .with_seed(seed)
                .with_generation_limit(0);
            let outcome = evolution
                .run_with(|model, slot, rng| Ok(Seed::new((slot, model.base, rng.next_u64()))))
                .unwrap();
            assert_eq!(
                evolution
                    .algorithm()
                    .model()
                    .evaluations
                    .load(Ordering::Relaxed),
                8
            );
            outcome
                .state()
                .population()
                .iter()
                .map(|individual| *individual.genome())
                .collect()
        })
}

#[test]
fn a_model_aware_factory_sees_reset_state_and_has_reproducible_slot_randomness() {
    let serial = factory_run(1, 23);
    assert_eq!(
        serial.iter().map(|seed| seed.0).collect::<Vec<_>>(),
        (0..8).collect::<Vec<_>>()
    );
    assert!(serial.iter().all(|seed| seed.1 == 40));
    assert_eq!(serial, factory_run(4, 23));
    assert_ne!(serial, factory_run(4, 24));
}

#[test]
fn factory_errors_finish_initialization_but_prevent_evaluation_and_progress() {
    let model = Initialized {
        base: -1,
        evaluations: AtomicUsize::new(0),
    };
    let observations = Cell::new(0);
    let mut evolution = genetic_algorithm(model, 4)
        .into_evolution()
        .with_seed(0)
        .with_generation_limit(1)
        .with_progress(|_| observations.set(observations.get() + 1));
    let initialized = AtomicUsize::new(0);
    let result = evolution.run_with(|model, slot, rng| {
        initialized.fetch_add(1, Ordering::Relaxed);
        if slot == 1 || slot == 3 {
            Err(EvolutionError::initialization(format!("slot {slot}")))
        } else {
            Ok(Seed::new((slot, model.base, rng.next_u64())))
        }
    });

    assert_eq!(result.err(), Some(EvolutionError::initialization("slot 1")));
    assert_eq!(initialized.load(Ordering::Relaxed), 4);
    assert_eq!(
        evolution
            .algorithm()
            .model()
            .evaluations
            .load(Ordering::Relaxed),
        0
    );
    assert_eq!(observations.get(), 0);
}

struct FirstPair;

impl SelectionMechanism<Number> for FirstPair {
    fn sampler<'a>(
        &'a self,
        population: &'a Population<Number>,
        _: usize,
    ) -> Box<dyn Sampler<'a, Number> + 'a> {
        Box::new(PairSampler(population))
    }
}

struct PairSampler<'a>(&'a Population<Number>);

impl<'a> Sampler<'a, Number> for PairSampler<'a> {
    fn population(&self) -> &'a Population<Number> {
        self.0
    }

    fn select(&self, _: &mut Rng) -> (usize, &'a Number) {
        (0, &self.0[0])
    }

    fn select_other(&self, _: &mut Rng, _: usize) -> Option<(usize, &'a Number)> {
        Some((1, &self.0[1]))
    }
}

#[test]
fn single_candidate_breeding_uses_the_batch_hook_and_preserves_parent_lineage() {
    let model = BatchOnly::new(None);
    let population = Population::new(vec![evaluated(2), evaluated(5)]).unwrap();
    let reproduction = Reproduction::new(FirstPair);
    let sampler = reproduction.selector().sampler(&population, 0);
    let candidate = reproduction
        .breed(
            &model,
            &*sampler,
            &FixedRates::new(1.0, 0.0).unwrap(),
            &mut Rng::from_seed(0),
        )
        .unwrap();

    assert_eq!(*model.batches.lock().unwrap(), [vec![7]]);
    assert_eq!(*candidate.individual().genome(), 7);
    assert_eq!(candidate.individual().score(), 7.0);
    assert_eq!(
        (candidate.fittest_parent(), candidate.other_parent()),
        (1, Some(0))
    );
}
