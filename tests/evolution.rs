mod support;
use rusty_genes::*;
use std::{cell::RefCell, ops::ControlFlow, sync::Mutex, time::Duration};
use support::*;

fn evolution(objective: Objective, goal: Option<f64>) -> Evolution<GeneticAlgorithm<WeightedBits>> {
    let mut model = WeightedBits::new(vec![6.0], objective);
    model.goal = goal;
    GeneticAlgorithm::new(model)
        .with_population_size(1)
        .unwrap()
        .with_elitism_rate(0.0)
        .unwrap()
        .with_mutation_rate(1.0)
        .unwrap()
        .into_evolution()
        .with_seed(1)
}

fn genetic_algorithm<M: EvolutionModel>(
    model: M,
    size: usize,
    elitism: f64,
) -> GeneticAlgorithm<M> {
    GeneticAlgorithm::new(model)
        .with_population_size(size)
        .and_then(|algorithm| algorithm.with_elitism_rate(elitism))
        .and_then(|algorithm| algorithm.with_mutation_rate(1.0))
        .unwrap()
}

#[test]
fn goals_stop_at_equality_or_beyond_in_both_directions() {
    for (objective, initial, goal, expected) in [
        (Objective::Maximize, false, 6.0, 6.0),
        (Objective::Maximize, false, 5.0, 6.0),
        (Objective::Minimize, true, 0.0, 0.0),
        (Objective::Minimize, true, 1.0, 0.0),
    ] {
        let evolution = evolution(objective, Some(goal));
        let mut observed = Vec::new();
        let initial = evolution.algorithm().model().individual(&[initial]);
        let outcome = evolution
            .with_generation_limit(20)
            .with_progress(|s| observed.push(s.population().fittest().score()))
            .evolve_population(vec![initial])
            .unwrap();
        assert_eq!(outcome.reason(), &StopReason::GoalReached);
        assert_eq!(outcome.state().fittest_so_far().score(), expected);
        assert_eq!(outcome.state().generation(), 1);
        // The callback does not observe the generation that reaches the goal.
        assert_eq!(observed.len(), 1);
        assert_ne!(observed.last(), Some(&expected));
    }
}

#[test]
fn an_initial_goal_is_reported_without_breeding() {
    for (objective, initial, goal) in [
        (Objective::Maximize, true, 6.0),
        (Objective::Maximize, true, 5.0),
        (Objective::Minimize, false, 0.0),
        (Objective::Minimize, false, 1.0),
    ] {
        let mut observations = 0;
        let outcome = evolution(objective, Some(goal))
            .with_generation_limit(3)
            .with_progress(|_| observations += 1)
            .evolve_population(vec![BitGenome::from(vec![initial])])
            .unwrap();
        assert_eq!(outcome.reason(), &StopReason::GoalReached);
        assert_eq!(outcome.state().generation(), 0);
        assert_eq!(outcome.state().fittest_so_far().genes, vec![initial]);
        assert_eq!(observations, 0);
    }
}

#[test]
fn limits_stop_runs_without_a_reachable_goal() {
    for goal in [None, Some(100.0)] {
        let outcome = evolution(Objective::Maximize, goal)
            .with_generation_limit(3)
            .evolve_population(vec![BitGenome::from(vec![false])])
            .unwrap();
        assert_eq!(outcome.reason(), &StopReason::GenerationLimit);
        assert_eq!(outcome.state().generation(), 3);
        assert_eq!(outcome.state().fittest_so_far().score(), 6.0);
    }
}

#[test]
fn each_limit_has_its_own_setter() {
    let evolution = evolution(Objective::Maximize, None);
    assert_eq!(evolution.generation_limit(), None);
    assert_eq!(evolution.stagnation_limit(), None);
    assert_eq!(evolution.time_limit(), None);

    let mut evolution = evolution
        .with_generation_limit(5)
        .with_stagnation_limit(2)
        .with_time_limit(Duration::from_secs(60));
    assert_eq!(evolution.generation_limit(), Some(5));
    assert_eq!(evolution.stagnation_limit(), Some(2));
    assert_eq!(evolution.time_limit(), Some(Duration::from_secs(60)));
    // The single bit is set by the first generation and cannot improve afterwards.
    let outcome = evolution
        .evolve_population(vec![BitGenome::from(vec![false])])
        .unwrap();
    assert_eq!(outcome.reason(), &StopReason::StagnationLimit);
    assert_eq!(outcome.state().generation(), 3);

    evolution.set_stagnation_limit(None);
    evolution.set_time_limit(Some(Duration::ZERO));
    let outcome = evolution
        .evolve_population(vec![BitGenome::from(vec![false])])
        .unwrap();
    assert_eq!(outcome.reason(), &StopReason::TimeLimit);
    assert_eq!(outcome.state().generation(), 0);

    evolution.set_time_limit(None);
    evolution.set_generation_limit(Some(4));
    let outcome = evolution
        .evolve_population(vec![BitGenome::from(vec![false])])
        .unwrap();
    assert_eq!(outcome.reason(), &StopReason::GenerationLimit);
    assert_eq!(outcome.state().generation(), 4);
    assert_eq!(evolution.stagnation_limit(), None);
    assert_eq!(evolution.time_limit(), None);
}

#[test]
fn the_progress_callback_observes_a_generation_before_its_limits_are_checked() {
    let mut observed = Vec::new();
    let outcome = evolution(Objective::Maximize, None)
        .with_generation_limit(3)
        .with_progress(|s| observed.push(s.generation()))
        .evolve_population(vec![BitGenome::from(vec![false])])
        .unwrap();
    assert_eq!(outcome.reason(), &StopReason::GenerationLimit);
    // The callback also observes the generation at which the limit stops the run.
    assert_eq!(observed, [0, 1, 2, 3]);

    // When both stop the same generation, the callback's reason takes precedence.
    let outcome = evolution(Objective::Maximize, None)
        .with_generation_limit(0)
        .with_progress(|_| ControlFlow::Break(StopReason::Interrupted))
        .evolve_population(vec![BitGenome::from(vec![false])])
        .unwrap();
    assert_eq!(outcome.reason(), &StopReason::Interrupted);
}

#[test]
fn the_time_limit_counts_time_spent_in_the_progress_callback() {
    let budget = Duration::from_millis(150);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let outcome = pool.install(|| {
        evolution(Objective::Maximize, None)
            .with_time_limit(budget)
            .with_progress(|state| {
                if state.generation() == 0 {
                    std::thread::sleep(budget);
                }
            })
            .evolve_population(vec![BitGenome::from(vec![false])])
            .unwrap()
    });

    assert_eq!(outcome.reason(), &StopReason::TimeLimit);
    assert_eq!(outcome.state().generation(), 0);
}

#[test]
fn a_run_stops_with_the_reason_its_callback_gives() {
    for reason in [StopReason::Interrupted, StopReason::Custom("enough".into())] {
        let outcome = evolution(Objective::Maximize, None)
            .with_progress(|s| {
                if s.generation() < 2 {
                    ControlFlow::Continue(())
                } else {
                    ControlFlow::Break(reason.clone())
                }
            })
            .evolve_population(vec![BitGenome::from(vec![false])])
            .unwrap();
        assert_eq!(outcome.reason(), &reason);
        assert_eq!(outcome.state().generation(), 2);
    }
}

#[test]
#[should_panic(expected = "the goal score of the model must be finite, but is NaN")]
fn a_non_finite_goal_score_panics_before_progress() {
    let _ = evolution(Objective::Maximize, Some(f64::NAN))
        .with_progress(|_| -> ControlFlow<StopReason> { panic!("invalid goal reached progress") })
        .evolve_population(vec![BitGenome::from(vec![false])]);
}

#[test]
fn each_run_takes_its_goal_from_its_own_initial_population() {
    /// A model that records the best initial score of every population it takes a goal from.
    struct RecordedGoals(WeightedBits, Mutex<Vec<f64>>);

    impl EvolutionModel for RecordedGoals {
        type Individual = BitGenome;
        fn goal_score(&self, initial_population: &Population<BitGenome>) -> Option<f64> {
            let score = initial_population.fittest().score();
            self.1.lock().unwrap().push(score);
            Some(score + 1.0)
        }
        fn crossover(&self, first: &BitGenome, second: &BitGenome, rng: &mut Rng) -> BitGenome {
            self.0.crossover(first, second, rng)
        }
        fn mutate(&self, individual: &mut BitGenome, rng: &mut Rng) {
            self.0.mutate(individual, rng);
        }
        fn evaluate(
            &self,
            individual: &mut BitGenome,
            rng: &mut Rng,
        ) -> Result<(), EvolutionError> {
            self.0.evaluate(individual, rng)
        }
    }

    let model = RecordedGoals(
        WeightedBits::new(vec![1.0, 2.0], Objective::Maximize),
        Mutex::new(Vec::new()),
    );
    let mut evolution = genetic_algorithm(model, 1, 0.0)
        .into_evolution()
        .with_seed(0)
        .with_generation_limit(3);
    for genes in [vec![true, false], vec![false, false]] {
        evolution
            .evolve_population(vec![BitGenome::from(genes)])
            .unwrap();
    }
    assert_eq!(
        *evolution.algorithm().model().1.lock().unwrap(),
        vec![1.0, 0.0]
    );
}

#[test]
fn all_entry_points_and_both_algorithms_stop_at_the_goal() {
    fn assert_goal_reached(outcome: Outcome<BitGenome>, genes: Vec<bool>) {
        assert_eq!(outcome.reason(), &StopReason::GoalReached);
        assert_eq!(outcome.state().generation(), 1);
        assert_eq!(outcome.into_fittest_so_far().genes, genes);
    }

    // The callback records into a shared cell, so that the record can be read between runs.
    let generations = RefCell::new(Vec::new());
    let mut ga = evolution(Objective::Maximize, Some(6.0))
        .with_generation_limit(20)
        .with_progress(|s| generations.borrow_mut().push(s.generation()));
    let outcome = ga.run(&vec![false]);
    assert_goal_reached(outcome.unwrap(), vec![true]);
    assert_eq!(generations.take(), vec![0]);
    let outcome = ga.evolve_individual(BitGenome::from(vec![false]));
    assert_goal_reached(outcome.unwrap(), vec![true]);
    assert_eq!(generations.take(), vec![0]);
    let mut model = WeightedBits::new(vec![6.0], Objective::Minimize);
    model.goal = Some(0.0);
    let mut aga = AdaptiveGeneticAlgorithm::new(model)
        .with_population_size(1)
        .unwrap()
        .with_elitism_rate(0.0)
        .unwrap()
        .with_minimum_mutation_rate(1.0)
        .unwrap()
        .into_evolution()
        .with_generation_limit(20)
        .with_progress(|s| generations.borrow_mut().push(s.generation()));
    let outcome = aga.run(&vec![true]);
    assert_goal_reached(outcome.unwrap(), vec![false]);
    assert_eq!(generations.take(), vec![0]);
}

#[test]
fn every_run_entry_preserves_the_best_genome_across_worse_generations() {
    for (objective, initial) in [(Objective::Maximize, true), (Objective::Minimize, false)] {
        let algorithm = genetic_algorithm(WeightedBits::new(vec![1.0], objective), 1, 0.0)
            .with_survival(Generational);
        // Flipping the single bit with generational survival alternately loses and regains
        // the best solution. After three generations the current solution is worse.
        let last_genome = RefCell::new(Vec::new());
        let mut evolution = algorithm
            .into_evolution()
            .with_seed(0)
            .with_generation_limit(3)
            .with_progress(|s| *last_genome.borrow_mut() = s.population().fittest().genes.clone());
        let best = evolution.run(&vec![initial]).unwrap().into_fittest_so_far();
        assert_eq!(best.genes, vec![initial]);
        assert_eq!(*last_genome.borrow(), vec![!initial]);
        let best = evolution
            .evolve_individual(BitGenome::from(vec![initial]))
            .unwrap()
            .into_fittest_so_far();
        assert_eq!(best.genes, vec![initial]);
        let outcome = evolution
            .evolve_population(vec![BitGenome::from(vec![initial])])
            .unwrap();
        let state = outcome.state();
        assert_eq!(state.population().fittest().genes, vec![!initial]);
        assert_eq!(state.fittest_so_far().genes, vec![initial]);
        assert_eq!(state.stagnation(), 3);
    }
}

#[test]
fn seeded_runs_are_independent_of_thread_count() {
    let run = |threads, seed| {
        let model = WeightedBits::new((1..=16).map(|v| v as f64).collect(), Objective::Maximize);
        let mut evolution = AdaptiveGeneticAlgorithm::new(model)
            .with_population_size(20)
            .unwrap()
            .into_evolution()
            .with_seed(seed)
            .with_generation_limit(4);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                evolution
                    .evolve_population(
                        (0..16)
                            .map(|i| BitGenome::from((0..16).map(|j| i == j).collect::<Vec<_>>()))
                            .collect(),
                    )
                    .unwrap()
                    .into_state()
                    .into_population()
                    .to_vec()
            })
    };
    assert_eq!(run(1, 5), run(4, 5));
    assert_ne!(run(4, 5), run(4, 6));
}

/// A model that mutates more bits in each generation of a run, and records how many bits it
/// mutates at a time.
struct Strengthening {
    bits: WeightedBits,
    strength: usize,
    strengths: Mutex<Vec<usize>>,
}

impl Strengthening {
    fn new() -> Self {
        Self {
            bits: WeightedBits::new(vec![1.0; 8], Objective::Maximize),
            strength: 1,
            strengths: Mutex::new(Vec::new()),
        }
    }
}

impl EvolutionModel for Strengthening {
    type Individual = BitGenome;
    fn start_run(&mut self) {
        self.strength = 1;
    }
    fn prepare(&mut self, _: &RunState<BitGenome>) {
        self.strength += 1;
    }
    fn crossover(&self, first: &BitGenome, second: &BitGenome, rng: &mut Rng) -> BitGenome {
        self.bits.crossover(first, second, rng)
    }
    fn mutate(&self, individual: &mut BitGenome, rng: &mut Rng) {
        self.strengths.lock().unwrap().push(self.strength);
        for _ in 0..self.strength {
            self.bits.mutate(individual, rng);
        }
    }
    fn evaluate(&self, individual: &mut BitGenome, rng: &mut Rng) -> Result<(), EvolutionError> {
        self.bits.evaluate(individual, rng)
    }
}

impl DiversityModel for Strengthening {
    fn diversity(&self, population: &Population<BitGenome>) -> f64 {
        self.bits.diversity(population)
    }
}

/// Asserts that two seeded runs of `algorithm` from the same individual mutate its starting
/// copies at the strength of a new run, and end with the same population.
fn assert_runs_start_afresh<A: EvolutionAlgorithm<Model = Strengthening>>(algorithm: A) {
    let mut evolution = algorithm
        .into_evolution()
        .with_seed(7)
        .with_generation_limit(3);
    let copies = evolution.algorithm().population_size() - 1;
    let mut populations = Vec::new();
    for _ in 0..2 {
        let outcome = evolution
            .evolve_individual(BitGenome::from(vec![false; 8]))
            .unwrap();
        let strengths =
            std::mem::take(&mut *evolution.algorithm().model().strengths.lock().unwrap());
        // The starting copies are mutated before the first generation is prepared.
        assert_eq!(strengths[..copies], vec![1; copies]);
        populations.push(outcome.into_state().into_population().to_vec());
    }
    assert_eq!(populations[0], populations[1]);
}

#[test]
fn every_run_resets_the_algorithm_and_model_before_creating_its_starting_individuals() {
    assert_runs_start_afresh(GeneticAlgorithm::new(Strengthening::new()));
    assert_runs_start_afresh(AdaptiveGeneticAlgorithm::new(Strengthening::new()));
    assert_runs_start_afresh(DiversityGuidedGeneticAlgorithm::new(Strengthening::new()));
}
