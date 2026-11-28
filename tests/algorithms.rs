#[path = "algorithms/aga.rs"]
mod aga;
#[path = "algorithms/dgga.rs"]
mod dgga;
#[path = "algorithms/ga.rs"]
mod ga;
mod support;

use rusty_genes::*;
use support::*;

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
fn algorithms_and_runs_are_send() {
    fn assert_send<T: Send>() {}
    assert_send::<Evolution<GeneticAlgorithm<WeightedBits>>>();
    assert_send::<Evolution<AdaptiveGeneticAlgorithm<WeightedBits>>>();
    assert_send::<Evolution<DiversityGuidedGeneticAlgorithm<WeightedBits>>>();
}

#[test]
fn a_single_candidate_can_evolve_in_every_algorithm() {
    let model = || WeightedBits::new(vec![1.0], Objective::Maximize);
    let mut ga = genetic_algorithm(model(), 1, 0.0).into_evolution();
    let mut aga = AdaptiveGeneticAlgorithm::new(model())
        .with_population_size(1)
        .unwrap()
        .with_elitism_rate(0.0)
        .unwrap()
        .with_minimum_mutation_rate(1.0)
        .unwrap()
        .into_evolution();
    // A single individual has no diversity, so the diversity-guided algorithm explores by
    // mutation.
    let mut dgga = DiversityGuidedGeneticAlgorithm::new(model())
        .with_population_size(1)
        .unwrap()
        .with_elitism_rate(0.0)
        .unwrap()
        .into_evolution();
    let limits = Limits::new().generations(3);
    let ga_result = ga
        .evolve_population(vec![BitGenome::from(vec![false])], |s| limits.check(s))
        .unwrap();
    let aga_result = aga
        .evolve_population(vec![BitGenome::from(vec![false])], |s| limits.check(s))
        .unwrap();
    let dgga_result = dgga
        .evolve_population(vec![BitGenome::from(vec![false])], |s| limits.check(s))
        .unwrap();
    for outcome in [ga_result, aga_result, dgga_result] {
        let state = outcome.state();
        assert_eq!(state.generation(), 3);
        assert_eq!(state.population().len(), 1);
        assert_eq!(state.fittest_so_far().genes, vec![true]);
        assert_eq!(state.fittest_so_far().score(), 1.0);
    }
}

#[test]
fn setters_reject_values_outside_their_ranges() {
    fn rejected<T>(expected: &str, result: Result<T, InvalidParameter>) {
        assert!(matches!(
            result,
            Err(InvalidParameter { name, .. }) if name == expected
        ));
    }
    let model = || WeightedBits::new(vec![1.0], Objective::Maximize);

    let ga = || GeneticAlgorithm::new(model());
    rejected("population_size", ga().with_population_size(0));
    rejected("elitism_rate", ga().with_elitism_rate(1.0));
    rejected("crossover_rate", ga().with_crossover_rate(1.5));
    rejected("mutation_rate", ga().with_mutation_rate(f64::NAN));

    let aga = || AdaptiveGeneticAlgorithm::new(model());
    rejected("population_size", aga().with_population_size(0));
    rejected("elitism_rate", aga().with_elitism_rate(-0.1));
    rejected("crossover_rate", aga().with_crossover_rate(1.5));
    rejected(
        "subaverage_crossover_rate",
        aga().with_subaverage_crossover_rate(-0.5),
    );
    rejected("mutation_rate", aga().with_mutation_rate(f64::NAN));
    rejected(
        "subaverage_mutation_rate",
        aga().with_subaverage_mutation_rate(2.0),
    );
    rejected(
        "minimum_mutation_rate",
        aga().with_minimum_mutation_rate(-0.005),
    );

    let dgga = || DiversityGuidedGeneticAlgorithm::new(model());
    rejected("population_size", dgga().with_population_size(0));
    rejected("elitism_rate", dgga().with_elitism_rate(1.0));
    rejected(
        "low_diversity",
        dgga().with_diversity_thresholds(-0.1, 0.25),
    );
    rejected("high_diversity", dgga().with_diversity_thresholds(0.1, 1.5));
    rejected("low_diversity", dgga().with_diversity_thresholds(0.5, 0.25));
}

#[test]
fn setters_accept_the_bounds_of_their_ranges() -> Result<(), EvolutionError> {
    let model = || WeightedBits::new(vec![1.0], Objective::Maximize);
    let ga = GeneticAlgorithm::new(model())
        .with_population_size(1)?
        .with_elitism_rate(0.0)?
        .with_crossover_rate(1.0)?
        .with_mutation_rate(0.0)?
        .with_selector(TournamentSelection::new(1)?);
    assert_eq!(
        (ga.population_size(), ga.elitism_rate()),
        (1, 0.0),
        "population size and elitism rate"
    );
    assert_eq!((ga.crossover_rate(), ga.mutation_rate()), (1.0, 0.0));
    assert_eq!(ga.reproduction().selector().size(), 1);

    let aga = AdaptiveGeneticAlgorithm::new(model())
        .with_subaverage_crossover_rate(0.0)?
        .with_subaverage_mutation_rate(1.0)?
        .with_minimum_mutation_rate(1.0)?;
    assert_eq!(
        (
            aga.subaverage_crossover_rate(),
            aga.subaverage_mutation_rate(),
            aga.minimum_mutation_rate()
        ),
        (0.0, 1.0, 1.0)
    );

    // Equal thresholds are allowed, and both bounds of the range are.
    let dgga = DiversityGuidedGeneticAlgorithm::new(model())
        .with_diversity_thresholds(0.0, 0.0)?
        .with_diversity_thresholds(1.0, 1.0)?;
    assert_eq!((dgga.low_diversity(), dgga.high_diversity()), (1.0, 1.0));
    Ok(())
}

#[test]
fn boxed_selectors_and_survival_policies_breed_like_their_concrete_types() {
    // Records the genomes of every generation of a seeded run.
    fn run<A: EvolutionAlgorithm<Model = WeightedBits>>(algorithm: A) -> Vec<Vec<Vec<bool>>> {
        let mut generations = Vec::new();
        let genes = (0..12).map(|i| i % 2 == 0).collect::<Vec<_>>();
        let limits = Limits::new().generations(5);
        algorithm
            .into_evolution()
            .with_seed(7)
            .run(&genes, |state| {
                let mut genomes = state
                    .population()
                    .iter()
                    .map(|individual| individual.genes.clone())
                    .collect::<Vec<_>>();
                genomes.sort();
                generations.push(genomes);
                limits.check(state)
            })
            .unwrap();
        assert_eq!(generations.len(), 6);
        generations
    }
    let model = || WeightedBits::new((1..=12).map(f64::from).collect(), Objective::Maximize);
    let concrete = GeneticAlgorithm::new(model())
        .with_selector(RankSelection::new())
        .with_survival(Generational);
    // A mechanism and a policy chosen at run time, such as from a configuration.
    let survival: Box<dyn SurvivalPolicy<BitGenome>> = Box::new(Generational);
    let boxed = GeneticAlgorithm::new(model())
        .with_selector(SelectionStrategy::Rank.create_selector().unwrap())
        .with_survival(survival);
    assert_eq!(run(concrete), run(boxed));
}

#[test]
fn invalid_initial_genomes_are_rejected() {
    let mut evolution =
        GeneticAlgorithm::new(WeightedBits::new(vec![1.0], Objective::Maximize)).into_evolution();
    assert!(matches!(
        evolution.evolve_population(vec![BitGenome::from(vec![])], |_| {
            std::ops::ControlFlow::Continue(())
        }),
        Err(EvolutionError::EmptyPopulation)
    ));
}
