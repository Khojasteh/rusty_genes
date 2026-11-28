use rusty_genes::*;

fn scored(genome: u8, score: f64) -> ScoredGenome<u8> {
    let mut individual = ScoredGenome::new(genome);
    individual.set_score(score);
    individual
}

#[test]
fn the_duplicates_rule_controls_normalization_replacement_and_statistics() {
    for objective in [Objective::Maximize, Objective::Minimize] {
        for duplicates in [Duplicates::Deny, Duplicates::Allow] {
            let mut population = Population::with_options(
                vec![scored(1, 1.0), scored(1, 3.0), scored(2, f64::NAN)],
                objective,
                duplicates,
            )
            .unwrap();
            let best = if objective == Objective::Maximize {
                3.0
            } else {
                1.0
            };
            assert_eq!(population.fittest().score(), best);
            assert_eq!(population.objective(), objective);
            assert_eq!(population.duplicates(), duplicates);
            if duplicates == Duplicates::Allow {
                assert_eq!(population.len(), 2);
                assert_eq!(population.stats().avg(), 2.0);
            } else {
                assert_eq!(population.len(), 1);
                assert_eq!(population.stats().avg(), best);
            }
            let mut replacements = vec![scored(4, 5.0), scored(4, 7.0)];
            population.replace(&mut replacements).unwrap();
            assert_eq!(
                population.len(),
                if duplicates == Duplicates::Allow {
                    2
                } else {
                    1
                }
            );
            assert_eq!(population.duplicates(), duplicates);
            assert_eq!(
                population.stats().avg(),
                if duplicates == Duplicates::Allow {
                    6.0
                } else if objective == Objective::Maximize {
                    7.0
                } else {
                    5.0
                }
            );
        }
    }
}

#[test]
fn generation_enforces_validity_and_capacity_under_both_duplicates_rules() {
    for duplicates in [Duplicates::Deny, Duplicates::Allow] {
        let mut generation = Generation::new(2, duplicates);
        assert!(generation.insert(scored(1, 1.0)));
        assert!(!generation.insert(scored(2, f64::INFINITY)));
        assert_eq!(
            generation.insert(scored(1, 2.0)),
            duplicates == Duplicates::Allow
        );
        if duplicates == Duplicates::Deny {
            assert!(generation.insert(scored(2, 2.0)));
        }
        assert!(generation.is_full());
        assert!(!generation.insert(scored(3, 3.0)));
        generation.clear();
        assert_eq!(generation.duplicates(), duplicates);
        assert!(generation.insert(scored(1, 5.0)));
    }
}

#[test]
fn a_next_generation_has_the_duplicates_rule_of_its_population() {
    for duplicates in [Duplicates::Deny, Duplicates::Allow] {
        let population =
            Population::with_options(vec![scored(0, 0.0)], Objective::Maximize, duplicates)
                .unwrap();
        let generation = population.next_generation(2);
        assert_eq!(generation.duplicates(), duplicates);
        assert_eq!(generation.size(), 2);
    }
}

#[test]
fn advancing_keeps_the_duplicates_rule_of_the_population() {
    // A population that denies duplicates keeps the best copy of each genome from a generation
    // of another population that allows them.
    let mut denying =
        Population::with_options(vec![scored(1, 1.0)], Objective::Maximize, Duplicates::Deny)
            .unwrap();
    let mut generation = Generation::new(3, Duplicates::Allow);
    for (genome, score) in [(2, 2.0), (2, 3.0), (3, 1.0)] {
        assert!(generation.insert(scored(genome, score)));
    }
    denying.advance(&mut generation).unwrap();
    assert_eq!(
        denying
            .iter()
            .map(|individual| (*individual.genome(), individual.score()))
            .collect::<Vec<_>>(),
        [(3, 1.0), (2, 3.0)]
    );
    assert_eq!(denying.duplicates(), Duplicates::Deny);

    // A generation without duplicates is a valid population that allows them.
    let mut allowing =
        Population::with_options(vec![scored(1, 1.0)], Objective::Maximize, Duplicates::Allow)
            .unwrap();
    let mut generation = Generation::new(2, Duplicates::Deny);
    for (genome, score) in [(2, 2.0), (3, 1.0)] {
        assert!(generation.insert(scored(genome, score)));
    }
    allowing.advance(&mut generation).unwrap();
    assert_eq!(allowing.len(), 2);
    assert_eq!(allowing.duplicates(), Duplicates::Allow);
}

#[test]
fn advance_retains_multiplicity_and_recomputes_statistics() {
    let mut population =
        Population::with_options(vec![scored(0, 0.0)], Objective::Minimize, Duplicates::Allow)
            .unwrap();
    assert_eq!(population.stats().avg(), 0.0);
    let mut next = Generation::new(3, Duplicates::Allow);
    for (genome, score) in [(1, 3.0), (2, 4.0), (1, 2.0)] {
        assert!(next.insert(scored(genome, score)));
    }
    population.advance(&mut next).unwrap();
    assert_eq!(
        population.iter().map(Individual::score).collect::<Vec<_>>(),
        [4.0, 3.0, 2.0]
    );
    assert_eq!(population.stats().avg(), 3.0);
    assert!(next.is_empty());
    assert_eq!(next.duplicates(), Duplicates::Allow);
}

struct Constant;

impl EvolutionModel for Constant {
    type Individual = ScoredGenome<u8>;
    fn crossover(
        &self,
        first: &ScoredGenome<u8>,
        _: &ScoredGenome<u8>,
        _: &mut Rng,
    ) -> ScoredGenome<u8> {
        first.clone()
    }
    fn mutate(&self, _: &mut ScoredGenome<u8>, _: &mut Rng) {}
    fn evaluate(
        &self,
        individual: &mut ScoredGenome<u8>,
        _: &mut Rng,
    ) -> Result<(), EvolutionError> {
        individual.set_score(1.0);
        Ok(())
    }
}

impl DiversityModel for Constant {
    fn diversity(&self, _: &Population<ScoredGenome<u8>>) -> f64 {
        0.0
    }
}

fn survival(choice: usize) -> Box<dyn SurvivalPolicy<ScoredGenome<u8>>> {
    match choice {
        0 => Box::new(FamilyCompetition),
        1 => Box::new(Generational),
        2 => Box::new(PlaceCompetition),
        _ => unreachable!(),
    }
}

fn check_run<A: EvolutionAlgorithm<Model = Constant>>(algorithm: A, duplicates: Duplicates) {
    let expected = if duplicates == Duplicates::Allow {
        8
    } else {
        1
    };
    let mut observed = Vec::new();
    let result = algorithm
        .into_evolution()
        .with_seed(9)
        .with_generation_limit(3)
        .with_progress(|state| observed.push(state.population().len()))
        .run_with(|_, _, _| Ok(ScoredGenome::new(0)))
        .unwrap();
    assert_eq!(observed, vec![expected; 4]);
    assert_eq!(result.state().population().duplicates(), duplicates);
    assert_eq!(result.state().generation(), 3);
}

#[test]
fn all_algorithms_and_survival_policies_respect_explicit_multiplicity() {
    for duplicates in [Duplicates::Deny, Duplicates::Allow] {
        for choice in 0..3 {
            let ga = GeneticAlgorithm::new(Constant)
                .with_population_size(8)
                .unwrap()
                .with_duplicates(duplicates)
                .with_survival(survival(choice));
            check_run(ga, duplicates);

            let aga = AdaptiveGeneticAlgorithm::new(Constant)
                .with_population_size(8)
                .unwrap()
                .with_duplicates(duplicates)
                .with_survival(survival(choice));
            check_run(aga, duplicates);

            let dgga = DiversityGuidedGeneticAlgorithm::new(Constant)
                .with_population_size(8)
                .unwrap()
                .with_duplicates(duplicates)
                .with_survival(survival(choice));
            check_run(dgga, duplicates);
        }
    }
}

#[test]
fn place_competition_accepts_better_evaluations_of_repeated_genomes_when_allowed() {
    let population = Population::with_options(
        vec![scored(1, 1.0), scored(1, 2.0)],
        Objective::Maximize,
        Duplicates::Allow,
    )
    .unwrap();
    let mut next = Generation::new(2, Duplicates::Allow);
    PlaceCompetition.select_survivors(
        &population,
        vec![
            Candidate::new(scored(1, 3.0), 0, None),
            Candidate::new(scored(1, 4.0), 1, None),
        ],
        &mut next,
        &mut Rng::from_seed(0),
    );
    assert_eq!(
        next.iter().map(Individual::score).collect::<Vec<_>>(),
        [4.0, 3.0]
    );
}

/// Runs `policy` with duplicates allowed and the fittest member already held as an elite, and returns
/// the genomes and scores that the next generation holds afterwards.
fn survivors_after_elite(
    policy: &dyn SurvivalPolicy<ScoredGenome<u8>>,
    candidate_score: f64,
) -> Vec<(u8, f64)> {
    // Two occurrences of genome 2 hold separate places; the fittest is copied as an elite.
    let population = Population::with_options(
        vec![scored(1, 1.0), scored(2, 3.0), scored(2, 3.0)],
        Objective::Maximize,
        Duplicates::Allow,
    )
    .unwrap();
    let mut next = Generation::new(3, Duplicates::Allow);
    assert!(next.insert(population.fittest().clone()));
    // Neither candidate can survive, so every remaining place comes from the population.
    let candidates = vec![
        Candidate::new(scored(3, candidate_score), 2, None),
        Candidate::new(scored(3, candidate_score), 1, None),
    ];
    policy.select_survivors(&population, candidates, &mut next, &mut Rng::from_seed(0));
    let mut survivors = next
        .iter()
        .map(|individual| (*individual.genome(), individual.score()))
        .collect::<Vec<_>>();
    survivors.sort_by(|a, b| a.partial_cmp(b).unwrap());
    survivors
}

/// Each occurrence in the population joins once, whether as the elite or as a survivor.
const EACH_MEMBER_ONCE: [(u8, f64); 3] = [(1, 1.0), (2, 3.0), (2, 3.0)];

#[test]
fn family_competition_does_not_copy_an_elite_again_when_duplicates_are_allowed() {
    assert_eq!(
        survivors_after_elite(&FamilyCompetition, 0.5),
        EACH_MEMBER_ONCE
    );
}

#[test]
fn place_competition_does_not_copy_an_elite_again_when_duplicates_are_allowed() {
    assert_eq!(
        survivors_after_elite(&PlaceCompetition, 0.5),
        EACH_MEMBER_ONCE
    );
}

#[test]
fn generational_survival_does_not_copy_an_elite_again_when_duplicates_are_allowed() {
    assert_eq!(
        survivors_after_elite(&Generational, f64::NAN),
        EACH_MEMBER_ONCE
    );
}

/// Selects the elite of a population of three in which two occurrences of genome 2 tie, as the
/// built-in algorithms do, then lets `policy` choose the survivors among `candidates`, and
/// returns the scores that the next generation holds.
fn scores_after_tied_elite(
    policy: &dyn SurvivalPolicy<ScoredGenome<u8>>,
    candidates: Vec<Candidate<ScoredGenome<u8>>>,
) -> Vec<f64> {
    let population = Population::with_options(
        vec![scored(1, 1.0), scored(2, 2.0), scored(2, 2.0)],
        Objective::Maximize,
        Duplicates::Allow,
    )
    .unwrap();
    let algorithm = GeneticAlgorithm::new(Constant)
        .with_population_size(3)
        .unwrap()
        .with_elitism_rate(0.34)
        .unwrap()
        .with_duplicates(Duplicates::Allow);
    let mut next = population.next_generation(3);
    algorithm.select_elites(&population, &mut next);
    assert_eq!(next.len(), 1);
    policy.select_survivors(&population, candidates, &mut next, &mut Rng::from_seed(0));
    let mut scores = next.iter().map(Individual::score).collect::<Vec<_>>();
    scores.sort_by(f64::total_cmp);
    scores
}

#[test]
fn place_competition_keeps_the_tied_occurrence_whose_place_was_not_taken() {
    // A fitter candidate takes the place of the elite, the last occurrence of genome 2. The
    // other occurrence keeps its place, so the least fit member is left out.
    let candidates = vec![Candidate::new(scored(3, 3.0), 2, None)];
    assert_eq!(
        scores_after_tied_elite(&PlaceCompetition, candidates),
        [2.0, 2.0, 3.0]
    );
}

#[test]
fn family_competition_keeps_a_tied_parent_that_its_candidate_does_not_beat() {
    // The first candidate loses to the occurrence of genome 2 that is not the elite, so that
    // occurrence survives before the fitter candidates fill the generation.
    let candidates = vec![
        Candidate::new(scored(4, 0.5), 1, None),
        Candidate::new(scored(3, 3.0), 2, None),
        Candidate::new(scored(5, 4.0), 0, None),
    ];
    assert_eq!(
        scores_after_tied_elite(&FamilyCompetition, candidates),
        [2.0, 2.0, 3.0]
    );
}

#[test]
fn a_generation_tells_which_member_each_carried_copy_was_taken_from() {
    let population = Population::with_options(
        vec![scored(1, 1.0), scored(2, 2.0), scored(2, 2.0)],
        Objective::Maximize,
        Duplicates::Allow,
    )
    .unwrap();
    let mut next = population.next_generation(3);
    // Two copies of the same genome and score, of which only the first records its member.
    assert!(next.insert_member(&population, 1));
    assert!(next.insert(population[2].clone()));
    assert_eq!(next.member_index(0), Some(1));
    assert_eq!(next.member_index(1), None);

    next.clear();
    assert!(next.insert_member(&population, 2));
    assert_eq!(next.member_index(0), Some(2));
}
