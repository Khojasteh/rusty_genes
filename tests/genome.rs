use rusty_genes::*;
use std::hash::{BuildHasher, RandomState};

#[test]
fn scored_identity_excludes_evaluation_and_mutation_invalidates_it() {
    let mut first = ScoredGenome::new(String::from("solution"));
    let mut second = ScoredGenome::new(String::from("solution"));
    assert!(!first.is_valid());
    first.set_score(3.0);
    second.set_score(9.0);

    assert_eq!(first, second);
    let hasher = RandomState::new();
    assert_eq!(hasher.hash_one(&first), hasher.hash_one(&second));

    let population = Population::new(vec![first.clone(), second]).unwrap();
    assert_eq!(population.len(), 1);
    assert_eq!(population.fittest().score(), 9.0);

    first.genome_mut().push('!');
    assert!(!first.is_valid());
    assert!(first.score().is_nan());
    assert_eq!(first.into_genome(), "solution!");
}

#[test]
fn mutable_access_invalidates_even_without_a_genome_change() {
    let mut candidate = ScoredGenome::new(vec![true]);
    candidate.set_score(1.0);
    let _ = candidate.genome_mut();
    assert!(candidate.score().is_nan());
    assert_eq!(candidate.genome(), &[true]);
}

#[test]
fn failed_evaluation_cannot_leave_a_previous_score() {
    let model = GenomeModel::new(
        |_genome: &String, _rng: &mut Rng| {
            Err(EvolutionError::evaluation("evaluation unavailable"))
        },
        |first: &String, _: &String, _: &mut Rng| first.clone(),
        |_: &mut String, _: &mut Rng| {},
    );
    let mut candidate = ScoredGenome::new(String::from("cached"));
    candidate.set_score(42.0);

    let error = model
        .evaluate(&mut candidate, &mut Rng::from_seed(0))
        .unwrap_err();
    assert_eq!(error, EvolutionError::evaluation("evaluation unavailable"));
    assert!(candidate.score().is_nan());
    assert_eq!(candidate.genome(), "cached");
}

#[test]
fn model_operators_invalidate_scores_and_keep_parent_genomes() {
    let model = GenomeModel::new(
        |genome: &String, _: &mut Rng| Ok(genome.len() as f64),
        |first: &String, second: &String, _: &mut Rng| format!("{first}{second}"),
        |genome: &mut String, _: &mut Rng| genome.push('!'),
    )
    .with_repair(|genome: &mut String, _: &mut Rng| {
        genome.truncate(2);
    });
    let mut first = ScoredGenome::new(String::from("ab"));
    let mut second = ScoredGenome::new(String::from("cd"));
    first.set_score(2.0);
    second.set_score(2.0);
    let mut rng = Rng::from_seed(11);

    let mut child = model.crossover(&first, &second, &mut rng);
    assert_eq!(child.genome(), "abcd");
    assert!(!child.is_valid());
    assert_eq!(first.genome(), "ab");
    assert_eq!(second.genome(), "cd");

    model.evaluate(&mut child, &mut rng).unwrap();
    assert_eq!(child.score(), 4.0);
    model.mutate(&mut child, &mut rng);
    assert_eq!(child.genome(), "abcd!");
    assert!(!child.is_valid());

    model.evaluate(&mut child, &mut rng).unwrap();
    model.repair(&mut child, &mut rng);
    assert_eq!(child.genome(), "ab");
    assert!(!child.is_valid());
    model.evaluate(&mut child, &mut rng).unwrap();
    assert_eq!(child.score(), 2.0);
}

#[test]
fn borrowed_problem_context_and_string_genomes_run_without_custom_individuals() {
    let target = String::from("rust");
    let model = GenomeModel::new(
        |word: &String, _: &mut Rng| Ok(f64::from(u8::from(word != &target))),
        |first: &String, _: &String, _: &mut Rng| first.clone(),
        |word: &mut String, _: &mut Rng| *word = target.to_uppercase(),
    )
    .with_objective(Objective::Minimize)
    .with_goal(0.0)
    .unwrap()
    .with_repair(|word: &mut String, _: &mut Rng| word.make_ascii_lowercase());

    let mut evolution = GeneticAlgorithm::new(model)
        .with_population_size(4)
        .unwrap()
        .with_elitism_rate(0.0)
        .unwrap()
        .with_mutation_rate(1.0)
        .unwrap()
        .into_evolution()
        .with_seed(5)
        .with_generation_limit(2);
    let outcome = evolution
        .run_with(|_, index, _| Ok(ScoredGenome::new(format!("seed-{index}"))))
        .unwrap();

    assert_eq!(outcome.reason(), &StopReason::GoalReached);
    assert_eq!(outcome.state().generation(), 1);
    assert_eq!(
        outcome.state().population().objective(),
        Objective::Minimize
    );
    assert_eq!(outcome.state().fittest_so_far().score(), 0.0);
    assert_eq!(outcome.into_fittest_so_far().into_genome(), target);
}

#[test]
fn a_goal_is_checked_when_it_is_set() {
    let model = || {
        GenomeModel::new(
            |genome: &i32, _rng: &mut Rng| Ok(f64::from(*genome)),
            |first: &i32, _second: &i32, _rng: &mut Rng| *first,
            |_genome: &mut i32, _rng: &mut Rng| {},
        )
    };
    assert!(model().with_goal(-1.5).is_ok());
    for goal in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            model().with_goal(goal),
            Err(InvalidParameter { name: "goal", .. })
        ));
    }
}

#[test]
fn a_batched_model_scores_a_batch_in_order_with_one_call() {
    use std::sync::Mutex;
    let calls = Mutex::new(Vec::new());
    let model = GenomeModel::batched(
        |genomes: Genomes<'_, i32>, scores: &mut [f64], _rng: &mut Rng| {
            calls
                .lock()
                .unwrap()
                .push(genomes.iter().copied().collect::<Vec<_>>());
            for (genome, score) in genomes.iter().zip(scores) {
                // Negative genomes are infeasible and keep their NaN score.
                if *genome >= 0 {
                    *score = f64::from(*genome) * 10.0;
                }
            }
            Ok(())
        },
        |first: &i32, _second: &i32, _rng: &mut Rng| *first,
        |genome: &mut i32, _rng: &mut Rng| *genome += 1,
    );
    let mut rng = Rng::from_seed(1);
    let mut candidates = [3, -1, 2].map(ScoredGenome::new);
    model
        .evaluate_batch(Batch::new(&mut candidates), &mut rng)
        .unwrap();
    assert_eq!(candidates[0].score(), 30.0);
    assert!(!candidates[1].is_valid());
    assert_eq!(candidates[2].score(), 20.0);

    // An empty batch makes no call, and a single genome is scored as a batch of one.
    model.evaluate_batch(Batch::new(&mut []), &mut rng).unwrap();
    let mut single = ScoredGenome::new(4);
    model.evaluate(&mut single, &mut rng).unwrap();
    assert_eq!(single.score(), 40.0);
    assert_eq!(*calls.lock().unwrap(), [vec![3, -1, 2], vec![4]]);
}

#[test]
fn a_failed_batch_leaves_the_scores_of_its_genomes_unchanged() {
    let model = GenomeModel::batched(
        |_genomes: Genomes<'_, i32>, scores: &mut [f64], _rng: &mut Rng| {
            scores.fill(1.0);
            Err(EvolutionError::evaluation("service unavailable"))
        },
        |first: &i32, _second: &i32, _rng: &mut Rng| *first,
        |_genome: &mut i32, _rng: &mut Rng| {},
    );
    let mut candidates = [ScoredGenome::new(1), ScoredGenome::new(2)];
    candidates[0].set_score(5.0);
    let result = model.evaluate_batch(Batch::new(&mut candidates), &mut Rng::from_seed(1));
    assert_eq!(
        result,
        Err(EvolutionError::evaluation("service unavailable"))
    );
    assert_eq!(candidates[0].score(), 5.0);
    assert!(candidates[1].score().is_nan());
}

#[test]
fn a_batched_model_runs_with_one_batch_per_generation() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let batches = AtomicUsize::new(0);
    let model = GenomeModel::batched(
        |genomes: Genomes<'_, i32>, scores: &mut [f64], _rng: &mut Rng| {
            batches.fetch_add(1, Ordering::Relaxed);
            for (genome, score) in genomes.iter().zip(scores) {
                *score = f64::from(*genome);
            }
            Ok(())
        },
        |first: &i32, second: &i32, _rng: &mut Rng| first.max(second) + 1,
        |genome: &mut i32, rng: &mut Rng| *genome += rng.random_range(0..3) as i32,
    )
    .with_goal(50.0)
    .unwrap();
    let outcome = GeneticAlgorithm::new(model)
        .with_population_size(8)
        .unwrap()
        .into_evolution()
        .with_seed(3)
        .with_generation_limit(500)
        .run_with(|_, slot, _| Ok(ScoredGenome::new(slot as i32)))
        .unwrap();
    assert_eq!(outcome.reason(), &StopReason::GoalReached);
    assert_eq!(
        batches.load(Ordering::Relaxed),
        outcome.state().generation() + 1
    );
}

#[test]
fn genomes_read_the_genomes_of_a_batch_in_place_and_in_order() {
    use rayon::prelude::*;
    let candidates = [7, 3, 5].map(ScoredGenome::new);
    let genomes = Genomes::new(&candidates);
    assert_eq!(genomes.len(), 3);
    assert!(!genomes.is_empty());
    assert!(std::ptr::eq(&genomes[1], candidates[1].genome()));
    assert_eq!((genomes.get(2), genomes.get(3)), (Some(&5), None));
    assert_eq!(genomes.iter().len(), 3);
    assert_eq!(genomes.iter().rev().copied().collect::<Vec<_>>(), [5, 3, 7]);
    assert_eq!(genomes.into_iter().copied().collect::<Vec<_>>(), [7, 3, 5]);
    let mut scores = [0.0; 3];
    genomes
        .par_iter()
        .zip(scores.par_iter_mut())
        .for_each(|(genome, score)| *score = f64::from(*genome));
    assert_eq!(scores, [7.0, 3.0, 5.0]);
    assert!(Genomes::<i32>::new(&[]).is_empty());
}

#[test]
fn a_batch_updates_its_individuals_in_place_and_in_order() {
    use rayon::prelude::*;
    let mut candidates = [4, 1, 9].map(ScoredGenome::new);
    let mut batch = Batch::new(&mut candidates);
    assert_eq!((batch.len(), batch.is_empty()), (3, false));
    assert_eq!(*batch.as_slice()[2].genome(), 9);
    assert_eq!(
        batch
            .iter()
            .map(|candidate| *candidate.genome())
            .collect::<Vec<_>>(),
        [4, 1, 9]
    );
    batch.get_mut(0).unwrap().set_score(-1.0);
    assert!(batch.get_mut(3).is_none());
    batch
        .par_iter_mut()
        .skip(1)
        .for_each(|candidate| candidate.set_score(f64::from(*candidate.genome())));
    // A reborrowed batch updates the same individuals.
    for candidate in batch.reborrow().iter_mut() {
        let score = candidate.score();
        candidate.set_score(score * 2.0);
    }
    assert_eq!(
        candidates.map(|candidate| candidate.score()),
        [-2.0, 2.0, 18.0]
    );
}
