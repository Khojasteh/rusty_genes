use rusty_genes::*;
use std::hash::{Hash, Hasher};

#[derive(Debug, Clone)]
struct Colliding {
    id: usize,
    score: f64,
}

impl PartialEq for Colliding {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Hash for Colliding {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.id / 4).hash(state);
    }
}

impl Individual for Colliding {
    fn score(&self) -> f64 {
        self.score
    }
}

#[test]
fn multiple_collision_groups_keep_identity_and_best_score() {
    for objective in [Objective::Maximize, Objective::Minimize] {
        let individuals = (0..64)
            .flat_map(|id| [Colliding { id, score: 1.0 }, Colliding { id, score: 2.0 }])
            .collect();
        let population =
            Population::with_options(individuals, objective, Duplicates::Deny).unwrap();
        assert_eq!(population.len(), 64);
        let expected = if objective == Objective::Maximize {
            2.0
        } else {
            1.0
        };
        assert!(
            population
                .iter()
                .all(|individual| individual.score() == expected)
        );
        // Stable sorting followed by keeping the last copy preserves ID order within the tie.
        assert_eq!(
            population
                .iter()
                .map(|individual| individual.id)
                .collect::<Vec<_>>(),
            (0..64).collect::<Vec<_>>()
        );
        let mut generation = Generation::new(64, Duplicates::Deny);
        for individual in population.iter().cloned() {
            assert!(generation.insert(individual));
        }
        for individual in population.iter() {
            assert!(generation.contains(individual));
        }
        generation.clear();
        for individual in population.iter() {
            assert!(!generation.contains(individual));
        }
    }
}

#[test]
fn per_gene_mutations_draw_nothing_at_zero_probability_and_once_per_gene_otherwise() {
    for (probability, draws) in [(0.0, 0), (1.0, 257)] {
        let mut actual = Rng::from_seed(42);
        let mut expected = actual.clone();
        let mut genome = vec![true; 257];
        bit_flip_mutation(&mut genome, probability, &mut actual);
        for _ in 0..draws {
            expected.random_f64();
        }
        assert_eq!(genome, vec![probability == 0.0; 257]);
        assert_eq!(actual.next_u64(), expected.next_u64());
    }
    let mut actual = Rng::from_seed(42);
    let mut expected = actual.clone();
    let mut genome = vec![0.25; 257];
    let bounds = Bounds::new(vec![-1.0..=1.0; 257]).unwrap();
    uniform_reset_mutation(&mut genome, &bounds, 0.0, &mut actual);
    assert_eq!(genome, vec![0.25; 257]);
    assert_eq!(actual.next_u64(), expected.next_u64());
}

#[derive(Debug, Clone, Copy)]
struct TaggedGene {
    id: usize,
    source: char,
}

impl PartialEq for TaggedGene {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for TaggedGene {}

impl Hash for TaggedGene {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

#[test]
fn successor_preserves_the_chosen_parents_gene_values() {
    let a = [0, 1, 2, 3].map(|id| TaggedGene { id, source: 'A' });
    let b = [2, 0, 3, 1].map(|id| TaggedGene { id, source: 'B' });
    let pivot = TaggedGene { id: 0, source: 'P' };
    let child = successor_crossover(&a, &b, pivot);
    assert_eq!(
        child
            .iter()
            .map(|gene| (gene.id, gene.source))
            .collect::<Vec<_>>(),
        [(0, 'P'), (3, 'B'), (1, 'B'), (2, 'A')]
    );
}
