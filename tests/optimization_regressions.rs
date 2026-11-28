use rusty_genes::*;
use std::{
    hash::{Hash, Hasher},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

#[derive(Clone)]
struct CountedIndividual {
    id: usize,
    score: f64,
    score_calls: Arc<AtomicUsize>,
}

impl PartialEq for CountedIndividual {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Hash for CountedIndividual {
    fn hash<H: Hasher>(&self, hasher: &mut H) {
        self.id.hash(hasher);
    }
}

impl Individual for CountedIndividual {
    fn score(&self) -> f64 {
        self.score_calls.fetch_add(1, Ordering::Relaxed);
        self.score
    }
}

#[test]
fn elitist_setup_avoids_scores_when_no_individuals_are_excluded() {
    for (count, ratio) in [(1, 0.5), (32, 0.0)] {
        let score_calls = Arc::new(AtomicUsize::new(0));
        let individuals = (0..count)
            .map(|id| CountedIndividual {
                id,
                score: id as f64,
                score_calls: score_calls.clone(),
            })
            .collect();
        let population = Population::new(individuals).unwrap();
        let selection = ElitistSelection::new(ratio).unwrap();
        score_calls.store(0, Ordering::Relaxed);
        let _sampler = selection.sampler(&population, 0);
        assert_eq!(score_calls.load(Ordering::Relaxed), 0);
    }
}

#[test]
fn elitist_setup_finds_tie_boundaries_without_scanning_the_population() {
    let score_calls = Arc::new(AtomicUsize::new(0));
    let individuals = (0..1024)
        .map(|id| CountedIndividual {
            id,
            score: 1.0,
            score_calls: score_calls.clone(),
        })
        .collect();
    let population = Population::new(individuals).unwrap();
    let selection = ElitistSelection::new(0.5).unwrap();
    score_calls.store(0, Ordering::Relaxed);
    let _sampler = selection.sampler(&population, 0);
    // A large boundary tie requires logarithmic search, not one score call per individual.
    assert!(score_calls.load(Ordering::Relaxed) <= 32);
}

#[derive(Clone, Copy)]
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
    fn hash<H: Hasher>(&self, hasher: &mut H) {
        self.id.hash(hasher);
    }
}

#[test]
fn pmx_preserves_parent_values_for_empty_full_and_partial_segments() {
    let first = [0, 1, 2, 3].map(|id| TaggedGene { id, source: 'A' });
    let second = [2, 0, 3, 1].map(|id| TaggedGene { id, source: 'B' });
    let values = |genes: &[TaggedGene]| {
        genes
            .iter()
            .map(|gene| (gene.id, gene.source))
            .collect::<Vec<_>>()
    };
    for position in [0, 2, 4] {
        let child = partially_mapped_crossover(&first, &second, position..position);
        assert_eq!(values(&child), values(&second));
    }
    let child = partially_mapped_crossover(&first, &second, 0..4);
    assert_eq!(values(&child), values(&first));
    let child = partially_mapped_crossover(&first, &second, 1..3);
    assert_eq!(values(&child), [(3, 'B'), (1, 'A'), (2, 'A'), (0, 'B')]);
}
