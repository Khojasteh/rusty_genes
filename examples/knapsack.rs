// Knapsack searches for a valuable packing within a weight limit.
//
// One bit per item forms the genome. A set bit means the item is packed. The score
// is the total value of the packed items, and the algorithm maximizes it.
//
// Instead of defining its own individual and model types, the example builds a GenomeModel
// from closures that score, combine, and vary packings. Crossover chooses each decision from
// either parent, and mutation can add or remove an item. Repair removes low-value items per
// unit of weight until the packing fits, so the scorer receives feasible candidates.
//
// The starting population includes an empty packing and randomly generated packings.
// By default the run stops after 1000 generations or 200 generations without improvement.
// It reports the best packing found. Run it with:
//
//     cargo run --example knapsack
//     cargo run --example knapsack -- --capacity 12 --population 32

// Reading the command line and printing the result are not part of RustyGenes, so the examples
// share them in these modules.
#[path = "support/report.rs"]
mod report;
#[path = "support/search_options.rs"]
mod search_options;

use report::Report;
use rusty_genes::*;
use search_options::{ProblemOption, SearchOptions};

/// The items that can be packed. Gene `i` of a genome says whether `ITEMS[i]` is packed.
static ITEMS: [Item; 8] = [
    Item::new("water", 4, 10),
    Item::new("food", 3, 9),
    Item::new("tent", 6, 13),
    Item::new("jacket", 2, 6),
    Item::new("camera", 3, 5),
    Item::new("map", 1, 4),
    Item::new("stove", 4, 7),
    Item::new("first aid", 2, 8),
];

/// Builds the model, searches for a feasible packing, and reports its contents.
fn main() -> Result<(), EvolutionError> {
    // The values here are defaults; run the example with --help to list the options.
    let mut capacity = 15_u32;
    let Some(search) = SearchOptions::new()
        .with_population_size(100)
        .with_generations(1000)
        .with_stagnation(200)
        .parse(&mut [ProblemOption::new(
            "--capacity",
            "The maximum packed weight",
            &mut capacity,
        )])
    else {
        return Ok(());
    };

    // GenomeModel builds a model from closures over plain genomes, here one bool per item. It
    // wraps each genome in a ScoredGenome individual, which caches the genome's score.
    let model = GenomeModel::new(
        |genes: &Vec<bool>, _rng: &mut Rng| {
            // Repair runs first, so every packing scored here fits within the capacity.
            let value: u32 = packed_items(genes).map(|item| item.value).sum();
            Ok(f64::from(value))
        },
        |first: &Vec<bool>, second: &Vec<bool>, rng: &mut Rng| {
            // Each decision is chosen from either parent with equal probability.
            PositionalCrossoverStrategy::Uniform.crossover(first, second, rng)
        },
        |genes: &mut Vec<bool>, rng: &mut Rng| {
            // Each mutation flips one bit on average. The algorithm sets how often it runs.
            BinaryMutationStrategy::BitFlip.mutate(genes, rng)
        },
    )
    .with_repair(|genes: &mut Vec<bool>, _rng: &mut Rng| {
        // Unpack the item with the least value per unit of weight until the packing fits.
        while packed_weight(genes) > capacity {
            let discard = (0..ITEMS.len())
                .filter(|&i| genes[i])
                .min_by(|&a, &b| {
                    ITEMS[a]
                        .value_per_weight()
                        .total_cmp(&ITEMS[b].value_per_weight())
                })
                .expect("an overweight packing contains an item");
            genes[discard] = false;
        }
    });

    // Each pair of parents is crossed with probability 0.9, rather than the first being copied,
    // and each offspring is mutated with probability 0.8.
    let mut evolution = GeneticAlgorithm::new(model)
        .with_population_size(search.population_size)?
        .with_crossover_rate(0.9)?
        .with_mutation_rate(0.8)?
        .into_evolution()
        .with_seed(search.seed)
        .with_progress(|state| {
            report::progress(state, "highest value", state.fittest_so_far().score());
        });

    // The run stops at the first limit it reaches: the number of generations, the number of
    // generations without improvement, or the time, if one is given. Time is checked between
    // generations, so a run can exceed its time limit.
    // The model has no goal, so the limits alone end the run.
    evolution.set_generation_limit(Some(search.generations));
    evolution.set_stagnation_limit(search.stagnation);
    evolution.set_time_limit(search.time);

    let outcome = evolution.run_with(|_, slot, rng| {
        // Slot zero is a known feasible seed; the remaining slots explore random packings.
        let genes = (0..ITEMS.len())
            .map(|_| slot != 0 && rng.random_bool(0.5))
            .collect();
        Ok(ScoredGenome::new(genes))
    })?;

    // Repair made every evaluated packing fit, including the best one.
    let best = outcome.state().fittest_so_far();
    let weight = packed_weight(best.genome());
    assert!(weight <= capacity);
    let names = packed_items(best.genome())
        .map(|item| item.name)
        .collect::<Vec<_>>();
    Report::new()
        .section("Best packing")
        .row("Items", names.join(", "))
        .row("Weight", format!("{weight} of {capacity}"))
        .row("Value", best.score())
        .run(&outcome)
        .print();
    Ok(())
}

/// An item that can be packed once, with its weight and contribution to the score.
struct Item {
    name: &'static str,
    weight: u32,
    value: u32,
}

impl Item {
    /// Creates an item with the given name, weight, and value.
    const fn new(name: &'static str, weight: u32, value: u32) -> Self {
        Self {
            name,
            weight,
            value,
        }
    }

    /// Returns how much value each unit of weight contributes.
    fn value_per_weight(&self) -> f64 {
        f64::from(self.value) / f64::from(self.weight)
    }
}

/// Returns the items that `genes` packs.
fn packed_items(genes: &[bool]) -> impl Iterator<Item = &'static Item> {
    ITEMS
        .iter()
        .zip(genes)
        .filter_map(|(item, &packed)| packed.then_some(item))
}

/// Returns the total weight of the items that `genes` packs.
fn packed_weight(genes: &[bool]) -> u32 {
    packed_items(genes).map(|item| item.weight).sum()
}
