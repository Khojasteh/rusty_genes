use rusty_genes::*;
use std::ops::RangeInclusive;

/// Returns the bounds of `intervals`, which must be valid.
fn bounds_of(intervals: &[RangeInclusive<f64>]) -> Bounds {
    Bounds::new(intervals.to_vec()).unwrap()
}

/// Returns the position a gene was removed from and the position it was inserted at, if
/// `mutated` is `original` with one gene moved.
fn moved_gene(original: &[usize], mutated: &[usize]) -> Option<(usize, usize)> {
    let start = (0..original.len()).position(|i| original[i] != mutated[i])?;
    let end = (0..original.len()).rposition(|i| original[i] != mutated[i])?;
    let mut leftwards = original[start..=end].to_vec();
    leftwards.rotate_right(1);
    let mut rightwards = original[start..=end].to_vec();
    rightwards.rotate_left(1);
    if mutated[start..=end] == leftwards[..] {
        Some((end, start))
    } else if mutated[start..=end] == rightwards[..] {
        Some((start, end))
    } else {
        None
    }
}

#[test]
fn insertion_moves_any_gene_in_either_direction() {
    let original = (0..5).collect::<Vec<_>>();
    let mut rng = Rng::from_seed(0);
    let mut moves = Vec::new();
    for _ in 0..1000 {
        let mut genome = original.clone();
        insertion_mutation(&mut genome, &mut rng);
        let moved = moved_gene(&original, &genome).expect("one gene is moved");
        if !moves.contains(&moved) {
            moves.push(moved);
        }
    }
    // Every gene can move to every other position. Moving a gene one position to the right gives
    // the same genome as moving its neighbor one position to the left, which is how it is found.
    moves.sort_unstable();
    let mut expected = (0..5)
        .flat_map(|from| (0..5).map(move |to| (from, to)))
        .filter(|&(from, to)| from > to || to > from + 1)
        .collect::<Vec<_>>();
    expected.sort_unstable();
    assert_eq!(moves, expected);
}

#[test]
fn permutation_and_duplicate_mutations_accept_owned_genes() {
    let original = [String::from("a"), String::from("b"), String::from("c")];
    for strategy in [
        PermutationMutationStrategy::Swap,
        PermutationMutationStrategy::Scramble,
        PermutationMutationStrategy::Inversion,
        PermutationMutationStrategy::Insertion,
    ] {
        let mut genes = original.clone();
        strategy.mutate(&mut genes, &mut Rng::from_seed(0));
        genes.sort();
        assert_eq!(genes, original);
    }
    let mut genes = original.clone();
    duplicate_mutation(&mut genes, &mut Rng::from_seed(0));
    assert_eq!(
        genes.iter().zip(&original).filter(|(a, b)| a != b).count(),
        1
    );
    assert!(genes.iter().all(|gene| original.contains(gene)));
}

#[test]
fn bit_flip_strategy_derives_probability_from_genome_length() {
    let mut rng = Rng::from_seed(1);
    let mut expected_rng = rng.clone();
    BinaryMutationStrategy::BitFlip.mutate(&mut [], &mut rng);
    assert_eq!(rng.next_u64(), expected_rng.next_u64());

    for length in [1, 2, 8, 31] {
        let mut actual = vec![false; length];
        let mut expected = actual.clone();
        BinaryMutationStrategy::BitFlip.mutate(&mut actual, &mut rng);
        bit_flip_mutation(&mut expected, 1.0 / length as f64, &mut expected_rng);
        assert_eq!(actual, expected, "length {length}");
        assert_eq!(rng.next_u64(), expected_rng.next_u64());
    }
}

#[test]
fn bit_flip_mutation_can_discover_missing_values_and_obeys_probability_bounds() {
    let mut genes = [false; 8];
    bit_flip_mutation(&mut genes, 0.0, &mut Rng::from_seed(1));
    assert_eq!(genes, [false; 8]);
    bit_flip_mutation(&mut genes, 1.0, &mut Rng::from_seed(1));
    assert_eq!(genes, [true; 8]);
    bit_flip_mutation(&mut genes, 1.0, &mut Rng::from_seed(1));
    assert_eq!(genes, [false; 8]);
    bit_flip_mutation(&mut [], 0.5, &mut Rng::from_seed(1));
}

#[test]
fn flip_one_bit_changes_exactly_one_bit() {
    let strategy = BinaryMutationStrategy::FlipOneBit;
    let mut rng = Rng::from_seed(7);
    let mut expected_rng = rng.clone();
    strategy.mutate(&mut [], &mut rng);
    assert_eq!(rng.next_u64(), expected_rng.next_u64());

    for length in [1, 2, 31] {
        for _ in 0..32 {
            let mut genes = vec![false; length];
            let mut expected = genes.clone();
            flip_one_bit_mutation(&mut expected, &mut expected_rng);
            strategy.mutate(&mut genes, &mut rng);
            assert_eq!(genes, expected);
            assert_eq!(genes.iter().filter(|&&bit| bit).count(), 1);
        }
    }
}

#[test]
fn flip_k_bits_changes_exactly_k_distinct_positions() {
    let mut rng = Rng::from_seed(7);
    let mut expected_rng = rng.clone();
    for length in [2, 23, 24, 257] {
        let original: Vec<_> = (0..length).map(|i| i % 2 == 0).collect();
        for k in [0, 1, length / 2, length - 1, length] {
            let strategy = BinaryMutationStrategy::FlipKBits { k };
            for _ in 0..16 {
                let mut genes = original.clone();
                let mut expected = original.clone();
                strategy.mutate(&mut genes, &mut rng);
                flip_k_bits_mutation(&mut expected, k, &mut expected_rng);
                assert_eq!(genes, expected);
                assert_eq!(
                    genes.iter().zip(&original).filter(|(a, b)| a != b).count(),
                    k
                );
            }
        }
    }
    assert_eq!(rng.next_u64(), expected_rng.next_u64());
}

#[test]
fn flip_k_bits_small_samples_can_select_every_pair() {
    let mut rng = Rng::from_seed(7);
    let mut pairs = std::collections::BTreeSet::new();
    for _ in 0..128 {
        let mut genes = [false; 4];
        flip_k_bits_mutation(&mut genes, 2, &mut rng);
        assert_eq!(genes.iter().filter(|&&bit| bit).count(), 2);
        pairs.insert(genes);
    }
    assert_eq!(pairs.len(), 6);
}

#[test]
#[should_panic(expected = "`k` must not exceed the genome length 1, but is 2")]
fn flip_k_bits_strategy_panics_on_a_count_that_exceeds_the_genome_length() {
    BinaryMutationStrategy::FlipKBits { k: 2 }.mutate(&mut [false], &mut Rng::from_seed(7));
}

#[test]
fn flip_k_bits_skips_randomness_for_determined_results() {
    let mut rng = Rng::from_seed(7);
    let mut expected_rng = rng.clone();
    let mut genes = [false, true, false];
    flip_k_bits_mutation(&mut [], 0, &mut rng);
    flip_k_bits_mutation(&mut genes, 0, &mut rng);
    assert_eq!(genes, [false, true, false]);
    flip_k_bits_mutation(&mut genes, 3, &mut rng);
    assert_eq!(genes, [true, false, true]);
    assert_eq!(rng.next_u64(), expected_rng.next_u64());
}

#[test]
#[should_panic(expected = "`k` must not exceed the genome length 3, but is 4")]
fn flip_k_bits_mutation_panics_on_a_count_that_exceeds_the_genome_length() {
    flip_k_bits_mutation(&mut [false, true, false], 4, &mut Rng::from_seed(7));
}

#[test]
fn swap_opposite_bits_changes_two_bits_and_preserves_the_true_count() {
    let strategy = BinaryMutationStrategy::SwapOppositeBits;
    let mut rng = Rng::from_seed(7);
    let mut expected_rng = rng.clone();
    strategy.mutate(&mut [], &mut rng);
    for bit in [false, true] {
        let mut genes = [bit; 4];
        strategy.mutate(&mut genes, &mut rng);
        assert_eq!(genes, [bit; 4]);
    }
    assert_eq!(rng.next_u64(), expected_rng.next_u64());

    let original = [false, true, false, false, true];
    for _ in 0..32 {
        let mut genes = original;
        let mut expected = original;
        swap_opposite_bits_mutation(&mut expected, &mut expected_rng);
        strategy.mutate(&mut genes, &mut rng);
        assert_eq!(genes, expected);
        assert_eq!(
            genes
                .iter()
                .zip(original)
                .filter(|(a, b)| **a != *b)
                .count(),
            2
        );
        assert_eq!(genes.iter().filter(|&&bit| bit).count(), 2);
    }
}

#[test]
fn swap_opposite_bits_uses_the_drawn_ranks_within_each_bit_value() {
    for (length, stride) in [(2, 2), (67, 2), (257, 7), (1024, 1024)] {
        let original = (0..length).map(|i| i % stride == 0).collect::<Vec<_>>();
        let indices = |value| {
            original
                .iter()
                .enumerate()
                .filter_map(|(i, &bit)| (bit == value).then_some(i))
                .collect::<Vec<_>>()
        };
        let true_indices = indices(true);
        let false_indices = indices(false);
        let mut rng = Rng::from_seed(7);
        let mut expected_rng = rng.clone();
        for _ in 0..32 {
            let mut expected = original.clone();
            expected.swap(
                true_indices[expected_rng.random_range(0..true_indices.len())],
                false_indices[expected_rng.random_range(0..false_indices.len())],
            );
            let mut actual = original.clone();
            swap_opposite_bits_mutation(&mut actual, &mut rng);
            assert_eq!(actual, expected);
        }
        assert_eq!(rng.next_u64(), expected_rng.next_u64());
    }
}

#[test]
fn uniform_reset_strategy_derives_probability_from_genome_length() {
    let mut rng = Rng::from_seed(7);
    let mut expected_rng = rng.clone();
    RealMutationStrategy::UniformReset {
        bounds: bounds_of(&[]),
    }
    .mutate(&mut [], &mut rng);
    assert_eq!(rng.next_u64(), expected_rng.next_u64());

    for length in [1, 2, 8, 31] {
        let mut actual = vec![0.0; length];
        let mut expected = actual.clone();
        let bounds = Bounds::new(vec![1.0..=2.0; length]).unwrap();
        RealMutationStrategy::UniformReset {
            bounds: bounds.clone(),
        }
        .mutate(&mut actual, &mut rng);
        let probability = 1.0 / length as f64;
        uniform_reset_mutation(&mut expected, &bounds, probability, &mut expected_rng);
        assert_eq!(actual, expected, "length {length}");
        assert_eq!(rng.next_u64(), expected_rng.next_u64());
    }
}

#[test]
fn uniform_reset_mutation_obeys_probability_and_fixed_bounds() {
    let initial = [10.0, 20.0];
    let bounds = bounds_of(&[-1.0..=-1.0, 2.0..=2.0]);
    let mut genes = initial;
    uniform_reset_mutation(&mut genes, &bounds, 0.0, &mut Rng::from_seed(7));
    assert_eq!(genes, initial);
    uniform_reset_mutation(&mut genes, &bounds, 1.0, &mut Rng::from_seed(7));
    assert_eq!(genes, [-1.0, 2.0]);
    uniform_reset_mutation(&mut [], &bounds_of(&[]), 1.0, &mut Rng::from_seed(7));
}

#[test]
fn uniform_reset_mutation_stays_finite_inside_individual_extreme_bounds() {
    let bounds = bounds_of(&[
        -f64::MAX..=f64::MAX,
        f64::MAX / 2.0..=f64::MAX,
        -f64::MAX..=-f64::MAX / 2.0,
        f64::from_bits(1)..=f64::from_bits(2),
        -f64::MAX..=-f64::MAX,
        f64::MAX..=f64::MAX,
    ]);
    let mut genes = [0.0; 6];
    let mut rng = Rng::from_seed(42);
    for _ in 0..128 {
        uniform_reset_mutation(&mut genes, &bounds, 1.0, &mut rng);
        for (gene, range) in genes.iter().zip(bounds.iter()) {
            assert!(
                gene.is_finite() && range.contains(gene),
                "{gene} outside {range:?}"
            );
        }
    }
}

#[test]
fn bounds_accept_only_finite_ordered_intervals() {
    for intervals in [
        vec![0.0..=1.0, RangeInclusive::new(1.0, 0.0)],
        vec![0.0..=1.0, 0.0..=f64::INFINITY],
        vec![0.0..=1.0, f64::NAN..=1.0],
    ] {
        assert!(matches!(
            Bounds::new(intervals),
            Err(InvalidParameter { name: "bounds", .. })
        ));
    }
    for intervals in [Vec::new(), vec![2.0..=2.0], vec![-f64::MAX..=f64::MAX]] {
        assert_eq!(Bounds::new(intervals.clone()).unwrap()[..], intervals[..]);
    }
}

#[test]
#[should_panic(expected = "the genome must have one value per interval of `bounds`")]
fn uniform_reset_mutation_panics_on_a_genome_without_one_value_per_interval() {
    uniform_reset_mutation(
        &mut [0.0, 0.0],
        &bounds_of(&[0.0..=1.0]),
        1.0,
        &mut Rng::from_seed(7),
    );
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "the values of the genome must be finite")]
fn uniform_reset_mutation_panics_on_a_non_finite_value_even_at_zero_probability() {
    uniform_reset_mutation(
        &mut [0.0, f64::INFINITY],
        &bounds_of(&[0.0..=1.0, 0.0..=1.0]),
        0.0,
        &mut Rng::from_seed(7),
    );
}

#[test]
fn local_real_mutations_use_the_current_value() {
    let bounds = bounds_of(&[0.0..=4.0]);
    let initial = 1.0;
    let mut rng = Rng::from_seed(7);
    rng.random_bool(1.0);
    let draw = 2.0 * rng.random_f64() - 1.0;
    let available = if draw < 0.0 { initial } else { 4.0 - initial };
    let uniform = RealMutationStrategy::UniformPerturbation {
        bounds: bounds.clone(),
        step_fraction: 0.25,
    };
    let polynomial = |eta| RealMutationStrategy::Polynomial {
        bounds: bounds.clone(),
        eta,
    };

    let run = |strategy: RealMutationStrategy| {
        let mut genes = [initial];
        strategy.mutate(&mut genes, &mut Rng::from_seed(7));
        genes[0]
    };
    assert!((run(uniform) - (initial + draw)).abs() < 1e-12);
    let flat = run(polynomial(0.0));
    assert!((flat - (initial + draw * available)).abs() < 1e-12);
    assert!((run(polynomial(20.0)) - initial).abs() < (flat - initial).abs());
}

#[test]
fn local_real_mutations_select_dimensions_independently() {
    let bounds = Bounds::new(vec![1.0..=1.0; 8]).unwrap();
    for strategy in [
        RealMutationStrategy::UniformPerturbation {
            bounds: bounds.clone(),
            step_fraction: 0.5,
        },
        RealMutationStrategy::Polynomial {
            bounds: bounds.clone(),
            eta: 20.0,
        },
    ] {
        let mut rng = Rng::from_seed(7);
        let mut expected_rng = rng.clone();
        for _ in 0..32 {
            let mut genes = [0.0; 8];
            let expected: [f64; 8] = std::array::from_fn(|_| {
                if expected_rng.random_bool(1.0 / 8.0) {
                    1.0
                } else {
                    0.0
                }
            });
            strategy.mutate(&mut genes, &mut rng);
            assert_eq!(genes, expected);
        }
        assert_eq!(rng.next_u64(), expected_rng.next_u64());
    }
}

#[test]
fn local_real_mutation_functions_accept_custom_probabilities() {
    let bounds = Bounds::new(vec![1.0..=1.0; 4]).unwrap();
    let operators = [
        uniform_perturbation_mutation,
        polynomial_mutation,
        gaussian_mutation,
    ];
    for mutate in operators {
        let mut rng = Rng::from_seed(7);
        let mut expected_rng = rng.clone();
        for probability in [0.0, 0.25, 1.0] {
            let mut genes = [0.0; 4];
            // A probability of zero selects no dimension and draws nothing.
            let expected = std::array::from_fn(|_| {
                if probability > 0.0 && expected_rng.random_bool(probability) {
                    1.0
                } else {
                    0.0
                }
            });
            mutate(&mut genes, &bounds, probability, 0.5, &mut rng);
            assert_eq!(genes, expected);
            assert_eq!(rng.next_u64(), expected_rng.next_u64());
        }
    }
}

#[test]
fn probabilities_outside_the_unit_interval_act_as_random_bool_does() {
    // Each probability acts as the one in [0, 1] that `Rng::random_bool` makes it, both in the
    // genes it selects and in the draws it uses.
    let bounds = Bounds::new(vec![1.0..=1.0; 8]).unwrap();
    type Mutation = fn(&mut [f64], &Bounds, f64, &mut Rng);
    let real: [Mutation; 4] = [
        |genes, bounds, probability, rng| {
            uniform_reset_mutation(genes, bounds, probability, rng);
        },
        |genes, bounds, probability, rng| {
            uniform_perturbation_mutation(genes, bounds, probability, 0.5, rng);
        },
        |genes, bounds, probability, rng| {
            polynomial_mutation(genes, bounds, probability, 20.0, rng);
        },
        |genes, bounds, probability, rng| {
            gaussian_mutation(genes, bounds, probability, 0.5, rng);
        },
    ];
    for (probability, equivalent) in [
        (-0.1, 0.0),
        (f64::NEG_INFINITY, 0.0),
        (f64::NAN, 0.0),
        (1.1, 1.0),
        (f64::INFINITY, 1.0),
    ] {
        let mut rng = Rng::from_seed(7);
        let mut expected_rng = rng.clone();
        let mut bits = [false; 8];
        let mut expected_bits = bits;
        bit_flip_mutation(&mut bits, probability, &mut rng);
        bit_flip_mutation(&mut expected_bits, equivalent, &mut expected_rng);
        assert_eq!(bits, expected_bits, "bit flip with {probability}");
        assert_eq!(rng.next_u64(), expected_rng.next_u64());

        let mut genes = [0_u8; 8];
        let mut expected_genes = genes;
        random_reset_mutation(&mut genes, &[1], probability, &mut rng);
        random_reset_mutation(&mut expected_genes, &[1], equivalent, &mut expected_rng);
        assert_eq!(genes, expected_genes, "random reset with {probability}");
        assert_eq!(rng.next_u64(), expected_rng.next_u64());

        for mutate in real {
            let mut genes = [0.0; 8];
            let mut expected_genes = genes;
            mutate(&mut genes, &bounds, probability, &mut rng);
            mutate(&mut expected_genes, &bounds, equivalent, &mut expected_rng);
            assert_eq!(genes, expected_genes, "real mutation with {probability}");
            assert_eq!(rng.next_u64(), expected_rng.next_u64());
        }
    }
}

#[test]
fn per_gene_selection_matches_random_bool_at_draw_boundaries() {
    let bounds = bounds_of(&[1.0..=1.0]);
    for seed in 0..32 {
        let original_rng = Rng::from_seed(seed);
        let draw = original_rng.clone().random_f64();
        let just_below = f64::from_bits(draw.to_bits().saturating_sub(1));
        let just_above = f64::from_bits(draw.to_bits() + 1);
        for probability in [just_below, draw, just_above] {
            let mut expected_rng = original_rng.clone();
            let selected = expected_rng.random_bool(probability);
            assert_eq!(selected, probability == just_above);

            // A fixed interval makes the selected value known without another draw.
            let mut rng = original_rng.clone();
            let mut genes = [0.0];
            uniform_perturbation_mutation(&mut genes, &bounds, probability, 0.5, &mut rng);
            assert_eq!(genes[0] == 1.0, selected, "perturbation");
            assert_eq!(rng.clone().next_u64(), expected_rng.clone().next_u64());

            let mut rng = original_rng.clone();
            let mut genes = [0.0];
            uniform_reset_mutation(&mut genes, &bounds, probability, &mut rng);
            assert_eq!(genes[0] == 1.0, selected, "uniform reset");
            assert_eq!(rng.clone().next_u64(), expected_rng.clone().next_u64());

            let mut rng = original_rng.clone();
            let mut bits = [false];
            bit_flip_mutation(&mut bits, probability, &mut rng);
            assert_eq!(bits[0], selected, "bit flip");
            assert_eq!(rng.clone().next_u64(), expected_rng.clone().next_u64());

            let mut genes = [0_u8];
            random_reset_mutation(&mut genes, &[1], probability, &mut original_rng.clone());
            assert_eq!(genes[0] == 1, selected, "random reset");
        }
    }
}

#[test]
fn local_real_mutations_handle_fixed_and_extreme_bounds() {
    let mut rng = Rng::from_seed(42);
    for bounds in [
        bounds_of(&[]),
        bounds_of(&[2.0..=2.0]),
        bounds_of(&[-f64::MAX..=f64::MAX]),
    ] {
        for strategy in [
            RealMutationStrategy::UniformPerturbation {
                bounds: bounds.clone(),
                step_fraction: 0.75,
            },
            RealMutationStrategy::Polynomial {
                bounds: bounds.clone(),
                eta: 20.0,
            },
            RealMutationStrategy::Polynomial {
                bounds: bounds.clone(),
                eta: f64::MAX,
            },
            RealMutationStrategy::Gaussian {
                bounds: bounds.clone(),
                standard_deviation: f64::MAX,
            },
        ] {
            let mut genes = vec![0.0; bounds.len()];
            let mut expected_rng = rng.clone();
            for _ in 0..32 {
                strategy.mutate(&mut genes, &mut rng);
                for (value, range) in genes.iter().zip(bounds.iter()) {
                    assert!(range.contains(value));
                }
            }
            if bounds.is_empty() {
                assert_eq!(rng.next_u64(), expected_rng.next_u64());
            }
        }
    }
}

#[test]
#[should_panic(expected = "the genome must have one value per interval of `bounds`")]
fn local_real_mutations_panic_on_a_genome_without_one_value_per_interval() {
    gaussian_mutation(
        &mut [0.25],
        &bounds_of(&[0.0..=1.0, 0.0..=1.0]),
        0.5,
        0.5,
        &mut Rng::from_seed(7),
    );
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "the values of the genome must be finite")]
fn real_strategies_panic_on_a_non_finite_value() {
    let strategy = RealMutationStrategy::Polynomial {
        bounds: bounds_of(&[0.0..=1.0, 0.0..=1.0]),
        eta: 20.0,
    };
    strategy.mutate(&mut [0.25, f64::NAN], &mut Rng::from_seed(7));
}

#[test]
#[should_panic(expected = "`step_fraction` must be between 0.0 and 1.0, inclusive, but is 1.1")]
fn uniform_perturbation_strategy_panics_on_an_invalid_step_fraction() {
    let strategy = RealMutationStrategy::UniformPerturbation {
        bounds: bounds_of(&[0.0..=1.0]),
        step_fraction: 1.1,
    };
    strategy.mutate(&mut [0.25], &mut Rng::from_seed(7));
}

#[test]
#[should_panic(expected = "`eta` must be finite and nonnegative, but is -1")]
fn polynomial_strategy_panics_on_an_invalid_eta() {
    let strategy = RealMutationStrategy::Polynomial {
        bounds: bounds_of(&[0.0..=1.0]),
        eta: -1.0,
    };
    strategy.mutate(&mut [0.25], &mut Rng::from_seed(7));
}

#[test]
#[should_panic(expected = "`standard_deviation` must be finite and nonnegative, but is inf")]
fn gaussian_strategy_panics_on_an_invalid_standard_deviation() {
    let strategy = RealMutationStrategy::Gaussian {
        bounds: bounds_of(&[0.0..=1.0]),
        standard_deviation: f64::INFINITY,
    };
    strategy.mutate(&mut [0.25], &mut Rng::from_seed(7));
}

#[test]
fn gaussian_mutation_uses_the_configured_noise_scale() {
    let mut genes = vec![3.0; 16_384];
    let bounds = Bounds::new(vec![-100.0..=100.0; genes.len()]).unwrap();
    let standard_deviation = 2.0;
    gaussian_mutation(
        &mut genes,
        &bounds,
        1.0,
        standard_deviation,
        &mut Rng::from_seed(7),
    );

    let count = genes.len() as f64;
    let mean = genes.iter().sum::<f64>() / count;
    let variance = genes
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / count;
    assert!((mean - 3.0).abs() < 0.1);
    assert!((variance.sqrt() - standard_deviation).abs() < 0.1);
}

#[test]
fn gaussian_strategy_uses_the_default_probability_and_clamps_selected_values() {
    let bounds = bounds_of(&[0.0..=1.0]);
    let mut genes = [4.0];
    let mut rng = Rng::from_seed(7);
    gaussian_mutation(&mut genes, &bounds, 0.0, 1.0, &mut rng);
    assert_eq!(genes, [4.0]);
    gaussian_mutation(&mut genes, &bounds, 1.0, 0.0, &mut rng);
    assert_eq!(genes, [1.0]);

    let bounds = bounds_of(&[-1.0..=1.0, -2.0..=2.0, -3.0..=3.0]);
    let strategy = RealMutationStrategy::Gaussian {
        bounds: bounds.clone(),
        standard_deviation: 0.7,
    };
    let mut expected_rng = rng.clone();
    for _ in 0..32 {
        let mut genes = [0.0; 3];
        let mut expected = genes;
        strategy.mutate(&mut genes, &mut rng);
        gaussian_mutation(&mut expected, &bounds, 1.0 / 3.0, 0.7, &mut expected_rng);
        assert_eq!(genes, expected);
    }
    assert_eq!(rng.next_u64(), expected_rng.next_u64());
}

#[test]
fn value_mutations_are_reproducible_from_the_given_rng() {
    let mut bits = [false; 32];
    let mut same_bits = bits;
    bit_flip_mutation(&mut bits, 0.5, &mut Rng::from_seed(91));
    bit_flip_mutation(&mut same_bits, 0.5, &mut Rng::from_seed(91));
    assert_eq!(bits, same_bits);
    assert!(bits.contains(&true) && bits.contains(&false));

    let mut genes = [0.0; 32];
    let mut same_genes = genes;
    let bounds = Bounds::new(vec![-10.0..=10.0; 32]).unwrap();
    uniform_reset_mutation(&mut genes, &bounds, 0.5, &mut Rng::from_seed(91));
    uniform_reset_mutation(&mut same_genes, &bounds, 0.5, &mut Rng::from_seed(91));
    assert_eq!(genes, same_genes);
    assert!(genes.contains(&0.0) && genes.iter().any(|&gene| gene != 0.0));
}

#[test]
fn random_reset_draws_every_allowed_value_and_can_introduce_missing_ones() {
    let values = [0_u8, 1, 2, 3];
    let mut counts = [0_usize; 4];
    let mut rng = Rng::from_seed(5);
    for _ in 0..1000 {
        let mut genes = [0_u8; 4];
        random_reset_mutation(&mut genes, &values, 1.0, &mut rng);
        for gene in genes {
            counts[usize::from(gene)] += 1;
        }
    }
    // Each value has binomial standard deviation sqrt(4000 * 0.25 * 0.75) ~= 27.4.
    for count in counts {
        assert!(count.abs_diff(1000) <= 5 * 28, "value count {count}");
    }
}

#[test]
fn random_reset_selects_genes_with_the_given_probability() {
    let values = [String::from("x"), String::from("y")];
    let original = [String::from("a"), String::from("b"), String::from("c")];

    let mut genes = original.clone();
    let mut rng = Rng::from_seed(2);
    let mut expected_rng = rng.clone();
    random_reset_mutation(&mut genes, &values, 0.0, &mut rng);
    assert_eq!(genes, original);
    // A probability of zero decides every gene, so no number is drawn.
    assert_eq!(rng.next_u64(), expected_rng.next_u64());

    random_reset_mutation(&mut genes, &values, 1.0, &mut Rng::from_seed(2));
    assert!(genes.iter().all(|gene| values.contains(gene)));

    random_reset_mutation(&mut [], &values, 0.5, &mut Rng::from_seed(2));
}

#[test]
fn random_reset_without_values_changes_no_gene_as_with_zero_probability() {
    let mut rng = Rng::from_seed(7);
    let mut expected_rng = rng.clone();
    let mut genes = [7_u8, 8];
    random_reset_mutation(&mut genes, &[], 1.0, &mut rng);
    random_reset_mutation(&mut [7_u8, 8], &[1], 0.0, &mut expected_rng);
    assert_eq!(genes, [7, 8]);
    assert_eq!(rng.next_u64(), expected_rng.next_u64());

    CategoricalMutationStrategy::RandomReset { values: Vec::new() }.mutate(&mut genes, &mut rng);
    assert_eq!(genes, [7, 8]);
}

#[test]
fn categorical_strategies_delegate_to_their_functions() {
    let values = [10_u32, 20, 30];
    for length in [0, 1, 2, 9] {
        let original = (0..length).collect::<Vec<u32>>();

        let mut rng = Rng::from_seed(11);
        let mut expected_rng = rng.clone();
        let mut genes = original.clone();
        let mut expected = original.clone();
        CategoricalMutationStrategy::RandomReset {
            values: values.to_vec(),
        }
        .mutate(&mut genes, &mut rng);
        let probability = 1.0 / length.max(1) as f64;
        random_reset_mutation(&mut expected, &values, probability, &mut expected_rng);
        assert_eq!(genes, expected, "random reset, length {length}");
        assert_eq!(rng.next_u64(), expected_rng.next_u64());

        let mut genes = original.clone();
        let mut expected = original.clone();
        CategoricalMutationStrategy::<u32>::Duplicate.mutate(&mut genes, &mut rng);
        duplicate_mutation(&mut expected, &mut expected_rng);
        assert_eq!(genes, expected, "duplicate, length {length}");
        assert_eq!(rng.next_u64(), expected_rng.next_u64());
    }
}
