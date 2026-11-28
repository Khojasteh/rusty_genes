use super::*;
use std::ops::{Deref, RangeInclusive};

/// In-place rearrangement of a permutation genome.
///
/// Every strategy preserves the genome's length and the number of copies of each gene.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PermutationMutationStrategy {
    /// Exchanges two distinct, randomly chosen positions.
    Swap,

    /// Shuffles a contiguous range of at least two genes; the order can remain unchanged.
    Scramble,

    /// Reverses a contiguous range of at least two genes.
    Inversion,

    /// Moves a randomly chosen gene to a distinct position, shifting the intervening genes.
    Insertion,
}

impl PermutationMutationStrategy {
    /// Varies `genome` in place using this strategy; fewer than two genes are left unchanged.
    #[inline]
    pub fn mutate<G: Clone>(&self, genome: &mut [G], rng: &mut Rng) {
        match self {
            Self::Swap => swap_mutation(genome, rng),
            Self::Scramble => scramble_mutation(genome, rng),
            Self::Inversion => inversion_mutation(genome, rng),
            Self::Insertion => insertion_mutation(genome, rng),
        }
    }
}

/// In-place variation for binary genomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BinaryMutationStrategy {
    /// Flips each bit independently with probability `1 / genome.len()`.
    ///
    /// This flips one bit on average for a nonempty genome. An empty genome is left
    /// unchanged. Use [`bit_flip_mutation`] to specify a different probability.
    BitFlip,

    /// Flips exactly one uniformly chosen bit using [`flip_one_bit_mutation`].
    FlipOneBit,

    /// Flips exactly `k` bits chosen uniformly without replacement.
    ///
    /// `k` must not exceed the genome length; [`mutate`](Self::mutate) panics otherwise, as
    /// [`flip_k_bits_mutation`] does.
    FlipKBits { k: usize },

    /// Exchanges a uniformly chosen `true` bit with a uniformly chosen `false` bit.
    ///
    /// Uses [`swap_opposite_bits_mutation`] to preserve the number of `true` bits.
    SwapOppositeBits,
}

impl BinaryMutationStrategy {
    /// Varies a binary genome without changing its length.
    ///
    /// # Panics
    /// Panics if [`Self::FlipKBits`] specifies more bits than the genome contains.
    pub fn mutate(&self, genome: &mut [bool], rng: &mut Rng) {
        match self {
            Self::BitFlip => bit_flip_mutation(genome, 1.0 / genome.len().max(1) as f64, rng),
            Self::FlipOneBit => flip_one_bit_mutation(genome, rng),
            Self::FlipKBits { k } => flip_k_bits_mutation(genome, *k, rng),
            Self::SwapOppositeBits => swap_opposite_bits_mutation(genome, rng),
        }
    }
}

/// The closed interval of each dimension of a real-valued genome, such as `-1.0..=1.0`, within
/// which the real-valued mutations keep the genome.
///
/// Every interval has finite endpoints, and its lower endpoint is at most its upper endpoint;
/// equal endpoints fix the value of their dimension. The intervals are checked once, when the
/// bounds are created, and cannot be changed afterward, so a mutation that uses the bounds checks
/// only the genome. The bounds read as a slice of the intervals.
///
/// # Example
/// ```
/// use rusty_genes::*;
///
/// let bounds = Bounds::new(vec![-1.0..=1.0, 2.0..=2.0])?;
/// assert_eq!(bounds.len(), 2);
/// assert_eq!(bounds[1], 2.0..=2.0);
///
/// assert!(Bounds::new(vec![1.0..=-1.0]).is_err());
/// assert!(Bounds::new(vec![0.0..=f64::INFINITY]).is_err());
/// # Ok::<(), InvalidParameter>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Bounds {
    intervals: Vec<RangeInclusive<f64>>,
}

impl Bounds {
    /// Creates bounds from one closed interval per dimension.
    ///
    /// # Errors
    /// Returns [`InvalidParameter`] if an interval has a non-finite endpoint or a
    /// lower endpoint greater than its upper endpoint.
    pub fn new(intervals: Vec<RangeInclusive<f64>>) -> Result<Self, InvalidParameter> {
        // Validate independent intervals in blocks so that the checks can vectorize.
        let invalid = intervals.chunks(64).any(|block| {
            block.iter().fold(false, |invalid, range| {
                let (low, high) = (range.start(), range.end());
                invalid | !low.is_finite() | !high.is_finite() | (low > high)
            })
        });
        if invalid {
            Err(InvalidParameter {
                name: "bounds",
                constraint: "endpoints must be finite and lower must not exceed upper",
            })
        } else {
            Ok(Self { intervals })
        }
    }
}

impl Deref for Bounds {
    type Target = [RangeInclusive<f64>];

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.intervals
    }
}

/// In-place variation for real-valued genomes.
///
/// Each strategy owns the [`Bounds`] of the dimensions, so a model can keep it as a field and
/// reuse it for every mutation.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum RealMutationStrategy {
    /// Resamples each dimension independently with probability `1 / genome.len()`.
    ///
    /// This selects one dimension on average for a nonempty genome. An empty genome with empty bounds
    /// is left unchanged. Use [`uniform_reset_mutation`] to specify a different probability.
    UniformReset { bounds: Bounds },

    /// Perturbs each dimension independently with probability `1 / genome.len()`.
    ///
    /// `step_fraction` sets the maximum step as a fraction of the interval width and must
    /// be in `[0, 1]`.
    /// Use [`uniform_perturbation_mutation`] to specify a different probability.
    UniformPerturbation { bounds: Bounds, step_fraction: f64 },

    /// Applies bounded polynomial mutation to each dimension independently with probability
    /// `1 / genome.len()`.
    ///
    /// Larger values of `eta` favor smaller steps. `eta` must be finite and nonnegative.
    /// Use [`polynomial_mutation`] to specify a different probability.
    Polynomial { bounds: Bounds, eta: f64 },

    /// Adds zero-mean Gaussian noise to each dimension with probability `1 / genome.len()`.
    ///
    /// The standard deviation is measured in the genome's units and must be finite and
    /// nonnegative. Selected values are clamped to their bounds. Use [`gaussian_mutation`]
    /// to specify a different probability.
    Gaussian {
        bounds: Bounds,
        standard_deviation: f64,
    },
}

impl RealMutationStrategy {
    /// Varies a real-valued genome without changing its length. Unselected dimensions remain
    /// unchanged.
    ///
    /// # Panics
    /// Panics if the genome does not have one value per interval of the bounds, or if
    /// `step_fraction`, `eta`, or `standard_deviation` is outside the domain that its variant
    /// documents. All genome values must be finite. This precondition is checked only when
    /// debug assertions are enabled.
    pub fn mutate(&self, genome: &mut [f64], rng: &mut Rng) {
        let probability = 1.0 / genome.len().max(1) as f64;
        match self {
            Self::UniformReset { bounds } => {
                uniform_reset_mutation(genome, bounds, probability, rng)
            }
            Self::UniformPerturbation {
                bounds,
                step_fraction,
            } => uniform_perturbation_mutation(genome, bounds, probability, *step_fraction, rng),
            Self::Polynomial { bounds, eta } => {
                polynomial_mutation(genome, bounds, probability, *eta, rng)
            }
            Self::Gaussian {
                bounds,
                standard_deviation,
            } => gaussian_mutation(genome, bounds, probability, *standard_deviation, rng),
        }
    }
}

/// In-place variation for genomes whose genes take values from a finite set and may repeat,
/// such as categories, integer codes, or the machine assigned to each job.
///
/// Every strategy preserves the genome's length. For genes whose counts must be preserved, see
/// [`PermutationMutationStrategy`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum CategoricalMutationStrategy<G> {
    /// Copies one gene's value over another position using [`duplicate_mutation`].
    ///
    /// It only reuses values already in the genome.
    Duplicate,

    /// Replaces each gene with probability `1 / genome.len()` by a value drawn uniformly from
    /// `values`, which can introduce a value absent from the genome.
    ///
    /// The strategy owns `values`; without values, the genome is left unchanged. Use
    /// [`random_reset_mutation`] to specify a different probability.
    RandomReset { values: Vec<G> },
}

impl<G: Clone> CategoricalMutationStrategy<G> {
    /// Varies a categorical genome without changing its length.
    ///
    /// # Example
    /// ```
    /// use rusty_genes::*;
    ///
    /// let colors = vec!["red", "green", "blue"];
    /// let mut genome = ["red"; 6];
    /// let strategy = CategoricalMutationStrategy::RandomReset { values: colors.clone() };
    /// strategy.mutate(&mut genome, &mut Rng::from_seed(3));
    /// assert!(genome.iter().all(|color| colors.contains(color)));
    /// ```
    pub fn mutate(&self, genome: &mut [G], rng: &mut Rng) {
        match self {
            Self::Duplicate => duplicate_mutation(genome, rng),
            Self::RandomReset { values } => {
                let probability = 1.0 / genome.len().max(1) as f64;
                random_reset_mutation(genome, values, probability, rng);
            }
        }
    }
}

/// Exchanges two distinct positions chosen uniformly from `genome`.
///
/// Gene counts are preserved. Genomes with fewer than two genes are unchanged; equal values
/// at the chosen positions can also leave the genome unchanged.
///
/// # Example
/// ```
/// use rusty_genes::*;
///
/// let original = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
/// let mut genome = original.clone();
///
/// swap_mutation(&mut genome, &mut Rng::from_seed(1));
///
/// let changed = (0..10).filter(|&i| genome[i] != original[i]).collect::<Vec<_>>();
/// assert_eq!(changed.len(), 2);
/// assert_eq!(genome[changed[0]], original[changed[1]]);
/// assert_eq!(genome[changed[1]], original[changed[0]]);
/// ```
#[inline]
pub fn swap_mutation<G>(genome: &mut [G], rng: &mut Rng) {
    let n = genome.len();
    if n < 2 {
        return;
    }

    let (p1, p2) = random_pair(n, rng);
    genome.swap(p1, p2);
}

/// Shuffles a random contiguous range of at least two genes, preserving gene counts.
///
/// Range lengths are uniform, then starts are uniform for the chosen length. Fewer than two
/// genes are left unchanged, and shuffling can also reproduce the original order.
///
/// # Example
/// ```
/// use rusty_genes::*;
///
/// let mut genome = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
///
/// scramble_mutation(&mut genome, &mut Rng::from_seed(1));
///
/// let mut genes = genome.clone();
/// genes.sort_unstable();
/// assert_eq!(genes, vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
/// ```
#[inline]
pub fn scramble_mutation<G>(genome: &mut [G], rng: &mut Rng) {
    let n = genome.len();
    if n < 2 {
        return;
    }

    let range = bounded_random_range(n, 2, n, rng);
    rng.shuffle(&mut genome[range]);
}

/// Reverses a random contiguous range of at least two genes, preserving gene counts.
///
/// Range lengths are uniform, then starts are uniform for the chosen length. Genomes with
/// fewer than two genes are unchanged.
///
/// # Example
/// ```
/// use rusty_genes::*;
///
/// let original = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
/// let mut genome = original.clone();
///
/// inversion_mutation(&mut genome, &mut Rng::from_seed(1));
///
/// let start = (0..10).position(|i| genome[i] != original[i]).unwrap();
/// let end = (0..10).rposition(|i| genome[i] != original[i]).unwrap() + 1;
/// assert!(genome[start..end].iter().eq(original[start..end].iter().rev()));
/// ```
#[inline]
pub fn inversion_mutation<G>(genome: &mut [G], rng: &mut Rng) {
    let n = genome.len();
    if n < 2 {
        return;
    }

    let range = bounded_random_range(n, 2, n, rng);
    genome[range].reverse();
}

/// Moves one gene to a distinct position before or after it, shifting the intervening genes.
///
/// Source and destination form a uniformly chosen ordered pair. Gene counts are preserved,
/// and genomes with fewer than two genes are unchanged.
///
/// # Example
/// ```
/// use rusty_genes::*;
///
/// let original = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
/// let mut genome = original.clone();
///
/// insertion_mutation(&mut genome, &mut Rng::from_seed(1));
///
/// // The genes from the old to the new position of the moved gene shift by one position.
/// let start = (0..10).position(|i| genome[i] != original[i]).unwrap();
/// let end = (0..10).rposition(|i| genome[i] != original[i]).unwrap() + 1;
/// let mut moved_left = original[start..end].to_vec();
/// moved_left.rotate_right(1);
/// let mut moved_right = original[start..end].to_vec();
/// moved_right.rotate_left(1);
/// assert!(genome[start..end] == moved_left || genome[start..end] == moved_right);
/// ```
#[inline]
pub fn insertion_mutation<G>(genome: &mut [G], rng: &mut Rng) {
    let n = genome.len();
    if n < 2 {
        return;
    }

    let (from, to) = random_pair(n, rng);
    if from > to {
        genome[to..=from].rotate_right(1);
    } else {
        genome[from..=to].rotate_left(1);
    }
}

/// Copies one gene's value over another, using uniformly chosen distinct positions.
///
/// This can drop one gene and repeat another, so it does not preserve permutations. It never
/// introduces a value that the genome lacks; [`random_reset_mutation`] can. Genomes with fewer
/// than two genes are unchanged.
///
/// # Example
/// ```
/// use rusty_genes::*;
///
/// let original = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
/// let mut genome = original.clone();
///
/// duplicate_mutation(&mut genome, &mut Rng::from_seed(1));
///
/// let changed = (0..10).filter(|&i| genome[i] != original[i]).collect::<Vec<_>>();
/// assert_eq!(changed.len(), 1);
/// assert_eq!(genome.iter().filter(|&&gene| gene == genome[changed[0]]).count(), 2);
/// ```
#[inline]
pub fn duplicate_mutation<G: Clone>(genome: &mut [G], rng: &mut Rng) {
    let n = genome.len();
    if n < 2 {
        return;
    }

    let (p1, p2) = random_pair(n, rng);
    genome[p2] = genome[p1].clone();
}

/// Replaces each selected gene with a value drawn uniformly from `values`.
///
/// Each gene is selected independently with `probability`, as [`Rng::random_bool`] decides: a
/// probability of 0.0 or less, or NaN, selects no gene, and one of 1.0 or more selects every
/// gene. A new value may equal the current one. Unlike [`duplicate_mutation`], this can
/// introduce a value absent from the genome. Unselected genes keep their values, and empty
/// genomes are allowed. Without values, no gene is selected, as with a probability of zero.
///
/// # Example
/// ```
/// use rusty_genes::*;
///
/// // Assigns each of four jobs to one of three machines.
/// let machines = ['a', 'b', 'c'];
/// let mut assignment = ['a'; 4];
/// random_reset_mutation(&mut assignment, &machines, 1.0, &mut Rng::from_seed(1));
/// assert!(assignment.iter().all(|machine| machines.contains(machine)));
/// ```
pub fn random_reset_mutation<G: Clone>(
    genome: &mut [G],
    values: &[G],
    probability: f64,
    rng: &mut Rng,
) {
    let selection = Selection::new(if values.is_empty() { 0.0 } else { probability });
    if selection.never_selects() {
        return;
    }
    for gene in genome {
        if selection.selects(rng) {
            *gene = values[rng.random_range(0..values.len())].clone();
        }
    }
}

/// Flips each bit independently with `probability`, as [`Rng::random_bool`] decides.
///
/// A probability of 0.0 or less, or NaN, leaves every bit unchanged without drawing random
/// numbers; any other probability draws one number per bit from `rng`, and one of 1.0 or more
/// flips every bit. Unlike rearrangement operators, this can introduce a bit value absent from
/// the genome. Empty genomes are allowed.
///
/// # Example
/// ```
/// use rusty_genes::{bit_flip_mutation, Rng};
///
/// let mut bits = [false, false, false];
/// bit_flip_mutation(&mut bits, 1.0, &mut Rng::from_seed(1));
/// assert_eq!(bits, [true, true, true]);
/// ```
pub fn bit_flip_mutation(genome: &mut [bool], probability: f64, rng: &mut Rng) {
    let selection = Selection::new(probability);
    if selection.never_selects() {
        return;
    }
    // Every bit uses one draw whether or not it flips, so the flip needs no branch.
    for bit in genome {
        *bit ^= selection.selects(rng);
    }
}

/// Flips exactly one uniformly chosen bit in `genome`.
///
/// An empty genome is left unchanged without drawing randomness.
#[inline]
pub fn flip_one_bit_mutation(genome: &mut [bool], rng: &mut Rng) {
    if !genome.is_empty() {
        let index = rng.random_range(0..genome.len());
        genome[index] = !genome[index];
    }
}

/// Flips exactly `k` bits chosen uniformly without replacement.
///
/// If `k` is zero or equals the genome length, the result is determined without drawing
/// randomness.
///
/// # Panics
/// Panics if `k` exceeds the genome length.
pub fn flip_k_bits_mutation(genome: &mut [bool], k: usize, rng: &mut Rng) {
    let length = genome.len();
    assert!(
        k <= length,
        "`k` must not exceed the genome length {length}, but is {k}"
    );

    // Bound the stack buffer and the cost of checking for duplicate indices.
    const SMALL_SAMPLE_LIMIT: usize = 11;
    match k {
        0 => {}
        _ if k == length => {
            for bit in genome {
                *bit = !*bit;
            }
        }
        1 => flip_one_bit_mutation(genome, rng),
        2..=SMALL_SAMPLE_LIMIT if length <= u32::MAX as usize => {
            let mut indices = [0; SMALL_SAMPLE_LIMIT];
            let indices = &mut indices[..k];
            rng.sample_small_indices(length as u32, indices);
            for &index in indices.iter() {
                let bit = &mut genome[index as usize];
                *bit = !*bit;
            }
        }
        _ => {
            for index in rng.sample_indices(length, k) {
                let bit = &mut genome[index];
                *bit = !*bit;
            }
        }
    }
}

/// Exchanges a uniformly chosen `true` bit with a uniformly chosen `false` bit.
///
/// This preserves the number of `true` bits. A genome missing either bit value is left
/// unchanged without drawing randomness.
pub fn swap_opposite_bits_mutation(genome: &mut [bool], rng: &mut Rng) {
    let true_count = genome.iter().filter(|&&bit| bit).count();
    let false_count = genome.len() - true_count;
    if true_count == 0 || false_count == 0 {
        return;
    }

    let true_rank = rng.random_range(0..true_count);
    let false_rank = rng.random_range(0..false_count);
    let index_of = |value, mut rank: usize| {
        // Count full blocks before scanning individual bits so that the count can vectorize.
        const BLOCK_LEN: usize = 128;
        let mut offset = 0;
        let mut candidates = &*genome;
        while candidates.len() >= BLOCK_LEN {
            let (block, rest) = candidates.split_at(BLOCK_LEN);
            let matches = block.iter().filter(|&&bit| bit == value).count();
            if rank < matches {
                candidates = block;
                break;
            }
            rank -= matches;
            offset += BLOCK_LEN;
            candidates = rest;
        }
        let mut remaining = rank + 1;
        offset
            + candidates
                .iter()
                .position(|&bit| {
                    remaining -= usize::from(bit == value);
                    remaining == 0
                })
                .expect("the chosen rank is within the bit count")
    };
    let true_index = index_of(true, true_rank);
    let false_index = index_of(false, false_rank);
    genome.swap(true_index, false_index);
}

/// Resamples the value in each selected dimension uniformly within its closed interval.
///
/// Each dimension is selected independently with `probability`, as [`Rng::random_bool`]
/// decides: a probability of 0.0 or less, or NaN, selects none, and one of 1.0 or more selects
/// every dimension. `bounds` supplies one interval per dimension. Equal endpoints fix the
/// selected value to that endpoint. Finite values outside their reset intervals are allowed.
/// Unselected dimensions keep their values. Empty genomes with empty bounds are allowed.
///
/// Sampling uses a discrete uniform fraction with 53 random bits, including zero and one,
/// and rounds the interpolated value to `f64`. Results stay finite and within the interval,
/// including intervals spanning `-f64::MAX` to `f64::MAX`.
///
/// # Panics
/// Panics if the genome does not have one value per interval of `bounds`. All genome values
/// must be finite. This precondition is checked only when debug assertions are enabled, even
/// when no dimension is selected.
///
/// # Example
/// ```
/// use rusty_genes::{uniform_reset_mutation, Bounds, Rng};
///
/// let mut parameters = [0.0, 0.0];
/// let bounds = Bounds::new(vec![-1.0..=1.0, 2.0..=2.0])?;
/// uniform_reset_mutation(&mut parameters, &bounds, 1.0, &mut Rng::from_seed(1));
/// assert!((-1.0..=1.0).contains(&parameters[0]));
/// assert_eq!(parameters[1], 2.0);
/// # Ok::<(), rusty_genes::InvalidParameter>(())
/// ```
pub fn uniform_reset_mutation(
    genome: &mut [f64],
    bounds: &Bounds,
    probability: f64,
    rng: &mut Rng,
) {
    assert_genome(genome, bounds);
    let selection = Selection::new(probability);
    if selection.never_selects() {
        return;
    }
    for (value, range) in genome.iter_mut().zip(bounds.iter()) {
        if selection.selects(rng) {
            let (low, high) = (*range.start(), *range.end());
            *value = if low == high {
                low
            } else {
                let unit = (rng.next_u64() >> 11) as f64 / ((1_u64 << 53) - 1) as f64;
                // Opposite-sign endpoints can have an infinite difference even though every
                // point of their interval is finite. A convex combination avoids that difference.
                let sampled = if low < 0.0 && high > 0.0 {
                    (1.0 - unit) * low + unit * high
                } else {
                    low + (high - low) * unit
                };
                sampled.clamp(low, high)
            };
        }
    }
}

/// Adds a uniformly sampled signed step to each selected dimension's value, then clamps the
/// result to its interval. The step magnitude is at most `step_fraction` times the interval width.
///
/// Each dimension is selected independently with `probability`, as [`Rng::random_bool`]
/// decides. `bounds` supplies one closed interval per dimension. Unselected dimensions keep
/// their values.
///
/// # Panics
/// Panics if the genome does not have one value per interval of `bounds`, or if
/// `step_fraction` is outside `[0, 1]` or is NaN. All genome values must be finite. This
/// precondition is checked only when debug assertions are enabled.
pub fn uniform_perturbation_mutation(
    genome: &mut [f64],
    bounds: &Bounds,
    probability: f64,
    step_fraction: f64,
    rng: &mut Rng,
) {
    assert!(
        (0.0..=1.0).contains(&step_fraction),
        "`step_fraction` must be between 0.0 and 1.0, inclusive, but is {step_fraction}"
    );
    perturb_dimensions(genome, bounds, probability, rng, |value, low, high, rng| {
        let fraction = step_fraction * (2.0 * rng.random_f64() - 1.0);
        let width = high - low;
        if width.is_finite() {
            value + fraction * width
        } else {
            let half_width = high * 0.5 - low * 0.5;
            2.0_f64.mul_add(fraction * half_width, value)
        }
    })
}

/// Applies bounded polynomial mutation to the value in each selected dimension.
///
/// Each dimension is selected independently with `probability`, as [`Rng::random_bool`]
/// decides. `bounds` supplies one closed interval per dimension. Selected values are clamped
/// to their intervals before sampling the perturbation. Larger distribution indices `eta` favor
/// smaller steps. Unselected dimensions keep their values.
///
/// # Panics
/// Panics if the genome does not have one value per interval of `bounds`, or if `eta` is
/// negative or not finite. All genome values must be finite. This precondition is checked only
/// when debug assertions are enabled.
pub fn polynomial_mutation(
    genome: &mut [f64],
    bounds: &Bounds,
    probability: f64,
    eta: f64,
    rng: &mut Rng,
) {
    assert_nonnegative_finite("eta", eta);
    let power = eta + 1.0;
    perturb_dimensions(genome, bounds, probability, rng, |value, low, high, rng| {
        polynomial_perturbation(value.clamp(low, high), low, high, power, rng)
    })
}

/// Adds zero-mean Gaussian noise to each selected dimension, then clamps it to its interval.
///
/// Each dimension is selected independently with `probability`, as [`Rng::random_bool`]
/// decides. `bounds` supplies one closed interval per dimension. `standard_deviation` is
/// measured in the genome's units. A standard deviation of zero clamps selected values without
/// adding noise. Unselected dimensions keep their values.
///
/// # Panics
/// Panics if the genome does not have one value per interval of `bounds`, or if
/// `standard_deviation` is negative or not finite. All genome values must be finite. This
/// precondition is checked only when debug assertions are enabled.
pub fn gaussian_mutation(
    genome: &mut [f64],
    bounds: &Bounds,
    probability: f64,
    standard_deviation: f64,
    rng: &mut Rng,
) {
    assert_nonnegative_finite("standard_deviation", standard_deviation);
    perturb_dimensions(genome, bounds, probability, rng, |value, _, _, rng| {
        if standard_deviation == 0.0 {
            return value;
        }
        // Box–Muller uses a uniform draw in (0, 1] for the logarithm.
        let radius = (-2.0 * (-rng.random_f64()).ln_1p()).sqrt();
        let angle = std::f64::consts::TAU * rng.random_f64();
        let normal = radius * angle.cos();
        standard_deviation.mul_add(normal, value)
    })
}

fn perturb_dimensions(
    genome: &mut [f64],
    bounds: &Bounds,
    probability: f64,
    rng: &mut Rng,
    perturb: impl Fn(f64, f64, f64, &mut Rng) -> f64,
) {
    assert_genome(genome, bounds);
    let selection = Selection::new(probability);
    if selection.never_selects() {
        return;
    }
    for (value, range) in genome.iter_mut().zip(bounds.iter()) {
        if selection.selects(rng) {
            let (low, high) = (*range.start(), *range.end());
            *value = if low == high {
                low
            } else {
                perturb(*value, low, high, rng).clamp(low, high)
            };
        }
    }
}

// Keep the width finite even when the interval spans more than f64::MAX.
fn scaled_interval_width(low: f64, high: f64) -> (f64, f64) {
    let width = high - low;
    if width.is_infinite() {
        (high * 0.5 - low * 0.5, 2.0)
    } else {
        (width, 1.0)
    }
}

fn add_scaled_step(value: f64, step: f64, scale: f64) -> f64 {
    if scale == 1.0 {
        value + step
    } else {
        // The doubled step can overflow before adding an opposite-signed value.
        scale.mul_add(step, value)
    }
}

fn polynomial_perturbation(value: f64, low: f64, high: f64, power: f64, rng: &mut Rng) -> f64 {
    let draw = 2.0 * rng.random_f64() - 1.0;
    let endpoint = if draw < 0.0 { low } else { high };
    if draw.abs() == 1.0 {
        return endpoint;
    }

    let (width, scale) = scaled_interval_width(low, high);
    let inverse_scale = if scale == 1.0 { 1.0 } else { 0.5 };
    let distance = ((endpoint * inverse_scale - value * inverse_scale).abs() / width).min(1.0);
    // Invert the polynomial distribution on the chosen side of the current value.
    // ln_1p and exp_m1 preserve small distances and small perturbations.
    let mass = -(power * (-distance).ln_1p()).exp_m1();
    let fraction = -((-draw.abs() * mass).ln_1p() / power).exp_m1();
    add_scaled_step(value, fraction.copysign(draw) * width, scale)
}

/// Checks the genome length and, with debug assertions enabled, gene finiteness.
fn assert_genome(genome: &[f64], bounds: &Bounds) {
    assert_eq!(
        genome.len(),
        bounds.len(),
        "the genome must have one value per interval of `bounds`"
    );
    debug_assert!(
        genome.iter().all(|value| value.is_finite()),
        "the values of the genome must be finite"
    );
}

/// Panics unless the parameter `name` is finite and nonnegative.
fn assert_nonnegative_finite(name: &str, value: f64) {
    assert!(
        value >= 0.0 && value.is_finite(),
        "`{name}` must be finite and nonnegative, but is {value}"
    );
}
