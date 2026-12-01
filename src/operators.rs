use super::*;
use std::{
    collections::{HashMap, HashSet},
    hash::{BuildHasherDefault, Hash, Hasher},
};

mod mutation;
pub use mutation::*;

mod crossover;
pub use crossover::*;

mod selection;
pub use selection::*;

mod survival;
pub use survival::*;

/// A hash map keyed by genes, using [`GeneHasher`].
type GeneMap<K, V> = HashMap<K, V, BuildHasherDefault<GeneHasher>>;

/// A hash set of genes, using [`GeneHasher`].
type GeneSet<K> = HashSet<K, BuildHasherDefault<GeneHasher>>;

/// Non-cryptographic hashing for permutation-operator lookups and population deduplication.
///
/// These paths repeatedly hash model-supplied genes or individuals. The hasher is neither
/// randomly seeded nor resistant to collision attacks; it assumes those inputs are not
/// adversarial. Reproducible results must follow genome order or explicitly sorted indices
/// rather than depend on the iteration order of these hash tables.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct GeneHasher(u64);

impl GeneHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        // The multiply-rotate step of the FxHash function.
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

impl Hasher for GeneHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut words = bytes.chunks_exact(8);
        for word in &mut words {
            let word = word.try_into().expect("a word has 8 bytes");
            self.add(u64::from_le_bytes(word));
        }
        let rest = words.remainder();
        if !rest.is_empty() {
            let mut word = [0; 8];
            word[..rest.len()].copy_from_slice(rest);
            self.add(u64::from_le_bytes(word));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(i.into());
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add(i.into());
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i.into());
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
}

const BIT_COUNT_BLOCK: usize = 128;
// `count_ones` sums each block in a `u8`, so a larger block would overflow.
const _: () = assert!(BIT_COUNT_BLOCK <= u8::MAX as usize);

/// Returns the number of genes equal to `true` in a binary genome.
///
/// An empty genome has a count of zero.
///
/// # Example
/// ```
/// use rusty_genes::count_ones;
///
/// let genome = [true, false, true, true];
/// assert_eq!(count_ones(&genome), 3);
/// assert_eq!(count_ones(&[]), 0);
/// ```
pub fn count_ones(genome: &[bool]) -> usize {
    // Each block fits in a byte, so counts can be accumulated in narrow lanes before widening.
    genome
        .chunks(BIT_COUNT_BLOCK)
        .map(|block| usize::from(block.iter().map(|&bit| u8::from(bit)).sum::<u8>()))
        .sum()
}

/// Uniformly samples an ordered pair of distinct indices in `0..n`.
///
/// Either index may be the larger one.
///
/// # Panics
/// Panics if `n` is less than 2.
///
/// # Example
/// ```
/// use rusty_genes::*;
///
/// let (p1, p2) = random_pair(10, &mut Rng::from_seed(1));
/// assert!(p1 < 10 && p2 < 10 && p1 != p2);
/// ```
#[inline]
pub fn random_pair(n: usize, rng: &mut Rng) -> (usize, usize) {
    assert!(
        n >= 2,
        "sampling a pair requires at least two indices, got {n}"
    );

    let p1 = rng.random_range(0..n);
    let mut p2 = rng.random_range(0..n - 1);
    if p2 >= p1 {
        p2 += 1;
    }
    (p1, p2)
}

/// Returns a random non-empty range as a subset of `0..n`.
///
/// The length of the range is uniformly distributed between 1 and `n`, and for a given length,
/// the start of the range is uniformly distributed over the positions the length allows.
///
/// # Panics
/// Panics if `n` is zero.
///
/// # Example
/// ```
/// use rusty_genes::*;
///
/// let range = random_range(10, &mut Rng::from_seed(1));
/// assert!(!range.is_empty() && range.end <= 10);
/// ```
#[inline]
pub fn random_range(n: usize, rng: &mut Rng) -> std::ops::Range<usize> {
    debug_assert!(n != 0, "sampling a non-empty range requires n > 0");
    bounded_random_range(n, 1, n, rng)
}

/// Returns a random range as a subset of `0..n`, with the additional constraint that the length
/// of the range is between `min_len` and `max_len` (inclusive).
///
/// The length of the range is uniformly distributed between `min_len` and `max_len`, and for
/// a given length, the start of the range is uniformly distributed over the positions the length
/// allows.
///
/// A zero length is allowed when `min_len` is zero; its start may be anywhere in `0..=n`.
/// Bounds may be as large as [`usize::MAX`], including when the length is zero.
///
/// # Panics
/// Panics if `min_len` is larger than `max_len`, or if `max_len` is larger
/// than `n`.
///
/// # Example
/// ```
/// use rusty_genes::*;
///
/// let range = bounded_random_range(10, 3, 5, &mut Rng::from_seed(1));
/// assert!((3..=5).contains(&range.len()) && range.end <= 10);
/// ```
#[inline]
pub fn bounded_random_range(
    n: usize,
    min_len: usize,
    max_len: usize,
    rng: &mut Rng,
) -> std::ops::Range<usize> {
    assert!(
        min_len <= max_len && max_len <= n,
        "range lengths must satisfy min_len <= max_len <= n (got {min_len}, {max_len}, {n})"
    );

    let length = rng.random_range(min_len..=max_len);
    let start = rng.random_range(0..=n - length);
    let end = start + length;
    start..end
}

/// Returns the undirected neighboring gene pairs shared by two cyclic genomes.
///
/// The last and first genes are neighbors too, and reversing a pair does not change its
/// identity. Pairs follow their order in the shorter genome, using `genome1` on equal lengths.
/// Repeated pairs are not deduplicated. Either input having fewer than two genes gives no pairs.
///
/// # Example
/// ```
/// use rusty_genes::*;
///
/// let genome1 = vec![1, 2, 3, 4, 5];
/// let genome2 = vec![1, 3, 2, 4, 5];
///
/// let common = common_neighbors(&genome1, &genome2);
/// assert_eq!(common, vec![(2, 3), (4, 5), (1, 5)]);
/// ```
pub fn common_neighbors<G>(genome1: &[G], genome2: &[G]) -> Vec<(G, G)>
where
    G: Copy + PartialOrd + Eq + Hash,
{
    if genome1.len() < 2 || genome2.len() < 2 {
        return Vec::new();
    }

    let (genome1, genome2) = if genome1.len() <= genome2.len() {
        (genome1, genome2)
    } else {
        (genome2, genome1)
    };

    let mut neighbors1 = Vec::with_capacity(genome1.len());
    let mut neighbors2 = GeneSet::with_capacity_and_hasher(genome2.len(), Default::default());

    let neighbor = |a: &G, b: &G| if a < b { (*a, *b) } else { (*b, *a) };

    neighbors1.extend(
        genome1
            .windows(2)
            .map(|w| neighbor(&w[0], &w[1]))
            .chain(std::iter::once(neighbor(
                genome1.last().unwrap(),
                genome1.first().unwrap(),
            ))),
    );
    neighbors2.extend(
        genome2
            .windows(2)
            .map(|w| neighbor(&w[0], &w[1]))
            .chain(std::iter::once(neighbor(
                genome2.last().unwrap(),
                genome2.first().unwrap(),
            ))),
    );

    // Incomparable genes have no canonical ordering, so either orientation can match.
    neighbors1.retain(|&(a, b)| {
        neighbors2.contains(&(a, b))
            || (a.partial_cmp(&b).is_none() && neighbors2.contains(&(b, a)))
    });
    neighbors1
}

/// Groups permutation genes into maximal chains of neighbors shared by both cyclic genomes.
///
/// Each distinct gene of `genome1` belongs to one partition. Its chain can run backwards or
/// wrap around a genome's ends because [`common_neighbors`] treats links as undirected.
/// Genomes with no common links give single-gene partitions; an empty `genome1` gives none.
///
/// # Example
/// ```
/// use rusty_genes::*;
///
/// let genome1 = vec![1, 2, 3, 4, 5];
/// let genome2 = vec![1, 3, 2, 4, 5];
///
/// let partitions = common_partitions(&genome1, &genome2);
/// assert_eq!(partitions, vec![vec![1, 5, 4], vec![2, 3]]);
/// ```
pub fn common_partitions<G>(genome1: &[G], genome2: &[G]) -> Vec<Vec<G>>
where
    G: Copy + PartialOrd + Eq + Hash,
{
    let mut partitions = Vec::with_capacity(genome1.len());
    let mut visited = GeneSet::with_capacity_and_hasher(genome1.len(), Default::default());

    // The common neighbors of each gene, in the order of the common neighbor pairs.
    let mut neighbors =
        GeneMap::<G, Vec<G>>::with_capacity_and_hasher(genome1.len(), Default::default());
    for (a, b) in common_neighbors(genome1, genome2) {
        neighbors.entry(a).or_default().push(b);
        neighbors.entry(b).or_default().push(a);
    }

    for &node in genome1.iter() {
        if visited.contains(&node) {
            continue;
        }

        let mut partition = vec![node];
        visited.insert(node);
        extend_chain(&mut partition, node, &neighbors, &mut visited);

        // The gene may be in the middle of a chain, so the chain can also continue from its
        // other neighbor; that part precedes the gene in the partition.
        let mut head = Vec::new();
        extend_chain(&mut head, node, &neighbors, &mut visited);
        if !head.is_empty() {
            head.reverse();
            head.append(&mut partition);
            partition = head;
        }

        partitions.push(partition);
    }

    partitions
}

/// Follows the chain of common neighbors from `start` while it reaches unvisited genes, and
/// appends those genes to `chain` in the order they are reached.
fn extend_chain<G>(
    chain: &mut Vec<G>,
    start: G,
    neighbors: &GeneMap<G, Vec<G>>,
    visited: &mut GeneSet<G>,
) where
    G: Copy + Eq + Hash,
{
    let mut last = start;
    while let Some(next) = neighbors.get(&last).and_then(|neighbors| {
        neighbors
            .iter()
            .copied()
            .find(|neighbor| !visited.contains(neighbor))
    }) {
        chain.push(next);
        visited.insert(next);
        last = next;
    }
}
