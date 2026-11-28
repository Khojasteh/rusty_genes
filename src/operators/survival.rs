use super::*;
use rayon::prelude::*;

/// Chooses the individuals of the next generation from a population and the candidates bred
/// from it.
///
/// The policy is part of algorithms that may be moved to other threads, so it must be [`Send`]
/// and [`Sync`].
pub trait SurvivalPolicy<I: Individual>: Send + Sync {
    /// Adds the survivors among the individuals of `population` and `candidates` to `next`.
    ///
    /// `candidates` arrive in breeding order and refer to parents by indices in `population`.
    /// Compare their scores under [`Population::objective`]. `next` may already hold elites;
    /// its insertion methods reject invalid individuals, apply its [`Duplicates`] rule, and
    /// enforce capacity.
    ///
    /// Fill unused places when this policy and the duplicates rule permit enough valid survivors.
    /// Unfilled places make the next population smaller; no further breeding is attempted
    /// during this generation to replace them.
    ///
    /// Under [`Duplicates::Allow`], `next` accepts another copy of a population member it
    /// already holds as an elite. The built-in policies add each member of `population` at most
    /// once, counting the copies that `next` held before they were called. A copy added by
    /// [`Generation::insert_member`] counts as the member it was taken from, which
    /// [`Generation::member_index`] tells; a copy added by [`Generation::insert`] counts as the
    /// first member with the same genome and score that the policy adds.
    fn select_survivors(
        &self,
        population: &Population<I>,
        candidates: Vec<Candidate<I>>,
        next: &mut Generation<I>,
        rng: &mut Rng,
    );
}

/// Delegates to the boxed policy, so that a policy chosen at run time can choose the survivors
/// of an algorithm.
impl<I: Individual, V: SurvivalPolicy<I> + ?Sized> SurvivalPolicy<I> for Box<V> {
    #[inline]
    fn select_survivors(
        &self,
        population: &Population<I>,
        candidates: Vec<Candidate<I>>,
        next: &mut Generation<I>,
        rng: &mut Rng,
    ) {
        (**self).select_survivors(population, candidates, next, rng);
    }
}

/// The survival policy in which each candidate competes with its fittest parent.
///
/// A candidate survives if it is valid and at least as fit as its
/// [fittest parent](Candidate::fittest_parent) under the population's objective; otherwise that
/// parent survives. Under [`Duplicates::Deny`], each genome survives at most once. When these survivors
/// do not fill the next generation, the fittest population members permitted by the duplicates
/// rule fill remaining places. Each population member joins the next generation at most once,
/// including as an elite that the next generation already holds.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct FamilyCompetition;

impl<I: Individual> SurvivalPolicy<I> for FamilyCompetition {
    fn select_survivors(
        &self,
        population: &Population<I>,
        candidates: Vec<Candidate<I>>,
        next: &mut Generation<I>,
        _: &mut Rng,
    ) {
        let objective = population.objective();
        let mut members = Members::new(population, next);
        for candidate in candidates {
            let parent = candidate.fittest_parent();
            let bred = candidate.individual();
            if bred.is_valid()
                && objective.is_at_least_as_fit(bred.score(), population[parent].score())
            {
                next.insert(candidate.into_individual());
            } else {
                members.add(parent, next);
            }
        }
        members.fill(next);
    }
}

/// The survival policy in which candidates compete with their parents for their places in the
/// population.
///
/// Each individual of the population holds a place. A candidate takes the place of its
/// [fittest parent](Candidate::fittest_parent) if it is valid and at least as fit as the holder
/// of the place under the population's objective: the parent itself, or a candidate that took the place
/// before it. Unlike in [`FamilyCompetition`], an individual therefore keeps its place whether
/// or not it is selected as a parent, until a candidate of its own is at least as fit, and the
/// fittest individual can only be replaced by one at least as fit.
/// Under [`Duplicates::Deny`], a candidate must also differ from every population member and
/// earlier accepted candidate. Under [`Duplicates::Allow`], equal genomes can hold different
/// places, and a new evaluation of the same genome can compete for its parent's place.
///
/// The holders of the places join the next generation from the fittest down, after the elites
/// it already holds, so when there are more holders than the next generation has room for, the
/// least fit are left out. A member that keeps its place joins only once, even when the next
/// generation already holds it as an elite. When the holders do not fill the next generation,
/// the remaining valid candidates permitted by the duplicates rule fill it, from the fittest
/// down.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PlaceCompetition;

impl<I: Individual> SurvivalPolicy<I> for PlaceCompetition {
    fn select_survivors(
        &self,
        population: &Population<I>,
        candidates: Vec<Candidate<I>>,
        next: &mut Generation<I>,
        _: &mut Rng,
    ) {
        let mut carried = Carried::new(population, next);
        // The individuals are identified by their positions: the members of the population
        // first, and the candidates after them.
        let members = population.len();
        let individual = |position: usize| {
            if position < members {
                &population[position]
            } else {
                candidates[position - members].individual()
            }
        };
        let hashes = population
            .par_iter()
            .chain(candidates.par_iter().map(Candidate::individual))
            .map(hash_of)
            .collect::<Vec<_>>();

        let objective = population.objective();
        let mut present = HashIndex::default();
        for (member, &hash) in hashes[..members].iter().enumerate() {
            present.insert(hash, member);
        }
        // The holder of each place, which is its member until a candidate takes the place.
        let mut holders = (0..members).collect::<Vec<_>>();
        // Valid candidates admitted by the duplicates rule that hold no place.
        let mut spares = Vec::new();
        for (position, candidate) in (members..).zip(&candidates) {
            let hash = hashes[position];
            let bred = candidate.individual();
            if !bred.is_valid()
                || (next.duplicates() == Duplicates::Deny
                    && present
                        .find(hash, |other| individual(other) == bred)
                        .is_some())
            {
                continue;
            }
            present.insert(hash, position);

            let place = candidate.fittest_parent();
            let holder = holders[place];
            if objective.is_fitter(individual(holder).score(), bred.score()) {
                spares.push(position);
            } else {
                if holder >= members {
                    spares.push(holder);
                }
                holders[place] = position;
            }
        }

        let fittest_first = |a: &usize, b: &usize| {
            objective.cmp_fitness(individual(*b).score(), individual(*a).score())
        };
        holders.sort_by(fittest_first);
        spares.sort_by(fittest_first);

        let mut candidates = candidates
            .into_iter()
            .map(|candidate| Some(candidate.into_individual()))
            .collect::<Vec<_>>();
        for position in holders.into_iter().chain(spares) {
            if next.is_full() {
                break;
            }
            if position < members {
                let member = &population[position];
                if !carried.claim(position, member, hashes[position], next) {
                    next.insert_clone_hashed(member, hashes[position]);
                }
            } else {
                let individual = candidates[position - members]
                    .take()
                    .expect("a candidate holds at most one place");
                next.insert_hashed(individual, hashes[position]);
            }
        }
    }
}

/// Fills remaining places with valid candidates in breeding order, regardless of score.
///
/// Candidates must satisfy the next generation's capacity and duplicates rule; any elites
/// already inserted are retained. If places remain, the fittest eligible parents that have not
/// already joined as elites fill them.
/// [`Duplicates::Allow`] permits equal valid candidates to occupy separate places.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Generational;

impl<I: Individual> SurvivalPolicy<I> for Generational {
    fn select_survivors(
        &self,
        population: &Population<I>,
        candidates: Vec<Candidate<I>>,
        next: &mut Generation<I>,
        _: &mut Rng,
    ) {
        // Record the elites before candidates join, so that only elites count as carried members.
        let mut members = Members::new(population, next);
        for candidate in candidates {
            next.insert(candidate.into_individual());
        }
        members.fill(next);
    }
}

/// The individuals of a population, which survival policies add to the next generation.
///
/// Each individual is hashed at most once, however often it is added, and cloned only when the
/// next generation lacks it.
struct Members<'a, I: Individual> {
    population: &'a Population<I>,
    tried: Vec<bool>,
    carried: Carried,
}

impl<'a, I: Individual> Members<'a, I> {
    /// Prepares to add members of `population` to `next`, which may already hold elites.
    fn new(population: &'a Population<I>, next: &Generation<I>) -> Self {
        Self {
            population,
            tried: vec![false; population.len()],
            carried: Carried::new(population, next),
        }
    }

    /// Adds the individual at `index` of the population to `next`, unless `next` holds it or is
    /// full.
    fn add(&mut self, index: usize, next: &mut Generation<I>) {
        // A generation only grows, so once it holds an individual or is full, it stays so, and
        // trying the individual again would fail.
        if std::mem::replace(&mut self.tried[index], true) {
            return;
        }
        let member = &self.population[index];
        let hash = hash_of(member);
        if !self.carried.claim(index, member, hash, next) {
            next.insert_clone_hashed(member, hash);
        }
    }

    /// Adds the fittest individuals of the population that `next` lacks until `next` is full.
    fn fill(&mut self, next: &mut Generation<I>) {
        for index in (0..self.population.len()).rev() {
            if next.is_full() {
                break;
            }
            self.add(index, next);
        }
    }
}

/// The individuals that a next generation held before survival, such as elites, which count as
/// members of the population already carried into it.
///
/// A unique generation rejects another copy of these by itself. A generation that allows
/// duplicates would accept one, so each held copy is matched to one population member, and that
/// member is not added again. A copy that [`Generation::insert_member`] added is matched to the
/// member it was taken from, which keeps apart the occurrences of a repeated genome with equal
/// scores. Any other copy is matched to the first member with the same genome and score that is
/// added.
struct Carried {
    // Whether each held copy has been matched to a member.
    claimed: Vec<bool>,
    // The held copy taken from each member of the population, if any; empty if there are none.
    copies: Vec<Option<usize>>,
}

impl Carried {
    fn new<I: Individual>(population: &Population<I>, next: &Generation<I>) -> Self {
        let held = match next.duplicates() {
            Duplicates::Allow => next.len(),
            Duplicates::Deny => 0,
        };
        let mut copies = Vec::new();
        for position in 0..held {
            if let Some(member) = next.member_index(position) {
                copies.resize(population.len(), None);
                copies[member].get_or_insert(position);
            }
        }
        Self {
            claimed: vec![false; held],
            copies,
        }
    }

    /// Returns whether `next` held an unmatched copy of `member`, which is at `index` of the
    /// population and whose hash is `hash`, and matches that copy to it.
    fn claim<I: Individual>(
        &mut self,
        index: usize,
        member: &I,
        hash: u64,
        next: &Generation<I>,
    ) -> bool {
        if self.claimed.is_empty() {
            return false;
        }
        let held = match self.copies.get(index).copied().flatten() {
            Some(position) => (!self.claimed[position]).then_some(position),
            None => next.find_hashed(hash, |position, individual| {
                self.claimed.get(position) == Some(&false)
                    && next.member_index(position).is_none()
                    && individual == member
                    && individual.score().to_bits() == member.score().to_bits()
            }),
        };
        match held {
            Some(position) => {
                self.claimed[position] = true;
                true
            }
            None => false,
        }
    }
}
