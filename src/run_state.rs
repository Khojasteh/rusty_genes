use super::*;
use std::time::{Duration, Instant};

/// The current population, progress counters, elapsed time, and best solution seen in a run.
///
/// [`Evolution`] presents the state to its progress callback (unless the goal has been reached),
/// its limits, and the algorithm before breeding the next generation. The final state is returned in
/// [`Outcome`]. Earlier populations are not stored; use the callback to retain any history you need.
pub struct RunState<I: Individual> {
    population: Population<I>,
    generation: usize,
    stagnation: usize,
    fittest_so_far: I,
    started: Instant,
    elapsed: Duration,
}

impl<I: Individual> RunState<I> {
    /// Starts a run from `population` as its generation zero, timing the run from now.
    pub fn new(population: Population<I>) -> Self {
        Self::started_at(population, Instant::now())
    }

    /// Starts a run from `population` as its generation zero, timing the run from `started`.
    pub(crate) fn started_at(population: Population<I>, started: Instant) -> Self {
        let fittest_so_far = population.fittest().clone();
        Self {
            population,
            generation: 0,
            stagnation: 0,
            fittest_so_far,
            started,
            elapsed: started.elapsed(),
        }
    }

    /// Replaces the population by `replace` and, if it succeeds, records the new generation.
    ///
    /// `replace` must either replace the population and return `Ok(())`, or return an error
    /// without changing the population, as [`Population::advance`] does. The state cannot undo
    /// a change that `replace` makes before it fails, so such a change would pair the new
    /// population with the counters, elapsed time, and fittest individual of the previous one.
    ///
    /// On success, the generation counter is incremented, and the stagnation counter is reset
    /// if the new population is fitter than the
    /// [fittest individual so far](RunState::fittest_so_far), or incremented otherwise.
    ///
    /// # Errors
    /// Returns the error of `replace`, such as the [`EmptyPopulation`] of
    /// [`Population::advance`]. In that case, the counters, the elapsed time, and the fittest
    /// individual so far are left unchanged.
    pub fn advance<F, E>(&mut self, replace: F) -> Result<(), E>
    where
        F: FnOnce(&mut Population<I>) -> Result<(), E>,
    {
        replace(&mut self.population)?;
        self.generation += 1;
        let fittest = self.population.fittest();
        if self
            .population
            .objective()
            .is_fitter(fittest.score(), self.fittest_so_far.score())
        {
            self.fittest_so_far = fittest.clone();
            self.stagnation = 0;
        } else {
            self.stagnation += 1;
        }
        self.elapsed = self.current_elapsed();
        Ok(())
    }

    /// Returns the population of the current generation.
    #[inline]
    pub fn population(&self) -> &Population<I> {
        &self.population
    }

    /// Returns the generation number of the current population, starting at zero for the
    /// initial population and increasing with each [advance](RunState::advance).
    #[inline]
    pub fn generation(&self) -> usize {
        self.generation
    }

    /// Returns the number of generations since the score of the
    /// [fittest individual so far](RunState::fittest_so_far) last improved.
    #[inline]
    pub fn stagnation(&self) -> usize {
        self.stagnation
    }

    /// Returns the fittest individual of the current and every earlier generation of the run.
    /// An equally fit individual of a later generation does not replace it.
    ///
    /// The fittest individual so far may be fitter than the
    /// [fittest](Population::fittest) individual of the current population when a generation
    /// can lose the fittest individual of the one before, such as without elites.
    #[inline]
    pub fn fittest_so_far(&self) -> &I {
        &self.fittest_so_far
    }

    /// Returns the time from the start of the run until the current population was formed.
    ///
    /// The run of an [`Evolution`] starts when one of its methods is called, before it creates
    /// and evaluates the initial individuals. The time does not advance until the next
    /// generation is formed.
    #[inline]
    pub fn elapsed(&self) -> Duration {
        self.elapsed
    }

    pub(crate) fn current_elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    /// Returns the population of the current generation while consuming the state.
    #[inline]
    pub fn into_population(self) -> Population<I> {
        self.population
    }

    /// Returns the [fittest individual so far](RunState::fittest_so_far) while consuming the
    /// state.
    #[inline]
    pub fn into_fittest_so_far(self) -> I {
        self.fittest_so_far
    }
}
