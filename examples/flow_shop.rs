// Flow shop scheduling: using a genetic algorithm to find a good order for a set of jobs.
//
// Every job is processed by every machine, in the same order of machines, and each machine
// processes one job at a time. All machines process the jobs in the same order, which is the
// solution we search for. A job must wait if its next machine is busy. The score is the
// makespan: the time when the last machine finishes the last job. Lower is better.
//
// Each individual stores a permutation of the job IDs, so every job occurs exactly once. The
// model combines parents with order crossover and mutates an order by moving one job. Both
// operators preserve the permutation. A population explores several such orders at once.
//
// The adaptive genetic algorithm of Srinivas and Patnaik sets crossover and mutation rates
// from the parents' scores: it protects better orders and changes weaker ones more readily.
// Its default roulette-wheel selector favors orders in proportion to how much shorter they
// are than the longest order in the current population.
//
// We do not compute an exact optimum here. The run stops at a generation limit, at an optional
// time limit, or when the best score stops improving, and we compare the result with a lower
// bound that no order can beat. A gap above that bound does not tell us whether the best order
// is optimal. Run it with:
//
//     cargo run --release --example flow_shop
//
// Try a larger problem once you have followed the default run:
//
//     cargo run --release --example flow_shop -- --jobs 500 --machines 20

// Reading the command line and printing the result are not part of RustyGenes, so the examples
// share them in these modules.
#[path = "support/report.rs"]
mod report;
#[path = "support/search_options.rs"]
mod search_options;

use report::Report;
use rusty_genes::*;
use search_options::{ProblemOption, SearchOptions};
use std::{
    hash::{Hash, Hasher},
    num::NonZeroUsize,
};

/// Builds a flow shop instance, searches its job orders, and compares the best with a bound.
fn main() -> Result<(), EvolutionError> {
    // The values here are defaults; run the example with --help to list the options.
    let mut job_count = NonZeroUsize::new(20).unwrap();
    let mut machine_count = NonZeroUsize::new(5).unwrap();
    let Some(search) = SearchOptions::new()
        .with_population_size(100)
        .with_generations(1000)
        .with_stagnation(200)
        .parse(&mut [
            ProblemOption::new("--jobs", "The number of jobs to schedule", &mut job_count),
            ProblemOption::new(
                "--machines",
                "The number of machines that process every job",
                &mut machine_count,
            ),
        ])
    else {
        return Ok(());
    };

    let model = sample_problem(job_count.get(), machine_count.get());
    let lower_bound = model.lower_bound();

    // Adaptive rates protect promising orders: candidates from fitter parents are disrupted
    // less often than those from weaker parents. The model below defines what crossover and
    // mutation do to a job order; the algorithm decides how often to use them.
    // Its default survival rule compares each candidate with its fitter parent.
    let mut evolution = AdaptiveGeneticAlgorithm::new(model)
        .with_population_size(search.population_size)?
        .into_evolution()
        .with_seed(search.seed)
        .with_progress(|state| {
            let makespan = state.fittest_so_far().score();
            report::progress(
                state,
                "shortest makespan",
                format_args!("{makespan} minutes"),
            );
        });

    // The run stops at the first limit it reaches: the number of generations, the number of
    // generations without improvement, or the time, if one is given. Time is checked between
    // generations, so a run can exceed its time limit.
    // We have no known optimum to use as a goal, so the limits alone end the run. Stopping when
    // the best score of the entire run has not improved for a while does not prove optimality.
    evolution.set_generation_limit(Some(search.generations));
    evolution.set_stagnation_limit(search.stagnation);
    evolution.set_time_limit(search.time);

    // Initialization reads the job count from the same model that scores the schedules.
    let outcome = evolution
        .run_with(|model, _, rng| Ok(Schedule::new_random(&model.processing_times.len(), rng)))?;

    // Report the best order from any generation, alongside a bound rather than a known optimum.
    let best = outcome.state().fittest_so_far();
    let order = best.jobs.iter().map(usize::to_string).collect::<Vec<_>>();
    Report::new()
        .section("Best schedule")
        .row("Makespan", format!("{} minutes", best.score()))
        .row("Lower bound", format!("{lower_bound} minutes"))
        .row("Job order", order.join(", "))
        .run(&outcome)
        .print();
    Ok(())
}

/// One candidate schedule: the common job order used on every machine, with its cached score.
#[derive(Debug, Clone)]
struct Schedule {
    /// A permutation of the job IDs, in processing order.
    jobs: Vec<usize>,
    /// The completion time in minutes, or NaN until this order has been evaluated.
    makespan: f64,
}

impl PartialEq for Schedule {
    /// Compares job orders, ignoring the cached score so repeated schedules are duplicates.
    fn eq(&self, other: &Self) -> bool {
        self.jobs == other.jobs
    }
}

impl Hash for Schedule {
    /// Hashes the job order used by equality, allowing the population to find duplicates.
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.jobs.hash(state);
    }
}

impl From<Vec<usize>> for Schedule {
    /// Wraps a job order with an invalid score; the engine evaluates it before admission.
    fn from(jobs: Vec<usize>) -> Self {
        Self {
            jobs,
            makespan: f64::NAN,
        }
    }
}

impl Individual for Schedule {
    /// Returns the cached makespan in minutes; the model tells the algorithm to minimize it.
    fn score(&self) -> f64 {
        self.makespan
    }
}

impl RandomIndividual<usize> for Schedule {
    /// Creates a starting schedule by shuffling every job ID in `0..job_count` exactly once.
    fn new_random(job_count: &usize, rng: &mut Rng) -> Self {
        // Shuffling a complete list keeps every job, without introducing duplicates.
        let mut jobs = (0..*job_count).collect::<Vec<_>>();
        rng.shuffle(&mut jobs);
        jobs.into()
    }
}

/// The fixed processing times and the rules for breeding and evaluating schedules.
struct FlowShopModel {
    /// The processing time of each job on each machine, in the order of the machines.
    processing_times: Vec<Vec<f64>>,
    /// The positive number of machines, also the number of times stored for each job.
    machine_count: usize,
}

impl FlowShopModel {
    /// Returns the time at which the last machine finishes the last job when the jobs are
    /// processed in the given order.
    fn makespan(&self, jobs: &[usize]) -> f64 {
        // Track when each machine becomes free after processing the preceding jobs.
        let mut finished = vec![0.0; self.machine_count];
        for &job in jobs {
            let times = &self.processing_times[job];
            // The first machine has no earlier machine to wait for.
            finished[0] += times[0];
            for machine in 1..self.machine_count {
                // A machine starts a job when it is free and the previous machine has finished it.
                finished[machine] = finished[machine].max(finished[machine - 1]) + times[machine];
            }
        }
        // The last job's departure from the last machine completes the whole schedule.
        finished[self.machine_count - 1]
    }

    /// Returns a lower bound in minutes, for judging the quality of a candidate schedule.
    ///
    /// Every job needs its total processing time. Every machine needs its total processing time,
    /// after the shortest time any job takes on the machines before it, and before the shortest
    /// time any job takes on the machines after it. The strongest of these bounds applies to
    /// every order, but need not be attainable by any order.
    fn lower_bound(&self) -> f64 {
        // Even with no waiting, the longest job must complete all its own operations.
        let job_bound = self
            .processing_times
            .iter()
            .map(|times| times.iter().sum::<f64>())
            .fold(0.0, f64::max);
        // Each machine must process its full workload, with a possible lead-in and tail.
        let machine_bound = (0..self.machine_count)
            .map(|machine| {
                // Ignore contention to find the shortest possible time before or after this
                // machine. These can come from different jobs; that only weakens the bound.
                let shortest = |machines: std::ops::Range<usize>| {
                    self.processing_times
                        .iter()
                        .map(|times| times[machines.clone()].iter().sum::<f64>())
                        .fold(f64::INFINITY, f64::min)
                };
                let load = self
                    .processing_times
                    .iter()
                    .map(|times| times[machine])
                    .sum::<f64>();
                shortest(0..machine) + load + shortest(machine + 1..self.machine_count)
            })
            .fold(0.0, f64::max);
        job_bound.max(machine_bound)
    }
}

impl EvolutionModel for FlowShopModel {
    /// This model breeds and scores permutations of the job IDs.
    type Individual = Schedule;

    /// Treats a shorter completion time as a fitter schedule, without negating the score.
    fn objective(&self) -> Objective {
        Objective::Minimize
    }

    /// Keeps a segment of one order and fills the rest in the other parent's relative order.
    ///
    /// Order crossover keeps every job exactly once, as a valid schedule requires.
    fn crossover(&self, parent1: &Schedule, parent2: &Schedule, rng: &mut Rng) -> Schedule {
        PermutationCrossoverStrategy::Order
            .crossover(&parent1.jobs, &parent2.jobs, rng)
            .into()
    }

    /// Moves one job to another position, exploring a neighboring order without losing a job.
    fn mutate(&self, schedule: &mut Schedule, rng: &mut Rng) {
        PermutationMutationStrategy::Insertion.mutate(&mut schedule.jobs, rng);
        // The changed order needs a fresh makespan before it can compete with its parents.
        schedule.makespan = f64::NAN;
    }

    /// Simulates the machines in this job order and caches the resulting makespan.
    fn evaluate(&self, schedule: &mut Schedule, _: &mut Rng) -> Result<(), EvolutionError> {
        schedule.makespan = self.makespan(&schedule.jobs);
        Ok(())
    }
}

/// Builds synthetic processing times in whole minutes, with a separate fixed seed.
/// Changing the search's --seed changes its choices, keeping this problem instance the same.
fn sample_problem(job_count: usize, machine_count: usize) -> FlowShopModel {
    let mut rng = Rng::from_seed(7);
    let processing_times = (0..job_count)
        .map(|_| {
            (0..machine_count)
                .map(|_| rng.random_range(1..100) as f64)
                .collect()
        })
        .collect();
    FlowShopModel {
        processing_times,
        machine_count,
    }
}
