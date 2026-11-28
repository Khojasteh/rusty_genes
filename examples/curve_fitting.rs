// Curve fitting: using a genetic algorithm to estimate four real-valued parameters.
//
// The measurements follow a damped oscillation, `y = a * exp(-b * x) * cos(c * x + d)`, with some
// noise. Each individual is one proposed set of amplitude, decay, frequency, and phase values.
// Together these values form its genome. Its score is the root mean square error (RMSE) at the
// measured points: lower scores mean a closer fit, and zero would mean an exact fit.
//
// Each genome holds four real-valued parameters. Crossover blends the parents' values, and
// uniform perturbation moves one randomly chosen parameter a small step.
// Both keep the parameters inside the allowed bounds. A population holds several candidate fits.
//
// The diversity-guided genetic algorithm switches between crossover and mutation according to
// how spread out those fits are. Low diversity starts mutation; sufficiently high diversity
// resumes crossover. Between the thresholds it keeps its current mode. Its binary tournaments
// choose the better of two random candidates as a parent.
//
// The run stops at a generation limit, at an optional time limit, or when its best score stops
// improving. The parameters that generated the data are a reference, not a known optimum: noise
// can make another fit have a smaller error on these measurements. Run it with:
//
//     cargo run --release --example curve_fitting
//
// Try a larger dataset once you have followed the default run:
//
//     cargo run --release --example curve_fitting -- --points 10000 --population 500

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
    ops::RangeInclusive,
};

/// The number of parameters of the curve: its amplitude, decay, frequency, and phase.
const PARAMETER_COUNT: usize = 4;

/// The names of the parameters, for the output.
const PARAMETER_NAMES: [&str; PARAMETER_COUNT] = ["Amplitude", "Decay", "Frequency", "Phase"];

/// The parameters that generate the measurements, which the fitted parameters are compared with.
const TRUE_PARAMETERS: [f64; PARAMETER_COUNT] = [3.0, 0.3, 2.0, 0.5];

/// Builds noisy measurements, searches for a fit, and compares it with the generating curve.
fn main() -> Result<(), EvolutionError> {
    // The values here are defaults; run the example with --help to list the options.
    let mut point_count = NonZeroUsize::new(60).unwrap();
    let Some(search) = SearchOptions::new()
        .with_population_size(100)
        .with_generations(1000)
        .with_stagnation(200)
        .parse(&mut [ProblemOption::new(
            "--points",
            "The number of measurements to fit",
            &mut point_count,
        )])
    else {
        return Ok(());
    };

    let measurements = sample_measurements(point_count.get());
    // The four intervals constrain the parameters that random creation and breeding may use.
    let bounds: ParameterRanges = [0.0..=5.0, 0.0..=1.0, 0.5..=4.0, -3.2..=3.2];
    // Mutation changes one parameter at a time, within the bounds of that parameter alone.
    let parameter_bounds = bounds
        .iter()
        .map(|range| Bounds::new(vec![range.clone()]))
        .collect::<Result<Vec<_>, _>>()?;
    let model = CurveFittingModel {
        measurements,
        bounds,
        parameter_bounds,
    };
    // Score the generating parameters as a reference; noise means their RMSE need not be zero.
    let mut generating_fit = Fit::from(TRUE_PARAMETERS);
    model.evaluate(&mut generating_fit, &mut Rng::from_seed(search.seed))?;

    // Diversity describes how spread out the candidate fits are. When they crowd together,
    // this algorithm switches to mutation to explore; once they spread out again, it resumes
    // crossover. The separate thresholds prevent a small fluctuation from switching it back.
    // Its default binary tournaments pick the better of two random candidates as a parent.
    let mut evolution = DiversityGuidedGeneticAlgorithm::new(model)
        .with_population_size(search.population_size)?
        .into_evolution()
        .with_seed(search.seed)
        .with_progress(|state| {
            let error = state.fittest_so_far().score();
            report::progress(state, "smallest error", format_args!("{error:.4}"));
        });

    // The run stops at the first limit it reaches: the number of generations, the number of
    // generations without improvement, or the time, if one is given. Time is checked between
    // generations, so a run can exceed its time limit.
    // An exact fit is not expected for noisy data, so the limits alone end the run. Stopping
    // when the best error of the entire run has not decreased for a while does not prove that
    // the best fit has been found.
    evolution.set_generation_limit(Some(search.generations));
    evolution.set_stagnation_limit(search.stagnation);
    evolution.set_time_limit(search.time);

    // Initialization uses the model's bounds, so creation and variation share one search space.
    let outcome = evolution.run_with(|model, _, rng| Ok(Fit::new_random(&model.bounds, rng)))?;

    // Report the best fit from any generation. Compare errors as well as parameters, since
    // fitting the noisy measurements does not require recovering the generating values exactly.
    let best = outcome.state().fittest_so_far();
    let mut report = Report::new().section("Best fit").row(
        "Error",
        format_args!(
            "{:.4} (generating parameters: {:.4})",
            best.score(),
            generating_fit.score()
        ),
    );
    for ((name, fitted), generating) in PARAMETER_NAMES
        .iter()
        .zip(best.parameters)
        .zip(TRUE_PARAMETERS)
    {
        report = report.row(
            name,
            format_args!("{fitted:.4} (generated with {generating})"),
        );
    }
    report.run(&outcome).print();
    Ok(())
}

/// Evaluates the curve at `x`, using amplitude `a`, decay `b`, frequency `c`, and phase `d`.
///
/// Decay reduces the amplitude as `x` increases; frequency and phase set the cosine's argument.
fn curve([a, b, c, d]: &[f64; PARAMETER_COUNT], x: f64) -> f64 {
    a * (-b * x).exp() * (c * x + d).cos()
}

/// One candidate fit, with four parameters and their cached error on the measurements.
#[derive(Debug, Clone)]
struct Fit {
    /// Amplitude, decay, frequency, and phase, in that order.
    parameters: [f64; PARAMETER_COUNT],
    /// The cached RMSE, or NaN until these parameters have been evaluated.
    error: f64,
}

impl PartialEq for Fit {
    /// Compares the parameters exactly, ignoring the cached error when finding duplicate fits.
    fn eq(&self, other: &Self) -> bool {
        self.parameters == other.parameters
    }
}

impl Hash for Fit {
    /// Hashes the same parameters equality compares, treating positive and negative zero alike.
    fn hash<H: Hasher>(&self, state: &mut H) {
        hash_f64_slice(&self.parameters, state);
    }
}

impl From<[f64; PARAMETER_COUNT]> for Fit {
    /// Wraps parameters with an invalid score; the engine evaluates them before admission.
    fn from(parameters: [f64; PARAMETER_COUNT]) -> Self {
        Self {
            parameters,
            error: f64::NAN,
        }
    }
}

impl Individual for Fit {
    /// Returns the cached RMSE, in the same units as the measured `y` values.
    fn score(&self) -> f64 {
        self.error
    }
}

/// Allowed intervals for amplitude, decay, frequency, and phase, in genome order.
type ParameterRanges = [RangeInclusive<f64>; PARAMETER_COUNT];

/// Interpolates across `range` using a uniformly sampled fraction in `[0, 1)`.
fn random_in(range: &RangeInclusive<f64>, rng: &mut Rng) -> f64 {
    range.start() + rng.random_f64() * (range.end() - range.start())
}

impl RandomIndividual<ParameterRanges> for Fit {
    /// Creates a starting fit by drawing each parameter independently within its interval.
    fn new_random(bounds: &ParameterRanges, rng: &mut Rng) -> Self {
        Self::from(std::array::from_fn(|i| random_in(&bounds[i], rng)))
    }
}

/// The measurements, search bounds, and rules for breeding and scoring candidate fits.
struct CurveFittingModel {
    /// The measured points, as `(x, y)` pairs.
    measurements: Vec<(f64, f64)>,
    /// The allowed search space, also used to normalize the population's diversity.
    bounds: ParameterRanges,
    /// The interval of each parameter, as the bounds of a genome of that parameter alone.
    parameter_bounds: Vec<Bounds>,
}

impl EvolutionModel for CurveFittingModel {
    /// This model breeds and scores real-valued parameter sets.
    type Individual = Fit;

    /// Makes a smaller fitting error a better score without changing the error's sign.
    fn objective(&self) -> Objective {
        Objective::Minimize
    }

    /// Picks each parameter uniformly from the range between the parents' values, extended by
    /// half its width on both sides, and limited to the parameter's bounds.
    fn crossover(&self, parent1: &Fit, parent2: &Fit, rng: &mut Rng) -> Fit {
        Fit::from(std::array::from_fn(|i| {
            let (a, b) = (parent1.parameters[i], parent2.parameters[i]);
            // Allow values just outside the parents' interval to explore nearby alternatives.
            let extension = 0.5 * (a - b).abs();
            let blend = a.min(b) - extension..=a.max(b) + extension;
            let range = &self.bounds[i];
            // Clamping keeps that exploration inside the problem's search space.
            random_in(&blend, rng).clamp(*range.start(), *range.end())
        }))
    }

    /// Moves one randomly chosen parameter by up to a tenth of its range, within its bounds.
    fn mutate(&self, fit: &mut Fit, rng: &mut Rng) {
        // Apply the operator to one dimension so each call selects exactly one parameter.
        let i = rng.random_range(0..PARAMETER_COUNT);
        uniform_perturbation_mutation(
            &mut fit.parameters[i..=i],
            &self.parameter_bounds[i],
            1.0,
            0.1,
            rng,
        );
        // The cached error belongs to the old parameters and must be recomputed.
        fit.error = f64::NAN;
    }

    /// Caches the RMSE of the curve at every measured point; the algorithm minimizes it.
    fn evaluate(&self, fit: &mut Fit, _: &mut Rng) -> Result<(), EvolutionError> {
        // Squaring penalizes large deviations and prevents positive and negative ones canceling.
        let squared_error = self
            .measurements
            .iter()
            .map(|&(x, y)| (curve(&fit.parameters, x) - y).powi(2))
            .sum::<f64>();
        // Averaging and taking the square root returns the error to the measured y units.
        fit.error = (squared_error / self.measurements.len() as f64).sqrt();
        Ok(())
    }
}

impl DiversityModel for CurveFittingModel {
    /// Measures how far the parameter sets lie from their average, relative to the search space.
    fn diversity(&self, population: &Population<Fit>) -> f64 {
        // The diagonal combines the widths of the four parameter intervals into one length.
        let diagonal = self
            .bounds
            .iter()
            .map(|range| (range.end() - range.start()).powi(2))
            .sum::<f64>()
            .sqrt();
        // Each fit is a point in four dimensions. A tight cluster has low diversity, which
        // tells the algorithm to switch to mutation when it crosses the low threshold.
        distance_to_average_point(population.iter().map(|fit| fit.parameters), diagonal)
    }
}

/// Samples the generating curve at evenly spaced points and adds uniform noise in [-0.2, 0.2).
/// A separate fixed seed keeps the data unchanged when the search's --seed changes.
fn sample_measurements(point_count: usize) -> Vec<(f64, f64)> {
    let mut rng = Rng::from_seed(7);
    (0..point_count)
        .map(|i| {
            let x = 10.0 * i as f64 / point_count as f64;
            let noise = 0.4 * rng.random_f64() - 0.2;
            (x, curve(&TRUE_PARAMETERS, x) + noise)
        })
        .collect()
}
