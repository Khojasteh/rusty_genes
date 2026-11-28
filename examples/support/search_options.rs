//! Command-line options shared by the examples.
//!
//! This module only turns the command line into settings, so that each example can concentrate
//! on RustyGenes. Every example accepts the same search options, `--population`, `--generations`,
//! `--stagnation`, `--time`, and `--seed`, plus the problem options it declares, such as the size
//! of its problem. `--help` lists them with their defaults.

// Every example compiles its own copy of this module and may not use all of it.
#![allow(dead_code)]

use std::{fmt::Display, num::NonZeroUsize, str::FromStr, time::Duration};

/// The search settings that every example reads from the command line.
///
/// [`SearchOptions::new`] and the `with_` methods set the defaults: the values that the usage
/// shows and that [`SearchOptions::parse`] keeps for options the command line omits.
pub(super) struct SearchOptions {
    /// The number of individuals in a generation, which is never zero.
    pub(super) population_size: usize,
    /// The seed of the random number generator.
    pub(super) seed: u64,
    /// The most generations to breed after the initial population.
    pub(super) generations: usize,
    /// The most generations without improvement, if limited.
    pub(super) stagnation: Option<usize>,
    /// The most time to run, if limited.
    pub(super) time: Option<Duration>,
}

impl SearchOptions {
    /// Creates settings with a population of 100, a limit of 100 generations, no stagnation or
    /// time limit, and the seed 42.
    pub(super) fn new() -> Self {
        Self {
            population_size: 100,
            seed: 42,
            generations: 100,
            stagnation: None,
            time: None,
        }
    }

    /// Sets the default population size, which must not be zero.
    pub(super) fn with_population_size(mut self, size: usize) -> Self {
        self.population_size = size;
        self
    }

    /// Sets the default limit on the number of generations.
    pub(super) fn with_generations(mut self, count: usize) -> Self {
        self.generations = count;
        self
    }

    /// Sets the default limit on the number of generations without improvement.
    pub(super) fn with_stagnation(mut self, count: usize) -> Self {
        self.stagnation = Some(count);
        self
    }

    /// Reads the search options and `problem_options` from the command line.
    ///
    /// Returns `None` after printing the usage if the command line asks for `--help`. An unknown
    /// option, or a value that is missing or invalid, prints the error and the usage to standard
    /// error and exits the process with status 2.
    pub(super) fn parse(mut self, problem_options: &mut [ProblemOption]) -> Option<Self> {
        let usage = self.usage(problem_options);
        let mut args = std::env::args().skip(1);
        while let Some(option) = args.next() {
            match option.as_str() {
                "--help" => {
                    println!("{usage}");
                    return None;
                }
                "--population" => {
                    self.population_size =
                        option_value::<NonZeroUsize>(&option, args.next(), &usage).get()
                }
                "--generations" => self.generations = option_value(&option, args.next(), &usage),
                "--stagnation" => {
                    self.stagnation = Some(option_value(&option, args.next(), &usage))
                }
                "--time" => self.time = Some(seconds_value(&option, args.next(), &usage)),
                "--seed" => self.seed = option_value(&option, args.next(), &usage),
                _ => {
                    let Some(problem_option) = problem_options
                        .iter_mut()
                        .find(|problem_option| problem_option.flag == option)
                    else {
                        exit_with_usage(&format!("unknown option {option}"), &usage)
                    };
                    let is_valid = args
                        .next()
                        .is_some_and(|value| (problem_option.set)(&value));
                    if !is_valid {
                        exit_with_usage(&format!("{option} needs a valid value"), &usage);
                    }
                }
            }
        }
        Some(self)
    }

    /// Lists the problem options and then the search options, each with its default.
    fn usage(&self, problem_options: &[ProblemOption]) -> String {
        let no_limit = || "no limit".to_string();
        let mut entries = problem_options
            .iter()
            .map(|option| {
                let syntax = format!("{} <N>", option.flag);
                (syntax, option.description, option.default.clone())
            })
            .collect::<Vec<_>>();
        entries.extend([
            (
                "--population <N>".to_string(),
                "The number of individuals in a generation",
                self.population_size.to_string(),
            ),
            (
                "--generations <N>".to_string(),
                "The most generations to run",
                self.generations.to_string(),
            ),
            (
                "--stagnation <N>".to_string(),
                "The most generations without improvement",
                self.stagnation
                    .map_or_else(no_limit, |count| count.to_string()),
            ),
            (
                "--time <SECONDS>".to_string(),
                "The most seconds to run, making the result machine-dependent",
                self.time
                    .map_or_else(no_limit, |time| time.as_secs_f64().to_string()),
            ),
            (
                "--seed <N>".to_string(),
                "The seed of the random number generator",
                self.seed.to_string(),
            ),
        ]);

        let width = entries.iter().map(|(syntax, ..)| syntax.len()).max();
        let width = width.unwrap_or_default().max("--help".len());
        let mut usage = String::from("Options:");
        for (syntax, description, default) in entries {
            usage += &format!("\n  {syntax:width$}  {description} [default: {default}]");
        }
        usage += &format!("\n  {:width$}  Show this help", "--help");
        usage
    }
}

/// A problem-specific option, such as the size of the problem, which sets a variable of the
/// example.
pub(super) struct ProblemOption<'a> {
    /// The option's name on the command line, such as `--jobs`.
    flag: &'a str,
    /// What the value means, for the usage.
    description: &'a str,
    /// The variable's value before parsing, for the usage.
    default: String,
    /// Parses a value into the variable, returning whether the value was valid.
    set: Box<dyn FnMut(&str) -> bool + 'a>,
}

impl<'a> ProblemOption<'a> {
    /// Declares the option `flag`, which takes a number and stores it in `variable`.
    ///
    /// The variable's current value is the default. The usage describes the option with
    /// `description`.
    pub(super) fn new<T: FromStr + Display>(
        flag: &'a str,
        description: &'a str,
        variable: &'a mut T,
    ) -> Self {
        Self {
            flag,
            description,
            default: variable.to_string(),
            set: Box::new(|text| text.parse().map(|value| *variable = value).is_ok()),
        }
    }
}

/// Parses the value of `option`, or reports an error with the usage and exits if the value is
/// missing or invalid.
fn option_value<T: FromStr>(option: &str, value: Option<String>, usage: &str) -> T {
    value
        .and_then(|value| value.parse().ok())
        .unwrap_or_else(|| exit_with_usage(&format!("{option} needs a valid value"), usage))
}

/// Parses a number of seconds, or reports an error with the usage and exits if the value is
/// missing or is not a valid duration.
fn seconds_value(option: &str, value: Option<String>, usage: &str) -> Duration {
    Duration::try_from_secs_f64(option_value(option, value, usage)).unwrap_or_else(|_| {
        exit_with_usage(&format!("{option} needs a valid number of seconds"), usage)
    })
}

/// Reports an input error with the available options, then exits with status 2.
fn exit_with_usage(error: &str, usage: &str) -> ! {
    eprintln!("{error}\n\n{usage}");
    std::process::exit(2)
}
