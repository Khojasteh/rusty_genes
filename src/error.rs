use std::fmt;

/// The error type for running an evolutionary algorithm, which also holds the errors of
/// configuring one, so that a caller can pass any of them on with `?`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EvolutionError {
    /// A parameter is outside of its valid domain.
    InvalidParameter(InvalidParameter),

    /// There is no valid individual to form a population from; see [`EmptyPopulation`].
    EmptyPopulation,

    /// An evaluator could not score a candidate or batch, as distinct from an infeasible genome.
    Evaluation { message: String },

    /// A caller-supplied initializer could not construct a starting candidate.
    Initialization { message: String },
}

impl EvolutionError {
    /// Describes an operational scoring failure. Invalid solutions should instead be assigned
    /// a score or validity state that excludes them from the population.
    pub fn evaluation(message: impl Into<String>) -> Self {
        Self::Evaluation {
            message: message.into(),
        }
    }

    /// Describes a failure to create a starting candidate.
    pub fn initialization(message: impl Into<String>) -> Self {
        Self::Initialization {
            message: message.into(),
        }
    }
}

impl fmt::Display for EvolutionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(error) => error.fmt(f),
            Self::EmptyPopulation => EmptyPopulation.fmt(f),
            Self::Evaluation { message } => write!(f, "evaluation failed: {message}"),
            Self::Initialization { message } => write!(f, "initialization failed: {message}"),
        }
    }
}

impl std::error::Error for EvolutionError {}

impl From<InvalidParameter> for EvolutionError {
    fn from(error: InvalidParameter) -> Self {
        Self::InvalidParameter(error)
    }
}

impl From<EmptyPopulation> for EvolutionError {
    fn from(_: EmptyPopulation) -> Self {
        Self::EmptyPopulation
    }
}

/// The error of a constructor or setter given a parameter outside its valid domain, such as a
/// probability greater than 1.0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidParameter {
    /// The name of the offending parameter.
    pub name: &'static str,
    /// The constraint the parameter violates.
    pub constraint: &'static str,
}

impl fmt::Display for InvalidParameter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid parameter `{}`: {}", self.name, self.constraint)
    }
}

impl std::error::Error for InvalidParameter {}

/// The error that no valid individual is left to form a population from.
///
/// This happens when a population is created from, or replaced by, a set of individuals in
/// which no individual is valid according to [`Individual::is_valid`](crate::Individual::is_valid).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EmptyPopulation;

impl fmt::Display for EmptyPopulation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("no valid individual to form a population")
    }
}

impl std::error::Error for EmptyPopulation {}

/// Returns an error unless `value` is a probability, i.e. a number between 0.0 and 1.0, inclusive.
pub(crate) fn check_probability(name: &'static str, value: f64) -> Result<(), InvalidParameter> {
    if (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(InvalidParameter {
            name,
            constraint: "must be between 0.0 and 1.0, inclusive",
        })
    }
}

/// Returns an error unless `value` is a ratio between 0.0 (inclusive) and 1.0 (exclusive).
pub(crate) fn check_ratio(name: &'static str, value: f64) -> Result<(), InvalidParameter> {
    if (0.0..1.0).contains(&value) {
        Ok(())
    } else {
        Err(InvalidParameter {
            name,
            constraint: "must be between 0.0 (inclusive) and 1.0 (exclusive)",
        })
    }
}

/// Returns an error unless the count `value` is at least one.
pub(crate) fn check_positive_count(
    name: &'static str,
    value: usize,
) -> Result<(), InvalidParameter> {
    if value > 0 {
        Ok(())
    } else {
        Err(InvalidParameter {
            name,
            constraint: "must be positive",
        })
    }
}

/// Returns an error unless `value` is greater than 0.0 and finite.
pub(crate) fn check_positive_finite(
    name: &'static str,
    value: f64,
) -> Result<(), InvalidParameter> {
    if value > 0.0 && value.is_finite() {
        Ok(())
    } else {
        Err(InvalidParameter {
            name,
            constraint: "must be positive and finite",
        })
    }
}

/// Returns an error unless `value` is finite.
pub(crate) fn check_finite(name: &'static str, value: f64) -> Result<(), InvalidParameter> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(InvalidParameter {
            name,
            constraint: "must be finite",
        })
    }
}
