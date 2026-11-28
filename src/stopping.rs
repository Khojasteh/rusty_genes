use super::*;
use std::{fmt, ops::ControlFlow, time::Duration};

/// Why a run of an [`Evolution`] stopped.
///
/// The run stops with [`GoalReached`](StopReason::GoalReached) when it reaches the model's
/// [goal](EvolutionModel::goal_score), and otherwise with the reason its progress callback
/// gives, or with the reason of the limit it reaches, such as
/// [`GenerationLimit`](StopReason::GenerationLimit).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum StopReason {
    /// The fittest individual so far reached the model's
    /// [goal score](EvolutionModel::goal_score).
    GoalReached,

    /// The run reached its limit on the number of generations.
    GenerationLimit,

    /// The run reached its limit on the number of generations without improvement.
    StagnationLimit,

    /// The run reached its time limit.
    TimeLimit,

    /// The run was interrupted, such as by its user.
    Interrupted,

    /// Another reason, described by the progress callback that stopped the run.
    Custom(String),
}

impl fmt::Display for StopReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GoalReached => f.write_str("goal reached"),
            Self::GenerationLimit => f.write_str("generation limit reached"),
            Self::StagnationLimit => f.write_str("stagnation limit reached"),
            Self::TimeLimit => f.write_str("time limit reached"),
            Self::Interrupted => f.write_str("interrupted"),
            Self::Custom(reason) => f.write_str(reason),
        }
    }
}

/// Limits on a run, which stop it as soon as one of them is reached.
///
/// A limit that is not set does not stop the run. An [`Evolution`] keeps the limits set by its
/// `with_` methods, such as [`Evolution::with_generation_limit`], and checks them with
/// [`check`](Limits::check). A custom runner that advances a [`RunState`] itself can check
/// limits in the same way.
///
/// # Example
/// ```
/// # mod one_max { include!("../examples/one_max.rs"); }
/// # use one_max::*;
/// use rusty_genes::*;
/// use std::ops::ControlFlow;
///
/// let mut individual = OneMax::from(vec![true]);
/// OneMaxEvolutionModel.evaluate(&mut individual, &mut Rng::from_seed(0))?;
/// // The state of a run that has not bred a generation yet.
/// let state = RunState::new(Population::new(vec![individual])?);
///
/// let limits = Limits::new().generations(10).stagnation(0);
/// assert_eq!(limits.check(&state), ControlFlow::Break(StopReason::StagnationLimit));
/// assert_eq!(Limits::new().generations(10).check(&state), ControlFlow::Continue(()));
/// # Ok::<(), EvolutionError>(())
/// ```
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub(crate) generations: Option<usize>,
    pub(crate) stagnation: Option<usize>,
    pub(crate) time: Option<Duration>,
}

impl Limits {
    /// Creates limits of which none is set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Stops the run at generation `count`, so that at most `count` generations are bred after
    /// the initial population.
    pub fn generations(mut self, count: usize) -> Self {
        self.generations = Some(count);
        self
    }

    /// Stops the run once `count` generations have passed without improving the
    /// [fittest individual so far](RunState::fittest_so_far).
    pub fn stagnation(mut self, count: usize) -> Self {
        self.stagnation = Some(count);
        self
    }

    /// Stops the run when [`check`](Self::check) observes at least `duration` since it started.
    ///
    /// [`Evolution`] checks time between generations, so the run can exceed this duration.
    /// The number of generations that fit in the budget depends on runtime performance.
    pub fn time(mut self, duration: Duration) -> Self {
        self.time = Some(duration);
        self
    }

    /// Returns [`ControlFlow::Break`] with the reason of the limit that `state` reaches, or
    /// [`ControlFlow::Continue`] if it reaches none.
    ///
    /// The time limit uses the current time since the run started. [`RunState::elapsed`] gives
    /// the time recorded when the current population was formed.
    ///
    /// When `state` reaches several limits, the generation limit is reported before the
    /// stagnation limit, and that before the time limit.
    #[inline]
    pub fn check<I: Individual>(&self, state: &RunState<I>) -> ControlFlow<StopReason> {
        if self
            .generations
            .is_some_and(|count| state.generation() >= count)
        {
            ControlFlow::Break(StopReason::GenerationLimit)
        } else if self
            .stagnation
            .is_some_and(|count| state.stagnation() >= count)
        {
            ControlFlow::Break(StopReason::StagnationLimit)
        } else if self
            .time
            .is_some_and(|duration| state.current_elapsed() >= duration)
        {
            ControlFlow::Break(StopReason::TimeLimit)
        } else {
            ControlFlow::Continue(())
        }
    }
}

/// What a progress callback set by [`Evolution::with_progress`] returns: `()` to let the run
/// continue, or a [`ControlFlow`] that can stop it with a [`StopReason`].
///
/// This trait is implemented only for these two types.
pub trait ProgressOutcome: sealed::ProgressOutcome {}

impl ProgressOutcome for () {}

impl ProgressOutcome for ControlFlow<StopReason> {}

mod sealed {
    use super::*;

    pub trait ProgressOutcome {
        fn into_control_flow(self) -> ControlFlow<StopReason>;
    }

    impl ProgressOutcome for () {
        fn into_control_flow(self) -> ControlFlow<StopReason> {
            ControlFlow::Continue(())
        }
    }

    impl ProgressOutcome for ControlFlow<StopReason> {
        fn into_control_flow(self) -> ControlFlow<StopReason> {
            self
        }
    }
}
