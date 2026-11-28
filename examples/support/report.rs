//! Output shared by the examples.
//!
//! This module only formats what the examples print, so that every example reports its run in
//! the same layout: a progress line for generation zero and every hundredth generation after it,
//! then titled sections of labelled values. The last section, `Run`, tells how many generations
//! were bred, why the run stopped, and how long it took.

// Every example compiles its own copy of this module and may not use all of it.
#![allow(dead_code)]

use rusty_genes::{Individual, Outcome, RunState};
use std::fmt::Display;

/// The number of generations between two progress lines.
const PROGRESS_INTERVAL: usize = 100;

/// Prints `label` and `value`, which describe the best solution so far, if the state's
/// generation is zero or a multiple of the progress interval.
pub(super) fn progress<I: Individual>(state: &RunState<I>, label: &str, value: impl Display) {
    if state.generation() % PROGRESS_INTERVAL == 0 {
        println!("Generation {:4}: {label} {value}", state.generation());
    }
}

/// The result of an example: titled sections of labelled values, printed with the values of
/// every section aligned in one column.
pub(super) struct Report {
    /// The sections in printing order, each with its title and its rows of labels and values.
    sections: Vec<(String, Vec<(String, String)>)>,
}

impl Report {
    /// Creates a report without sections.
    pub(super) fn new() -> Self {
        Self {
            sections: Vec::new(),
        }
    }

    /// Starts a section with `title`; the rows that follow belong to it.
    pub(super) fn section(mut self, title: &str) -> Self {
        self.sections.push((title.to_string(), Vec::new()));
        self
    }

    /// Adds a row with `label` and `value` to the last section.
    ///
    /// # Panics
    ///
    /// Panics if the report has no section.
    pub(super) fn row(mut self, label: &str, value: impl Display) -> Self {
        let (_, rows) = self
            .sections
            .last_mut()
            .expect("a row belongs to a section");
        rows.push((label.to_string(), value.to_string()));
        self
    }

    /// Starts the `Run` section, which tells how many generations the run bred after the
    /// initial population, why it stopped, and how long it took.
    pub(super) fn run<I: Individual>(self, outcome: &Outcome<I>) -> Self {
        let state = outcome.state();
        self.section("Run")
            .row("Generations", state.generation())
            .row("Stopped", outcome.reason())
            .row(
                "Elapsed",
                format!("{:.3} seconds", state.elapsed().as_secs_f64()),
            )
    }

    /// Prints the sections, each after a blank line that separates it from the progress or from
    /// the previous section.
    pub(super) fn print(&self) {
        let width = self
            .sections
            .iter()
            .flat_map(|(_, rows)| rows)
            .map(|(label, _)| label.len())
            .max()
            .unwrap_or_default();
        for (title, rows) in &self.sections {
            println!("\n{title}");
            for (label, value) in rows {
                println!("  {label:width$}  {value}");
            }
        }
    }
}
