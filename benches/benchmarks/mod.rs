mod edge_cases;
mod evaluation;
mod evolution;
mod fixtures;
mod operators;
mod population;
mod primitives;
mod reproduction;
mod selection;

use criterion::Criterion;

pub(super) fn benchmark(c: &mut Criterion) {
    evaluation::benchmark(c);
    selection::benchmark_sampling_steps(c);
    population::benchmark_generation_storage(c);
    reproduction::benchmark_lifecycle(c);
    primitives::benchmark(c);
    evolution::benchmark_fixed_runs(c);
    evolution::benchmark_heterogeneous_models(c);
    edge_cases::benchmark(c);

    primitives::benchmark_statistics(c);
    operators::benchmark(c);
    selection::benchmark(c);
    population::benchmark(c);
    reproduction::benchmark(c);
    evolution::benchmark(c);
}
