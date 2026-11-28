# RustyGenes

**Describe a solution. Give it a score. Let evolution search for something better.**

RustyGenes is a Rust library for genetic algorithms (GAs) over job schedules, orderings,
numerical parameters, and other structured solutions.

You define how to represent, score, combine, and vary solutions. RustyGenes handles the
population, parallel breeding, and generation loop. It supports maximizing rewards and
minimizing costs or errors in their original units.

## Get started

You need Rust 1.85 or later. From a checkout of this repository, run:

```sh
cargo run --example one_max
```

OneMax evolves 100-bit strings towards all ones, and prints the best score, the number of
generations, and why the run stopped.

## Use RustyGenes in your project

Add the crate to your Cargo project with:

```sh
cargo add rusty_genes@0.4.0
```

The [API documentation][api] includes a runnable model and describes the types and hooks
used to configure a search.

## Explore the examples

| Example | Problem | Demonstrates |
| --- | --- | --- |
| [OneMax][one_max] | Maximize the number of ones in a bit string | The standard GA, a custom individual type, and a goal score |
| [Knapsack][knapsack] | Pack valuable items without exceeding capacity | Composable models, binary operators, and constraint repair |
| [Flow shop][flow_shop] | Minimize the completion time of scheduled jobs | Permutations, minimization, and adaptive breeding rates |
| [Curve fitting][curve_fitting] | Fit four parameters to noisy measurements | Real-valued genomes, custom variation, and diversity-guided search |
| [Batched sphere][batched_sphere] | Find coordinates close to the origin | Batch evaluation, real-valued mutation, and duplicate retention |

Use a release build for larger problems, for example:

```sh
cargo run --release --example flow_shop
cargo run --release --example curve_fitting
```

All examples accept command-line options for the problem and search. Pass `--help` after Cargo's
`--` separator to see the available options, for example `cargo run --example knapsack -- --help`.

## Capabilities

- A fixed-rate GA, an adaptive GA, and a diversity-guided GA; six parent-selection strategies
  and three built-in survival policies.
- Permutation-preserving crossovers, including support for repeated genes with occurrence order,
  and positional crossover for binary, real-valued, and other cloneable genes. Mutation
  operators cover permutations, bit strings, bounded real-valued vectors, and categorical genes.
- Reusable `ScoredGenome` individuals and `GenomeModel` closures, or custom implementations of the
  individual and model traits.
- Model-aware initialization, constraint repair, local improvement, and fallible scalar or
  ordered batch evaluation. Choose whether repeated genomes may occupy separate positions.
- Seeded experiments and stopping by goal, generation count, stagnation, or elapsed time.
  See the crate documentation for the conditions on reproducibility and time limits.
- Custom parent selectors, survival policies, and generation algorithms. The built-in search
  is synchronous and single-objective; models may implement their own representation and
  scoring logic.

## Developer documentation

| Where to look | What you can learn |
| --- | --- |
| [API documentation][api] | Public types, methods, and extension points. |
| [Architecture][architecture] | Component responsibilities, run lifecycle, invariants, and extension boundaries. |
| [Changelog][changelog] | Changes in this release and earlier releases. |

For a source change, run the tests and documentation checks before proposing it:

```sh
cargo test --locked --all-features
cargo fmt --check
cargo clippy --locked --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --all-features
```

Use the [GitHub issue tracker](https://github.com/Khojasteh/rusty_genes/issues) to report a
problem or propose an extension.

## License

RustyGenes is licensed under the [MIT License][license]. The API is not stable yet and may
change between releases.

[api]: https://docs.rs/rusty_genes/0.4.0/rusty_genes/
[architecture]: https://github.com/Khojasteh/rusty_genes/blob/v0.4.0/ARCHITECTURE.md
[changelog]: https://github.com/Khojasteh/rusty_genes/blob/v0.4.0/CHANGELOG.md
[license]: https://github.com/Khojasteh/rusty_genes/blob/v0.4.0/LICENSE
[one_max]: https://github.com/Khojasteh/rusty_genes/blob/v0.4.0/examples/one_max.rs
[knapsack]: https://github.com/Khojasteh/rusty_genes/blob/v0.4.0/examples/knapsack.rs
[flow_shop]: https://github.com/Khojasteh/rusty_genes/blob/v0.4.0/examples/flow_shop.rs
[curve_fitting]: https://github.com/Khojasteh/rusty_genes/blob/v0.4.0/examples/curve_fitting.rs
[batched_sphere]: https://github.com/Khojasteh/rusty_genes/blob/v0.4.0/examples/batched_sphere.rs
