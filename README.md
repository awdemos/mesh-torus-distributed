# Mesh-Torus Hybrid Distributed Training

[![Sponsor on GitHub](https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/awdemos)

A Rust workspace for distributed deep learning that combines an intra-node full-mesh network with inter-node torus routing, built on top of the [Burn](https://github.com/tracel-ai/burn) deep learning framework. It is early-stage (version 0.1.0) and ships one example, a small GPT model that runs single-process against a mock communicator.

## What it does

- **Mesh-torus hybrid topology.** A mesh-torus layout wires nodes in a torus (each node connects to a fixed number of neighbours in two dimensions), while devices inside one node use a full mesh. The framework models both and picks neighbour routes accordingly.
- **FP8 mixed precision.** FP8 means 8-bit floating point. Two formats are supported: E4M3 (4 exponent bits, 3 mantissa bits) for the forward pass and E5M2 (5 exponent bits, 2 mantissa bits) for the backward pass, with delayed scaling, dynamic or static loss scaling, and overflow detection. Loss scaling multiplies gradients by a factor so small values do not round to zero in low precision, then divides them back out.
- **Pipeline parallelism.** The model is split into stages that run on different devices. Two schedules are implemented: GPipe (run all micro-batches forward, then all backward) and 1F1B (one-forward-one-backward, which keeps fewer activations in memory). Activation checkpointing and topology-aware stage placement are included.
- **Topology-aware communication.** Nearest-neighbour exchange plus collective operations such as all-reduce (combine a value across all ranks), broadcast, and all-gather. Backends present in the tree are a mock communicator for tests, a TCP communicator, and point-to-point exchange.
- **Burn integration.** Implements Burn's `Module`, `Optimizer`, and `Autodiff` traits so FP8 tensors and pipeline stages can be used with Burn models and optimizers.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Training Orchestration                   │
│                   (mt-training crate)                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │ Distributed  │  │   Gradient   │  │   Training Step  │  │
│  │   Runtime    │  │  Accumulator │  │      Logic       │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│                   Pipeline Parallelism                       │
│                   (mt-pipeline crate)                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │   Pipeline   │  │   Pipeline   │  │   GPipe / 1F1B   │  │
│  │    Stage     │  │   Executor   │  │     Schedule     │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│                  Communication Layer                         │
│                    (mt-comm crate)                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │   Mock/TCP   │  │  Collectives │  │ Topology-Aware   │  │
│  │ Communicator │  │  (all-reduce)│  │   Exchange       │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│                      Core Primitives                         │
│                     (mt-core crate)                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │   FP8 Tensor │  │ Mesh/Torus   │  │   Loss Scaling   │  │
│  │   (E4M3/E5M2)│  │   Topology   │  │   & Quantization │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

## Workspace crates

| Crate | Contents |
|-------|----------|
| `mt-core` | Topology types (mesh-torus hybrid, torus coordinates, GPU device) and FP8 precision types (FP8 tensor, delayed scaling, loss scaler, quantization). See `crates/mt-core/src`. |
| `mt-comm` | `Communicator` trait with mock and TCP implementations, point-to-point messaging, collective operations, and topology-aware exchange. See `crates/mt-comm/src`. |
| `mt-pipeline` | Pipeline stages, GPipe and 1F1B schedules, stage placement, checkpointing, and the executor. See `crates/mt-pipeline/src`. |
| `mt-burn` | Glue between the FP8 types and Burn: FP8-aware optimizer, pipeline module wrapper, and conversions between FP8 and Burn tensors. See `crates/mt-burn/src`. |
| `mt-training` | Training configuration, gradient accumulation across micro-batches (a micro-batch is a sub-batch whose gradients are summed before one optimizer step), distributed runtime, and the training step. See `crates/mt-training/src`. |
| `gpt-1b` | Example GPT model and distributed training loop. See `examples/gpt-1b/src`. |

## Quick start

Requirements: a Rust toolchain 1.78 or newer, as pinned by `rust-version` in `Cargo.toml`. The default path is CPU with the mock communicator, so no GPU is needed to build and test. Running on a GPU additionally needs a CUDA toolkit and NVML (NVIDIA's library for querying device information) available at build and run time; the workspace depends on `burn-cuda` and `nvml-wrapper` for that.

Run the example. It trains a small GPT model on synthetic data in a single process using the mock communicator, so it exercises the framework's code paths but does not start real multi-node communication:

```sh
cargo run -p gpt-1b
```

See `examples/gpt-1b/README.md` for details on the example, and `examples/gpt-1b/src/model.rs` for the model definition.

Run the tests:

```sh
cargo test --workspace
```

Or a single crate:

```sh
cargo test -p mt-core
cargo test -p mt-comm
cargo test -p mt-pipeline
cargo test -p mt-training
cargo test -p mt-burn
cargo test -p gpt-1b
```

## Configuration

Training settings live in `TrainingConfig` in `crates/mt-training/src/config.rs`, which is serializable with serde. The fields cover batch size, micro-batch size, gradient accumulation steps, learning rate, epochs, warmup steps, the mixed-precision formats and loss-scaling policy, and the pipeline schedule with its stage count. There is no checked-in config file in the repository; consult that module for the current field names and shapes.

## Development

```sh
cargo check --workspace     # fast type check
cargo build --workspace     # full build
cargo test --workspace      # tests
cargo clippy --workspace    # lints
```

`.cargo/config.toml` at the repository root carries workspace build settings. `AGENTS.md` documents contributor and automation guidance for working in this repository.

## License

MIT OR Apache-2.0
