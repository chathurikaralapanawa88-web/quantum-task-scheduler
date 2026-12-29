# Quantum-Aware Adaptive Task Scheduler: Project Specification v2

**Working title:** *Prediction, Formula or Optimizer? Where Error Comes From in AI-Guided QAOA Task Scheduling*

**Status:** draft for the researcher's approval. **Duration:** 30 days. **Scope:** small pilot study.

## 1. Problem

A scheduler must decide which worker runs each task. This system predicts task runtimes with machine learning, then chooses an assignment with a classical optimizer or with QAOA, a quantum algorithm. The finished schedule can be poor for three separate reasons:

1. **Prediction error:** the AI model estimated the runtimes wrongly.
2. **Formula error:** the quadratic formula QAOA needs is only an approximation of finish time.
3. **Optimizer error:** QAOA did not find the best answer to the formula.

**Main research question:** which of these three adds the most to the finish time, and does that change with the number of tasks?

The project does not assume quantum is faster. Any answer to the question is a valid result.

### Supporting questions

- **RQ1:** How accurately can simple ML models predict measured task runtimes?
- **RQ2:** How does QAOA compare with exact search, a greedy method and random sampling?
- **RQ3:** When does OpenMP reduce runtime compared with sequential execution?
- **RQ4:** With the same AI predictions, does QAOA give better schedules than a classical optimizer?
- **RQ5:** How large is the total overhead of the quantum step?

## 2. Scope

| Included in v1 | Added only after v1 works | Not included |
|---|---|---|
| 4, 6 and 8 independent tasks | MPI with 2 and 4 local processes | Production-scale scheduling |
| 2 workers | 10 to 12 tasks | Deep learning |
| Sequential and OpenMP execution | GPU, if the audit finds one | Tasks that depend on each other |
| QAOA on a simulator | One small real-QPU run | Claims of quantum advantage |

## 3. Workers

Sequential, OpenMP and MPI are *ways of running code*. They share the same CPU cores, so they are not treated as separate resources. The resources are two workers with separate, fixed cores:

| Machine | Worker A | Worker B |
|---|---|---|
| 4 or more free physical cores (recommended) | 1 core, sequential | 3 cores, OpenMP |
| 2 cores (for example a small cloud instance) | 1 core, sequential | 1 core, sequential |

On a 2-core machine OpenMP is measured separately, not used inside a worker. Both workers run at the same time. Each worker runs its own tasks one after another. Pin workers to cores where the operating system allows it.

## 4. Mathematical formulation

For task *i*: `a_i` is its predicted time on worker A and `b_i` its predicted time on worker B.

One qubit per task: `z_i = 0` means worker A, `z_i = 1` means worker B.

```
L_A = sum_i a_i * (1 - z_i)
L_B = sum_i b_i * z_i
makespan = max(L_A, L_B)
```

`max` is not quadratic, so QAOA minimizes this instead:

```
E(z) = alpha * (L_A + L_B)^2  +  gamma * (L_A - L_B)^2
```

With `alpha = gamma = 0.5` this equals `L_A^2 + L_B^2`.

**What is guaranteed:** with those weights, the exact minimum of `E` has a makespan at most `sqrt(2)` times the best possible, for the runtimes given. This follows from `max <= sqrt(L_A^2 + L_B^2) <= sqrt(2) * max`. It says nothing about QAOA finding that minimum, about prediction error, or about other weights.

**No assignment penalty is needed.** Every bit string is a valid schedule because one qubit chooses between two workers.

**General form, for more than two workers.** All signs are plus:

```
E(x) = alpha*C_execution + beta*C_communication + gamma*C_imbalance + lambda*P_constraints
P_constraints = sum_i (sum_j x_ij - 1)^2
```

A minus sign before `lambda` would reward invalid schedules. In v1, `beta = 0` because tasks are independent, and `lambda = 0` because of the encoding.

**Conversion to Ising form:** substitute `z_i = (1 - Z_i) / 2`.

### Checks already run

`verify_formulation.py` was run with 20 synthetic instances per size and 2 QAOA layers. The direct formula, QUBO and Ising energies agreed for every assignment.

| Tasks | Makespan above best, caused by the formula alone (mean / max) | P(formula optimum) per shot, QAOA | Same, random guess | Random guessing finds it in 1,024 shots |
|---|---|---|---|---|
| 4 | 7.3% / 27.4% | 0.183 | 0.062 | 100.0% |
| 6 | 10.2% / 21.8% | 0.074 | 0.016 | 100.0% |
| 8 | 11.3% / 21.8% | 0.037 | 0.004 | 98.2% |

These use random synthetic times and an ideal, noise-free simulator. They are not project results. They lead to two rules:

- **Report formula error separately.** It is not small.
- **Do not report only the best of many shots.** At these sizes random guessing also finds the optimum. Report the probability per shot and the average makespan, next to random sampling with the same number of shots.

## 5. Components

| Component | Contents |
|---|---|
| Workload generator | Matrix multiplication, sorting, numerical integration and memory-heavy array tasks, in varied sizes, with fixed seeds |
| Benchmark runner | Measures each task on each worker. At least 1 warm-up and 5 timed runs. Uses the median |
| AI predictor | Linear Regression baseline and Random Forest main model |
| Optimizers | Exact search, greedy, random sampling, QAOA |
| Executor | Runs the chosen schedule and measures the real makespan |
| Evaluator | Metrics, confidence intervals and charts |

**OpenMP note:** Python has no built-in OpenMP. Write the task kernels in a small C file, compile with `-fopenmp`, and call them through `ctypes`. Set BLAS libraries to 1 thread so they do not add hidden parallelism.

**AI features:** task type, input size, estimated operation count, memory use, thread count. Keep all repeats of one task configuration in the same data split to avoid leakage. The scheduling experiments use only configurations the model never saw in training.

## 6. Experiments

**E1. Parallel execution:** sequential against OpenMP with different thread counts and task sizes.

**E2. Prediction:** Linear Regression against Random Forest. Report MAE, RMSE and R².

**E3. Main experiment.** The same tasks go through every combination:

| Runtimes given to the optimizer | Exact, true makespan | Exact, formula E | Greedy | Random sampling | QAOA, formula E |
|---|---|---|---|---|---|
| Measured | reference | yes | yes | yes | yes |
| AI-predicted | yes | yes | yes | yes | yes |

Here `M(runtimes, method)` is the makespan of the chosen schedule, calculated from **measured** task times:

```
prediction error = M(predicted, exact-true)   - M(measured, exact-true)
formula error    = M(measured,  exact-formula) - M(measured, exact-true)
optimizer error  = M(measured,  QAOA)          - M(measured, exact-formula)
```

The three can interact, so they need not add up to the total. Report the total `M(predicted, QAOA) - M(measured, exact-true)` beside them. For QAOA and random sampling, `M` is the average over shots. An optimizer error can be negative, because a non-optimal answer to the formula may have a shorter makespan.

The "AI-predicted, exact" and "AI-predicted, QAOA" cells answer RQ4. Without the classical cell, a gain from AI could be mistaken for a gain from quantum.

**E4. Real execution:** run a sample of E3 schedules and compare calculated with observed makespan.

**E5. Overhead:** separate times for prediction, circuit construction, transpilation, simulation, parameter optimization and task execution.

**Size:** at least 30 task sets per size, with paired comparisons and bootstrap 95% confidence intervals. Give every optimizer's time budget in the report. Choose `alpha`, `gamma` and QAOA layers on separate tuning sets, then freeze them.

## 7. Where to run

| Work | Place |
|---|---|
| QAOA circuits and simulator | qBraid Lab or a laptop. The code must run on both |
| OpenMP and MPI timing | A laptop or university cluster with at least 4 physical cores |
| Real QPU (optional) | qBraid, only after the researcher sees and approves the price |

Take all timings that are compared with each other on the same machine.

## 8. Repository

```
quantum-task-scheduler/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── docs/environment_audit.md
├── docs/report.md
├── kernels/tasks.c
├── src/
│   ├── workload.py
│   ├── benchmark.py
│   ├── predictor.py
│   ├── formulation.py
│   ├── qaoa.py
│   ├── classical.py
│   ├── executor.py
│   └── evaluate.py
├── tests/
├── results/raw/
├── results/figures/
└── run_all.py
```

Commit working code to a **private** repository every day. Make it public after the final review. Never commit API keys, tokens or `.env` files.

## 9. Schedule

| Days | Work | Done when |
|---|---|---|
| 1 | Environment audit, private repo, run `verify_formulation.py` | Audit saved and script passes |
| 2 | QAOA for 4 tasks. Optional QPU run after price approval | Results saved outside qBraid |
| 3 | Export every qBraid file | Project runs on the laptop |
| 4–6 | Literature review | Gap confirmed or question revised |
| 7–10 | Workloads, C kernels, sequential and OpenMP benchmarks | Measured runtime dataset |
| 11–14 | AI predictor | E2 complete |
| 15–18 | Classical optimizers, QAOA for 6 and 8 tasks | Tests pass |
| 19–22 | Main experiment and real execution | E3 to E5 complete |
| 23–25 | MPI extension, only if v1 is finished | Local MPI results |
| 26–28 | Statistics, charts, report | Report complete |
| 29–30 | Clean run from a fresh clone, final review, publish | A second machine can run it |

If time runs short, drop MPI and the QPU run first. Do not drop the main experiment or the tests.

## 10. Finished means

- [ ] Runtime dataset comes from real measurements
- [ ] Direct formula, QUBO and Ising energies agree in tests
- [ ] QAOA runs as a real quantum circuit on a simulator
- [ ] Exact, greedy and random baselines are complete
- [ ] All cells of E3 are filled
- [ ] OpenMP results include the machine details
- [ ] Tests pass and one command reproduces the calculated results
- [ ] Limitations and unfavourable results are in the report

## 11. Related work to read first

These were found through a short search and have not been read in full. They are starting points, not a complete review.

- *An Empirical Evaluation of Quantum-Inspired QUBO Methods for Heterogeneous HPC Workflow Mapping and Scheduling*: https://arxiv.org/abs/2605.25350. **The closest match. Read this first.**
- ML performance modelling for multi-cluster scheduling: https://www.osti.gov/servlets/purl/2370163
- *QTIS: A QAOA-Based Quantum Time Interval Scheduler*: https://arxiv.org/abs/2511.15590
- *A Non-Variational Quantum Approach to the Job Shop Scheduling Problem*: https://arxiv.org/abs/2510.26859
- *A Reality Check on Quantum Optimisation*: https://arxiv.org/abs/2607.13325

Do not claim the study is new until the literature review supports it.

## 12. Known limitations

- Two workers and at most 12 tasks. Classical exact search is trivial at this size.
- A simulator shows how QAOA behaves, not how fast a quantum computer is.
- Results from one machine may not apply to another.
- Local MPI processes are not a cluster.
