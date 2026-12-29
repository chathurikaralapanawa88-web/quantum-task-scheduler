# Where does an AI and quantum task scheduler lose time?

A small study of a scheduler that predicts task runtimes with machine learning, then assigns tasks to two workers with QAOA, a quantum optimization algorithm. It measures how much delay comes from the **AI prediction**, the **quadratic formula** that QAOA needs, and **QAOA itself**.

## Main findings

1. **The formula caused the most delay for 6 and 8 tasks.** With its original weights it added 15 to 19% to the finish time. AI prediction added 1 to 2%, and QAOA 8 to 12%. For 4 tasks the formula and QAOA were too close to separate (difference 3.1 points, 95% interval -0.5 to 6.9).
2. **Tuning two weights almost removed the formula error**, from 15–19% to 0.2% or less on tasks not used for tuning.
3. **There was a trade-off.** The tuned formula is harder for QAOA. The average shot got worse, but the best of 10 shots improved from 15–19% to 4–6% above the best schedule.
4. **On a real quantum computer**, one 4-task circuit kept about 65% of the simulator's advantage over random choice.
5. **Classical methods are still better at this size.** Exact search always finds the best schedule in about 0.03 ms, and a simple greedy rule is within 2%. This project does not show a quantum advantage.
6. **Real runs agreed with the calculations.** With both workers running at the same time, average finish times were within 2% of the calculated ones, and the best schedule beat the original formula's choice in all 30 task sets.

![Extra finish time by source](results/figures/error_sources.png)

*Mean extra finish time over the best schedule, 30 task sets per size. Lines show 95% intervals. The three parts can interact, so they need not add up to the total.*

## How it works

```
C kernels + OpenMP  ->  measured runtimes  ->  AI runtime prediction
                                                      |
               schedule  <-  QAOA / exact / greedy  <-  quadratic formula
```

**Workers.** Worker A uses 1 CPU thread. Worker B uses 2 OpenMP threads. Each qubit stands for one task: 0 means worker A, 1 means worker B.

**Formula.** The real goal is `makespan = max(L_A, L_B)`, where `L_A` and `L_B` are the total loads. QAOA needs a quadratic formula, so it minimizes:

```
E = alpha * (L_A + L_B)^2 + (1 - alpha) * (L_A - L_B)^2
```

The original weight was `alpha = 0.5`. Tuning chose `alpha = 0.02`.

## Results

### Parallel execution

Measured speedup over 1 thread, largest input size, median of 5 runs:

| Task | 2 threads | 3 threads |
|---|---|---|
| Memory reads | 1.98x | 2.98x |
| Matrix multiplication | 1.89x | 2.96x |
| Numerical integration | 1.87x | 2.88x |
| Merge sort | 1.87x | 2.26x |

Merge sort gains least because its last merge runs on one thread.

### Runtime prediction

Tested on input sizes the model had not seen, with 8-fold cross-validation:

| Model | MAE | RMSE | R² | Median error |
|---|---|---|---|---|
| **Linear Regression** | 2.5 ms | 5.1 ms | 0.993 | 4.7% |
| Random Forest | 10.7 ms | 22.9 ms | 0.866 | 18.0% |

The simpler model won. Its features include the expected number of operations on a log scale, which already describes most of how runtime grows.

### Fixing the formula

![Original and tuned weights](results/figures/tuned_formula.png)

`alpha` was chosen on one group of tasks and tested on a different group. With the tuned formula, QAOA's best of 10 shots also beat the best of 10 random choices for 6 tasks (4.5% against 7.7%) and 8 tasks (4.0% against 7.6%). For 4 tasks there was no clear difference.

### Real quantum hardware

![Hardware result](results/figures/hardware.png)

One circuit with 4 qubits ran on IQM Garnet with 1,000 shots. The task times in this test were example values and the formula used its original weights.

| | Simulator | Garnet | Random |
|---|---|---|---|
| Average finish time | 9.56 s | 10.59 s (95% interval 10.43 to 10.76) | 12.50 s |
| Hits the formula's best answer | 17.1% | 16.9% | 6.2% |
| Hits the true best schedule | 14.8% | 7.1% | 6.2% |

The circuit had 12 two-qubit gates as written and 18 after the provider fitted it to the chip. Extra gates usually add noise. For the true best schedule, Garnet was close to random choice.

### Real execution

30 more task sets, each schedule run 5 times with both workers at the same time:

| Tasks | Observed against calculated | Original formula, extra time | Tuned formula, extra time | Greedy, extra time |
|---|---|---|---|---|
| 4 | -1.5% | 13.6% | 0.1% | 1.1% |
| 6 | -1.1% | 17.4% | 0.0% | 0.9% |
| 8 | -0.3% | 15.7% | 0.3% | 0.4% |

Extra time is measured against the schedule from exact search. Schedules chosen by QAOA were not run.

### Time of each step

Median for 8 tasks:

| Step | Time |
|---|---|
| Train the model | 5.9 ms |
| Predict runtimes | 5.0 ms |
| Exact search | 0.02 ms |
| Greedy | 0.02 ms |
| QAOA parameter search | 627 ms |
| QAOA circuit: build, transpile, simulate | 7.2 ms |

The parameter search took about 97% of this time. The 8 tasks themselves took about 255 ms to run, so on a simulator, choosing the schedule with QAOA took longer than running it.

## Limitations

- Two workers and at most 8 independent tasks. Real schedulers handle far more.
- The main experiment scored schedules by calculation from measured task times. The real runs cover 30 other task sets and leave out array setup time.
- All task sets were drawn from the same 43 measured task settings, so they share tasks and are not fully independent.
- The main QAOA experiments used an ideal simulator. The hardware result is one circuit, run once.
- The hardware interval covers shot-to-shot variation only, not changes in the machine over time.
- Runtimes came from one shared cloud machine limited to 3.6 CPUs.
- The tuned weight suits workers with 1 and 2 threads. Other workers would need new tuning.
- MPI, GPU and tasks that depend on each other were not studied.

## Run it

Needs Python 3.12 or later and `gcc` with OpenMP. No quantum account or credits are needed.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                         # tests
python verify_formulation.py   # check the maths
python first_qaoa.py           # one small QAOA example
python train_model.py          # runtime prediction
python experiment.py           # main experiment, about 3 minutes
python improve_formula.py      # tuned formula
python analyze_hardware.py     # compare the saved Garnet result
python make_figures.py         # figures
```

These use the saved measurements. To measure your own machine, run `python benchmark.py` first. The other scripts then use the newest file, so the numbers will change.

On another computer the QAOA numbers can differ slightly, because the parameter search may take a different path. In one repeat on a second machine the averages moved by about 1 point or less and the conclusions stayed the same.

`python execute.py` runs schedules for real, with both workers at the same time, and times each step of the scheduler. It needs at least 3 free CPUs.

## Files

| Path | Contents |
|---|---|
| `tasks.c`, `benchmark.py` | C and OpenMP tasks, runtime measurement |
| `train_model.py` | Runtime prediction |
| `verify_formulation.py` | Formula, QUBO and Ising conversion, QAOA circuit |
| `experiment.py`, `improve_formula.py` | Main experiment and tuned weights |
| `analyze_hardware.py` | Hardware comparison |
| `execute.py` | Real execution of schedules, time of each step |
| `results/raw` | Measured runtimes, machine details and hardware counts |
| `docs/PROJECT_SPEC.md` | Original plan. The final study differs: see Limitations |

## Related work

- [Empirical evaluation of QUBO methods for HPC workflow scheduling](https://arxiv.org/abs/2605.25350), the closest study found
- [QTIS: a QAOA-based quantum time interval scheduler](https://arxiv.org/abs/2511.15590)
- [Non-variational quantum approach to job shop scheduling](https://arxiv.org/abs/2510.26859)

This list comes from a short search, not a full literature review, so no claim of novelty is made.

## License

[MIT](LICENSE)

## Acknowledgements

Quantum hardware access was provided through qBraid. Code and text were developed with help from Claude, an AI assistant.
