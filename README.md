# Towards utility-scale online quantum reservoir computing

Code, Data and preliminary results for the project **Towards utility-scale online quantum reservoir computing**:
a kicked-Ising reservoir laid out on native connectivity of IBM processors, read out by mid-circuit
measurement and reset of a subset of qubits at every time step, and evaluated by its
**information processing capacity (IPC)**. The reservoir is simulated with Qiskit Aer
(exact density matrix = infinite shots, plus finite-shot models), selected parameter points are
evaluated in production runs, and the best are run on the IBM Heron device `ibm_fez` with 12
and 40 qubits.

## Repository layout

```
src/                the code shared by the scripts
  topology.py         device graphs: patch of a fake IBM backend, abstract grid / heavy-hex
  circuit.py          brickwall layers, encoding bricks, reset-qubit selection, build_circuit
  simulate.py         Aer simulation: exact (infinite-shot) OLP, finite-shot models
  observables.py      Z-product features on the reset qubits
  inputs.py           uniform random input sequences
  ipc.py              information processing capacity
  evaluate.py         evaluate(a_in, J, h, b, ...): the single evaluation path
  utils.py            results/ locations, argparse groups shared by the scripts, plot style
  hw_storage.py       IBM device runs: files of a run, backend access, calibration, defects
  hw_plan.py            patches, ISA circuits, job limits, QPU-time estimate, Aer simulation
  hw_run.py             submit / fetch / budget / scale (QPU jobs)
  hw_analysis.py        features from the shot bits, readout mitigation, IPC
experiments/        production.py (simulation), hardware.py (IBM device): the data in results/
analysis/           entry points that read results and draw figures
results/            all data and figures of the project (see below)
```

## Installation

Python ≥ 3.10. Qiskit and Qiskit Aer are pinned, because transpilation and noise models
change between versions; qiskit-ibm-runtime is pinned to 0.52.1, because the device tooling uses
its server-side sampler (removed in 0.53) and its dynamical-decoupling pass manager.

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The device shots and features (`results/hardware/*/shots_*.npz`, ~330 MB, `features_*.npz`, ~28 MB)
are stored with Git LFS: run
`git lfs install` before cloning, or `git lfs pull` afterwards. Without LFS they are small pointer
files; the figures and the stored IPC results (`analysis_hw.json`) are still there, but the
features and IPC cannot be recomputed and the hardware figures (their shot-block curves are
computed from the shots) cannot be redrawn.

The commands that access the real IBM device (`experiments/hardware.py plan --backend ibm_fez`,
`submit` and `fetch`) need a `QiskitRuntimeService` account. No credentials are stored in this
repository: `QiskitRuntimeService()` loads the default account on the machine.

```python
from qiskit_ibm_runtime import QiskitRuntimeService
QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token="<API key>",
                                  instance="<CRN>", set_as_default=True)
```

Simulations (`experiments/production.py`), offline plans (`hardware.py plan --fake FakeFez`),
`submit --check`, `simulate`, `analyze` and the figures run without an account.

## Quick start

All commands are run from the repository root.

```bash
# one production task on a 6-qubit FakeFez patch (exact evaluator + 1000-shot model), ~15 s
python experiments/production.py --name test --backend FakeFez --n_qubits 6 --reset_ratio 0.375 \
    --a_in 2.63 --J 1.568 --h 0.768 --b 0.61 --T 300 --data_seeds 101 --shots 1000 \
    --max_delay 10 --max_degree 3
# -> results/production/test/part_Lcentral_B1234_D101.pkl
```

A production run evaluates one task per
(layout seed, backend seed, data seed) in sequence; `--task_id i --n_tasks n` runs only every
n-th task starting at i, to split a run over several processes.

## Workflow

| step | script | output |
|---|---|---|
| production run of one point | `experiments/production.py` | `results/production/<name>/` |
| IBM device runs | `experiments/hardware.py plan / submit / fetch / analyze / ...` | `results/hardware/<name>/` |
| figures | `analysis/*.py` | next to the data they read |

Seeds: `data_seed` sets the input sequence, `simulator_seed` the shot sampling, `backend_seed`
the GenericBackendV2 noise, random reset qubit choice and gate-angle disorder, `layout_seed` the patch
position. The same seeds give identical results.

## Results in this repository

All runs use the FakeFez noise model (simulation) or `ibm_fez` (device), data seed 101 and the
multinomial finite-shot model. The simulations and the n=12 device runs use the reservoir graph of
patch L2 (layout seed 2). In simulation it sits on the BFS qubits of that patch; on the device the
transpiler placed the same graph on other physical qubits (`--qubit_layout free`, see `layout_phys`
in `plan.json`), so the device noise of the simulation reference differs from the device run.
`S` is the number of shots per time step,
$D = \sum_\tau (\tau +1) C_1(\tau)$ the linear-memory depth.

| folder | what | made by | figures by |
|---|---|---|---|
| `results/production/fez12_opt495` | n=12, T=10000, 10 simulator seeds | `experiments/production.py` (commands below) | `analysis/plot_production.py <8 runs>`: ipc_total_delay_shots.png, ipc_vs_shots.png, device_topology.png |
| `results/production/fez12_d*`, `fez12_depth459_k8_e4` | n=12 candidates from the depth searches | as above | as above |
| `results/production/fez12_comparison` | the 8 n=12 runs side by side: total IPC over τ at S=10k and S=∞, total IPC over S | — | `analysis/plot_production.py fez12_opt495 fez12_d306_k8_e4 fez12_d289_k8_e4 fez12_d289_k7_e3 fez12_depth459_k8_e4 fez12_d459_k5_e2 fez12_d469_k3_e2 fez12_d470_k3_e2 --compare fez12_comparison`  |
| `results/hardware/fez12_L2_pilot` | ibm_fez n=12 pilot (T=25, 150) for the step time: plan, inputs, shots, run-time calibration and timing (`job_D101.json`) | `experiments/hardware.py plan/submit/fetch` | — (`hardware.py scale --name fez12_L2_pilot` prints the step-time fit and the largest T that fits the QPU budget) |
| `results/hardware/fez12_L2_main_dd` | ibm_fez n=12, #495, T=3900, S=10000 | `experiments/hardware.py` (commands below) | `analysis/plot_hardware.py fez12_L2_main_dd fez40_d289_k27 fez40_d306_k27 --sim_production fez12_L2_main_dd=fez12_opt495 --compare fez_comparison`: ipc_total_delay_shots.png, ipc_vs_shots.png (IPC of blocks of S shots, computed from the shots; S=∞ reference: the exact features of `fez12_opt495`, the matching columns for local1/dist2, at the device's T=3900 and inputs), device_topology.png |
| `results/hardware/fez40_d306_k27`, `fez40_d289_k27` | ibm_fez n=40, k=27 I/O, locality test | as above | as above (no S=∞ reference) |
| `results/hardware/fez_comparison` | the 3 device runs side by side: total IPC over τ at S=10k (device) and S=∞ (simulation at T=3900, n=12 only), total IPC over S | — | as above |

The parameter points of the production runs come from an earlier Optuna search at n = 4–10,
which is not part of this repository.

Each hardware run keeps the inputs and plan (`inputs.npz`, `plan.json`), the shots
(`shots_*.npz`), the run-time calibration and timing (`job_D101.json`), the features and IPC of
`hardware.py analyze` (`features_hw_D101.npz`, `features_hw_mit_D101.npz` readout-mitigated,
`analysis_hw.json`) and the figures; each production run keeps `part_*.pkl` (inputs are
regenerated from the seed, features `evs`, IPC) and its figures.

Commands of the stored runs:

```bash
python experiments/production.py --name fez12_opt495 --backend FakeFez --n_qubits 12 --layout_seeds 2 --reset_ratio 0.375 --a_in 2.630 --J 1.568 --h 0.768 --b 0.610 --T 10000 --data_seeds 101 --simulator_seeds 1,1001,2001,3001,4001,5001,6001,7001,8001,9001 --shots 1000,10000
# the other 7 production runs: --backend FakeFez --n_qubits 12 --layout_seeds 2 --T 10000 --data_seeds 101 --simulator_seeds 1,1001,...,9001 --shots 1000,10000,100000 and
#   fez12_d289_k7_e3     --a_in 1.2254929962466747 --J 0.7382912465810488 --h 0.405676236530804 --b 1.8924913488809896 --k 7 --n_enc 3
#   fez12_d289_k8_e4     --a_in 1.2254929962466747 --J 0.7382912465810488 --h 0.405676236530804 --b 1.8924913488809896 --k 8 --n_enc 4
#   fez12_d306_k8_e4     --a_in 2.758464019203515 --J 1.227143279151636 --h 0.22935645989414127 --b 2.0154634194748695 --k 8 --n_enc 4
#   fez12_d459_k5_e2     --a_in 0.5198811468069015 --J 1.4718693459410324 --h 3.134627810777942 --b 2.7176751203988 --k 5 --n_enc 2
#   fez12_depth459_k8_e4 --a_in 0.5198811468069015 --J 1.4718693459410324 --h 3.134627810777942 --b 2.7176751203988 --k 8 --n_enc 4
#   fez12_d469_k3_e2     --a_in 0.58312539303357 --J 1.4445421481537168 --h 0.008941692706087148 --b 0.8222609914332681 --k 3 --n_enc 2
#   fez12_d470_k3_e2     --a_in 1.006627331167178 --J 1.0244937030753656 --h 2.4099916039067804 --b 2.2131781748593236 --k 3 --n_enc 2
python experiments/hardware.py plan --name fez12_L2_pilot --backend ibm_fez --layout patches --n_qubits 12 --max_patches 1 --prefer 2 --reset_ratio 0.375 --a_in 2.630 --J 1.568 --h 0.768 --b 0.610 --data_seeds 101 --shots 10000 --opt_level 3 --T 25,150
python experiments/hardware.py plan --name fez12_L2_main_dd --backend ibm_fez --layout patches --n_qubits 12 --max_patches 1 --prefer 2 --reset_ratio 0.375 --a_in 2.630 --J 1.568 --h 0.768 --b 0.610 --data_seeds 101 --shots 10000 --opt_level 3 --T 3900 --chunk 0 --dd_local XpXm
python experiments/hardware.py plan --name fez40_d289_k27 --backend ibm_fez --layout single --n_qubits 40 --k 27 --encoding_ratio 0.667 --a_in 1.2254929962466747 --J 0.7382912465810488 --h 0.405676236530804 --b 1.8924913488809896 --T 3900 --data_seeds 101 --shots 10000 --opt_level 3 --chunk 0 --dd_local XpXm --qpu_budget 600 --reserve 50
python experiments/hardware.py plan --name fez40_d306_k27 --backend ibm_fez --layout single --n_qubits 40 --k 27 --encoding_ratio 0.667 --a_in 2.758464019203515 --J 1.227143279151636 --h 0.22935645989414127 --b 2.0154634194748695 --T 3900 --data_seeds 101 --shots 10000 --opt_level 3 --chunk 0 --dd_local XpXm --qpu_budget 381 --reserve 38
# then: hardware.py submit / fetch, and hardware.py analyze --mitigate --shot_subsets 100,1000,3000,10000 --feature_sets local2,local1,dist2 (n=12) | local1,dist1,dist2,local2 (n=40)
```
