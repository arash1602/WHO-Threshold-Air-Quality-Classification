# Running the regression experiment for the IEEE Access resubmission (Windows)

This trains the paper's selected GRU, TCN and FUSION models a second time, as regressors of the
24-hour reference concentrations. Reviewer 1 asked
for this comparison. It does **not** repeat the hyperparameter search.

Run it in the same folder as the seed runs (`code_for_seed_run\code`): the dataset is already
downloaded and parsed there. These three files are already in that folder.

## 1. Open the environment

Open **Command Prompt** in the code folder. If you made a `.venv` for the seed runs, run
`.venv\Scripts\activate`; otherwise use the Python you used then (or repeat steps 1-2 of
`RUN_SEEDS.md`).

## 2. Run, in this order

```
python regress_refit.py --smoke
```
A short test (a few minutes, mostly loading the data). It ends with "Smoke test passed".

```
python regress_refit.py
```
The full run: 162 trainings. With a GPU, expect about 2-4 hours; without one, overnight. It
saves after every model, so if the PC restarts, run the same command again and it continues.

## 3. Send back

Zip the `regress_results` folder and send it. (The gradient-boosted-tree regressor baseline
needs no GPU and has already been run separately, so `extra_baselines.py` need not be run.)
