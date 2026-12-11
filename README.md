# ml-warehouse

[Open the live Streamlit app](https://ml-warehouse-qhsbuqm6zxilecdxbsxhex.streamlit.app/)

Cooperative multi-agent reinforcement learning on the Robotic Warehouse task `rware-tiny-2ag-v2`. Two robots share an 11 by 10 grid. They collect requested shelves, carry them to a workstation, and return the shelves to storage. The same warehouse, step budget, and held-out episodes are used for Q-learning, SARSA, REINFORCE, and PPO.

The warehouse reward is 1 when a requested shelf reaches a workstation. Extra stage rewards are used during training only. Reported scores use the warehouse reward.

Python 3.13 is the version used for these runs.

## Setup

From the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux, create the virtual environment the same way and install with `.venv/bin/python -m pip install -r requirements.txt`.

`requirements.txt` pins the packages imported by the app, the trainers, and the warehouse renderer. `rware` is pinned to commit `96fbc64` of [robotic-warehouse](https://github.com/semitable/robotic-warehouse). This repository also contains that environment under `rware/`, and a run started from this folder uses that copy.

## Run the app

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Saved results are already in `results/`, so the pages can be opened without training again.

| Page | What it shows |
| --- | --- |
| Warehouse overview | The task, the shared training setup, and the learning curves |
| Warehouse simulation | Playback of a saved policy, a clicked shelf request, or all four policies from one layout |
| Results and comparison | Held-out delivery scores for the four algorithms |
| Best Algorithm | The strongest held-out result |
| Reliability checks | Delivery balance by robot and shelf region, for the baseline and tuned checkpoints |
| Hyperparameter Tuning | Validation trials and the held-out score of the selected settings |

## Train and score

Each command is run from the project folder with the virtual environment's Python. A full training run is 100,000 environment steps on seeds 0, 1, and 2. Official checkpoints are written to `results/official`.

```powershell
.\.venv\Scripts\python.exe -m algorithms.QLEARNING.train
.\.venv\Scripts\python.exe -m algorithms.SARSA.train
.\.venv\Scripts\python.exe -m algorithms.REINFORCE.train
.\.venv\Scripts\python.exe -m algorithms.PPO.train
```

The hyperparameter search trains six settings for one algorithm, scores them on validation episodes 2000000–2000004, and then scores the winner on episodes 10000000–10000009. The final stage does not train again.

```powershell
.\.venv\Scripts\python.exe -m analysis.tune --algorithm qlearning --stage search
.\.venv\Scripts\python.exe -m analysis.tune --algorithm qlearning --stage final
```

Replace `qlearning` with `sarsa`, `reinforce`, `ppo`, or `all`.

Other checks, using the checkpoints already saved:

```powershell
.\.venv\Scripts\python.exe -m analysis.behaviour
.\.venv\Scripts\python.exe -m analysis.behaviour --source baseline
.\.venv\Scripts\python.exe -m analysis.ensemble
.\.venv\Scripts\python.exe -m analysis.bootstrap
```
