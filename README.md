# MuJoCo Ant Goal Navigation

This project trains a PPO policy with Stable-Baselines3 on a custom goal-navigation task built on top of Gymnasium's `Ant-v5`.

## What is in the repo

- `goal_ant_env.py`: local goal-navigation environment wrapper and run-level environment config helpers
- `custom_policy.py`: local SB3 actor-critic MLP policy
- `train_ant.py`: training entry point, including resume support
- `run_ant_model.py`: inference / playback entry point
- `run_ant_model.ps1`: PowerShell helper for running saved models

## Setup

Create a virtual environment and install the project requirements:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Notes:

- The project was developed with Python `3.12`.
- `stable-baselines3[extra]` installs the TensorBoard and progress-bar dependencies used by the training script.
- If you want a specific CUDA-enabled PyTorch build, install that explicitly before or after `requirements.txt`.

## Train

Start a fresh training run:

```powershell
.\.venv\Scripts\python.exe train_ant.py --timesteps 1000000
```

Resume from an existing run:

```powershell
.\.venv\Scripts\python.exe train_ant.py --timesteps 5000000 --resume-model runs\my-run\models\ppo_ant_v5_final.zip
```

Each run writes its own folder under `runs/` with:

- `models/ppo_ant_v5_final.zip`
- `models/best/best_model.zip`
- `models/vecnormalize.pkl`
- `env_config.json`
- `start_tensorboard.cmd`
- `run_model.bat`

## Run a trained model

```powershell
.\.venv\Scripts\python.exe run_ant_model.py --model runs\my-run\models\ppo_ant_v5_final.zip
```

Or use the generated launcher inside the run directory:

```powershell
runs\my-run\run_model.bat
```

## Task summary

The default task is a goal-navigation version of `Ant-v5`:

- random spawn and target positions inside a bounded range
- relative target coordinates appended to the observation
- reward for getting closer to the target
- success reward on reaching the goal
- fixed per-step penalty
- optional penalties on torso angular velocity and torso vertical velocity
- healthy reward, control cost, and contact cost preserved from the base environment
