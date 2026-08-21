# Retro AI: Airstriker RL Agent

This repository contains a Reinforcement Learning agent trained to play the Sega Genesis game *Airstriker* using Proximal Policy Optimization (PPO). The project leverages `stable-retro` for emulation and `stable-baselines3` for the algorithmic implementation.

## Tech Stack
* Python (>=3.13)
* Stable-Baselines3
* Stable-Retro
* Gymnasium (with OpenCV for frame resizing)

## Running the Pre-Trained Model (Inference)

You can watch the trained agent play the game locally on your machine. 

### 1. Installation
This project uses `uv` for lightning-fast dependency management. Clone the repository and add the required packages:

```bash
uv add "gymnasium[other]>=1.3.0" stable-baselines3 stable-retro

```

### 2. Execution

Ensure the pre-trained model (`best_model_1000000.zip`) is located in the `./models/` directory, then run the test script:

```bash
uv run test.py

```

There is no need to manually create or activate a virtual environment beforehand. Using the `uv run` command ensures the script automatically executes inside the correct, isolated project environment.

*Note: The script includes a frame-delay mechanism to ensure the game renders at a viewable 60 FPS (15 steps-per-second due to the 4-frame skip).*

---

## Training the Model

If you want to train the model from scratch or modify the hyperparameters, you can use the provided `train.ipynb` notebook.

Training reinforcement learning agents on raw pixel data requires significant compute. Cloud GPU environments are highly recommended.

1. Upload `train.ipynb` to Google Colab or Kaggle.
2. Enable a GPU accelerator (e.g., T4 or P100).
3. Run the first cell to install the necessary system dependencies (OpenGL libraries are required for headless environments).
4. Execute the notebook sequentially. The environment is configured to use `SubprocVecEnv` to parallelize data collection across multiple CPU cores before passing it to the GPU.
