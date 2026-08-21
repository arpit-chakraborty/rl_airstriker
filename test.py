import time
import stable_retro
import gymnasium as gym
from gymnasium.wrappers import GrayscaleObservation, ResizeObservation
from stable_baselines3.common.atari_wrappers import MaxAndSkipEnv
from stable_baselines3.common.vec_env import VecFrameStack, DummyVecEnv
from stable_baselines3 import PPO

def make_env():
    env = stable_retro.make(game='Airstriker-Genesis-v0', render_mode="human")
    env = MaxAndSkipEnv(env, skip=4)
    env = ResizeObservation(env, (84, 84))
    env = GrayscaleObservation(env, keep_dim=True)
    return env

env = DummyVecEnv([make_env])
env = VecFrameStack(env, 4, channels_order='last')

model = PPO.load("./models/best_model_1000000.zip", env=env)
print("Model loaded successfully for testing.")

obs = env.reset()

fps_delay = 1.0 / 15.0 

for i in range(10000):
    action, _states = model.predict(obs, deterministic=True)
    obs, rewards, dones, info = env.step(action)
    env.render()
    
    time.sleep(fps_delay)
    
    if dones[0]:
        print(f"Episode finished after {i+1} timesteps")