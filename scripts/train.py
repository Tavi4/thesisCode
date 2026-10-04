from stable_baselines3 import PPO

from envs.two_wheel_robot_env import TwoWheelRobotEnv


seeds = {
    1: 381742,
    2: 694153,
}

choice = int(input("Choose seed [1/2]: "))

if choice not in seeds:
    raise ValueError("Choice must be 1 or 2.")

seed = seeds[choice]


env = TwoWheelRobotEnv()

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    device="cpu",
    seed=seed,
    tensorboard_log="./tensorboard/",
)

model.learn(
    total_timesteps=300_000,
    tb_log_name=f"seed_{seed}",
)

model.save(
    f"ppo_two_wheel_robot_seed{seed}"
)

env.close()

print(f"Training finished for seed {seed}.")