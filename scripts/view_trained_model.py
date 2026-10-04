import time

import mujoco.viewer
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

model = PPO.load(
    f"ppo_two_wheel_robot_seed{seed}",
    env=env,
    device="cpu",
)

obs, info = env.reset(seed=seed)

print(f"Running model trained with seed {seed}")
print("Initial distance:", info["distance_to_target"])


with mujoco.viewer.launch_passive(env.model, env.data) as viewer:

    step = 0

    while viewer.is_running():

        action, _ = model.predict(
            obs,
            deterministic=True,
        )

        obs, reward, terminated, truncated, info = env.step(action)

        viewer.sync()

        if step % 10 == 0:
            print(
                f"Step {step:03d} | "
                f"drive={action[0]:.3f} | "
                f"steering={action[1]:.3f} | "
                f"distance={info['distance_to_target']:.3f} | "
                f"reward={reward:.3f}"
            )

        time.sleep(
            env.model.opt.timestep * env.frame_skip
        )

        if terminated or truncated:
            print(
                "Episode ended | "
                f"success={terminated} | "
                f"truncated={truncated} | "
                f"distance={info['distance_to_target']:.3f}"
            )
            break

        step += 1


env.close()