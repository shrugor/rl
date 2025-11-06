import gymnasium as gym
import matplotlib.pyplot as plt
from gymnasium import envs


env_ids = list(envs.registry.keys())  # 获取所有环境ID
print(env_ids)


env = gym.make("MountainCar-v0", render_mode="rgb_array")
print("观测空间:", env.observation_space)  # 观测空间
print("动作空间:", env.action_space)  # 动作空间
print("观测范围:", env.observation_space.low, env.observation_space.high)
print("动作范围:", env.action_space.n)


observation, info = env.reset()
print("Observation:", observation)
print("Info:", info)
total_reward = 0

for _ in range(1000):

    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
    print("Action:", action, "Reward:", reward, "Terminated:", terminated, "Truncated:", truncated)
    frame = env.render()
    plt.imshow(frame)
    plt.pause(0.01)
    plt.clf()
    total_reward += reward
    
    if terminated or truncated:
        break

env.close()

print("Total reward:", total_reward)
