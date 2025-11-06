import gymnasium as gym
import matplotlib.pyplot as plt

env = gym.make("MountainCar-v0", render_mode="rgb_array")
print("观测空间:", env.observation_space)
print("动作空间:", env.action_space)
print("观测范围:", env.observation_space.low, env.observation_space.high)
print("动作范围:", env.action_space.n)

class SimpleAgent:
    def __init__(self, env):
        pass

    def decide(self, observation):
        
        position, velocity = observation

        lb = min(-0.09 * (position + 0.25) ** 2 + 0.03, 0.3 * (position + 0.9) ** 4 - 0.008)
        ub = -0.001 * (position + 0.5) ** 2 + 0.05

        if lb < velocity < ub:
            action = 2
        else:
            action = 0
        return action
    def learn(self, *args):
        pass

agent = SimpleAgent(env)

def play(env, agent, render=False, train=False):
    episode_reward = 0
    observation, info = env.reset()
    
    fig, ax = plt.subplots()

    while True:
        terminated, truncated = False, False
        
        if render:
            frame = env.render()
            ax.imshow(frame)
            ax.set_axis_off()
            plt.pause(0.01)
            ax.clear()

        action = agent.decide(observation)
        
        next_observation, reward, terminated, truncated, info = env.step(action)
        
        episode_reward += reward
        
        if train:
            agent.learn(observation, action, reward, terminated or truncated)
            
        if terminated or truncated:
            break
            
        observation = next_observation

    if render:
        plt.close(fig)
        
    return episode_reward

episode_reward = play(env, agent, render=True)
print('回合奖励 = {}'. format(episode_reward))
