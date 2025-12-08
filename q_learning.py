import numpy as np
import math
from collections import defaultdict
import gymnasium as gym
import turtle
import matplotlib.pyplot as plt


'''algorithm'''
class Qlearning:
    def __init__(self, n_states, n_actions, cfg):
        self.n_actions = n_actions
        self.lr = cfg.lr
        self.gamma = cfg.gamma
        self.epsilon = cfg.epsilon_start
        self.sample_count = 0
        self.epsilon_start = cfg.epsilon_start
        self.epsilon_end = cfg.epsilon_end
        self.epsilon_decay = cfg.epsilon_decay
        self.Q_table = defaultdict(lambda: np.zeros(n_actions))

    def sample_action(self, state):
        '''采样动作，训练时用'''
        self.sample_count += 1
        self.epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * math.exp(-1. * self.sample_count / self.epsilon_decay)
        if np.random.uniform(0, 1) > self.epsilon:
            action = np.argmax(self.Q_table[str(state)])
        else:
            action = np.random.choice(self.n_actions)
        return action
    
    def predict_action(self, state):
        '''预测动作，测试时用'''
        return np.argmax(self.Q_table[str(state)])
    
    def update(self, state, action, reward, next_state, terminated):
        Q_predict = self.Q_table[str(state)][action]
        if terminated:
            Q_target = reward
        else:
            Q_target = reward + self.gamma * np.max(self.Q_table[str(next_state)])
        self.Q_table[str(state)][action] += self.lr * (Q_target - Q_predict)

    
'''training'''
def train(cfg, env, agent):
    rewards = []
    for i_ep in range(cfg.train_eps):
        ep_reward = 0
        state = env.reset(seed = cfg.seed)
        while True:
            action = agent.sample_action(state)
            next_state, reward, terminated, _, _ = env.step(action)
            agent.update(state, action, reward, next_state, terminated)
            state = next_state
            ep_reward += reward
            if terminated:
                break
        rewards.append(ep_reward)
        if i_ep % cfg.train_print_freq == 0:
            print('Episode: {}, Reward: {:.2f}, Epsilon: {:.2f}'.format(i_ep, ep_reward, agent.epsilon))
    return {'rewards': rewards}


'''testing'''
def test(cfg, env, agent):
    rewards = []
    for i_ep in range(cfg.test_eps):
        ep_reward = 0
        state = env.reset(seed = cfg.seed)
        while True:
            action = agent.predict_action(state)
            next_state, reward, terminated, _, _ = env.step(action)
            state = next_state
            ep_reward += reward
            if terminated:
                break
        rewards.append(ep_reward)
        print('Episode: {}, Reward: {:.2f}'.format(i_ep, ep_reward))
    return {'rewards': rewards}


'''env'''
class CliffWalkingWapper(gym.Wrapper):
    def __init__(self, env):
        gym.Wrapper.__init__(self, env)
        self.t = None
        self.unit = 50
        self.max_x = 12
        self.max_y = 4

    def draw_x_line(self, y, x0, x1, color='gray'):
        assert x1 > x0
        self.t.color(color)
        self.t.setheading(0)
        self.t.up()
        self.t.goto(x0, y)
        self.t.down()
        self.t.forward(x1 - x0)

    def draw_y_line(self, x, y0, y1, color='gray'):
        assert y1 > y0
        self.t.color(color)
        self.t.setheading(90)
        self.t.up()
        self.t.goto(x, y0)
        self.t.down()
        self.t.forward(y1 - y0)

    def draw_box(self, x, y, fillcolor='', line_color='gray'):
        self.t.up()
        self.t.goto(x * self.unit, y * self.unit)
        self.t.color(line_color)
        self.t.fillcolor(fillcolor)
        self.t.setheading(90)
        self.t.down()
        self.t.begin_fill()
        for i in range(4):
            self.t.forward(self.unit)
            self.t.right(90)
        self.t.end_fill()

    def move_player(self, x, y):
        self.t.up()
        self.t.setheading(90)
        self.t.fillcolor('red')
        self.t.goto((x + 0.5) * self.unit, (y + 0.5) * self.unit)

    def render(self):
        if self.t == None:
            self.t = turtle.Turtle()
            self.wn = turtle.Screen()
            self.wn.setup(self.unit * self.max_x + 100,
                          self.unit * self.max_y + 100)
            self.wn.setworldcoordinates(0, 0, self.unit * self.max_x,
                                        self.unit * self.max_y)
            self.t.shape('circle')
            self.t.width(2)
            self.t.speed(0)
            self.t.color('gray')
            for _ in range(2):
                self.t.forward(self.max_x * self.unit)
                self.t.left(90)
                self.t.forward(self.max_y * self.unit)
                self.t.left(90)
            for i in range(1, self.max_y):
                self.draw_x_line(
                    y=i * self.unit, x0=0, x1=self.max_x * self.unit)
            for i in range(1, self.max_x):
                self.draw_y_line(
                    x=i * self.unit, y0=0, y1=self.max_y * self.unit)

            for i in range(1, self.max_x - 1):
                self.draw_box(i, 0, 'black')
            self.draw_box(self.max_x - 1, 0, 'yellow')
            self.t.shape('turtle')

        x_pos = self.s % self.max_x
        y_pos = self.max_y - 1 - int(self.s / self.max_x)
        self.move_player(x_pos, y_pos)

class Config:
    def __init__(self):
        self.env_name = 'CliffWalking-v1'
        self.algo_name = 'Qlearning'
        self.train_eps = 400
        self.test_eps = 20
        self.max_steps = 200
        self.epsilon_start = 0.95
        self.epsilon_end = 0.01
        self.epsilon_decay = 300
        self.gamma = 0.9
        self.lr = 0.1
        self.train_print_freq = 20
        self.seed = 42

def smooth(data, weight=0.9):
    last = data[0]
    smoothed = []
    for point in data:
        smoothed_val = last * weight + (1 - weight) * point
        smoothed.append(smoothed_val)
        last = smoothed_val
    return smoothed

def plot_rewards(rewards,title="learning curve"):
    plt.figure()  # 创建一个图形实例，方便同时多画几个图
    plt.title(f"{title}")
    plt.xlim(0, len(rewards))  # 设置x轴的范围
    plt.xlabel('epsiodes')
    plt.plot(rewards, label='rewards')
    plt.plot(smooth(rewards), label='smoothed')
    plt.legend()

def env_agent_config(cfg, seed = 1):
    env = gym.make(cfg.env_name)
    env = CliffWalkingWapper(env)
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    agent = Qlearning(n_states, n_actions, cfg)
    return env, agent

if __name__ == '__main__':
    cfg = Config()
    env, agent = env_agent_config(cfg)
    res_dic = train(cfg, env, agent)
    plot_rewards(res_dic['rewards'],title=f"{cfg.env_name} {cfg.algo_name} learning curve")
    res_dic = test(cfg, env, agent)
    plot_rewards(res_dic['rewards'],title=f"{cfg.env_name} {cfg.algo_name} testing curve")
    plt.show()
