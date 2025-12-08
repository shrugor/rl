import numpy as np
from collections import defaultdict

class RobotTrainer_Good:
    def __init__(self, n_actions):
        self.n_actions = n_actions
        # 这就是我们核心的那行代码！
        self.Q_table = defaultdict(lambda: np.zeros(self.n_actions))

    def get_q_value(self, state, action):
        # 无需任何检查！直接访问即可
        return self.Q_table[state][action]

# --- 使用 ---
trainer = RobotTrainer_Good(n_actions=2)

# Q表初始是空的
print(f"初始Q表: {dict(trainer.Q_table)}") # {} (为了打印方便转为普通dict)

# 第一次遇到状态 S0
q_val = trainer.get_q_value('S0', 0)
# 在访问 self.Q_table['S0'] 的瞬间，'S0'键不存在！
# defaultdict 自动调用 lambda: np.zeros(2) -> [0. 0.]
# 将 'S0': [0. 0.] 添加到字典中，然后返回 [0. 0.]
print(f"获取S0向左的Q值后: {dict(trainer.Q_table)}") # {'S0': [0. 0.]}

# 第二次遇到状态 S1
q_val = trainer.get_q_value('S1', 1)
# 同样，'S1'键不存在，自动创建并初始化
print(f"获取S1向右的Q值后: {dict(trainer.Q_table)}") # {'S0': [0. 0.], 'S1': [0. 0.]}

# 修改一个Q值
trainer.Q_table['S0'][0] = 0.5
print(f"更新S0向左的Q值后: {dict(trainer.Q_table)}") # {'S0': [0.5 0. ], 'S1': [0. 0.]}
