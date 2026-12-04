"""码头调度 RLHHA 的高层控制器。各求解器独立持有 Q 表与随机数生成器。"""

import math

try:
    from .indicators import hypervolume, spacing
except ImportError:
    from indicators import hypervolume, spacing


class ArchiveQL:
    """对同一次搜索的外部档案使用固定坐标，避免逐代缩放产生虚假奖励。"""

    fields = ("hv_before", "hv_after", "sp_before", "sp_after", "hv_change", "sp_improvement",
              "hv_reward", "sp_reward", "sp_comparable", "stagnation", "reward")
    # 停滞分三档（0、1~4、>=5 代），每档区分 SP 是否恶化。
    state_count = 6
    neutral = 0
    tolerance = 1e-12
    reference = (1.1, 1.1)

    def __init__(self, rng):
        self.rng = rng
        # Q 表的行是状态，列是八个低层算子；每次构造都生成独立学习状态。
        self.table = [[0.01 * rng.random() for _ in range(8)] for _ in range(self.state_count)]

    def choose(self, state, epsilon):
        # epsilon-greedy：探索分支均匀选八个动作，否则取 Q 值最大的动作。
        # 贪心动作总概率为 1-epsilon+epsilon/8，其余各为 epsilon/8。
        # 并列最大时沿用 max 的第一个索引；此处未计算状态转移概率。
        if self.rng.random() < epsilon:
            return self.rng.randrange(8)
        return max(range(8), key=self.table[state].__getitem__)

    @classmethod
    def metrics(cls, archive, cost_scale):
        # Z1 是越大越好的均衡度，Z2 是非负作业成本。成本有界化只用于内部学习。
        points = [(1.0 - item.z1, item.z2 / (cost_scale + item.z2)) for item in archive]
        return hypervolume(points, cls.reference), spacing(points)

    @staticmethod
    def cost_scale(initial_archive):
        # 用初始可行档案的最大成本确定尺度，一次搜索中不再改变；空档案或零成本取 1。
        return max((item.z2 for item in initial_archive), default=0.0) or 1.0

    @staticmethod
    def compromise(archive):
        """在最终档案中选距归一化理想点最近的真实调度；常量目标不参与距离。"""
        if not archive:
            return None
        benefit = [p.z1 for p in archive]
        cost = [p.z2 for p in archive]
        ideal_x, ideal_y = max(benefit), min(cost)
        dx, dy = ideal_x - min(benefit), max(cost) - ideal_y
        return min(range(len(archive)), key=lambda i:
                   ((ideal_x - benefit[i]) / dx if dx else 0.0)**2 +
                   ((cost[i] - ideal_y) / dy if dy else 0.0)**2)

    @classmethod
    def feedback(cls, before, after, *, stagnation=0, use_spacing=True):
        hv_old, sp_old = before
        hv, sp = after

        dh = hv - hv_old
        comparable = use_spacing and sp_old is not None and sp is not None
        ds = sp_old - sp if comparable else 0.0
        dh = dh if abs(dh) > cls.tolerance else 0.0
        ds = ds if abs(ds) > cls.tolerance else 0.0
        # 用固定尺度和 tanh 区分改进幅度，同时限制单次学习信号的大小。
        hv_reward = math.tanh(dh / (0.01 * math.prod(cls.reference)))
        sp_reward = math.tanh(ds / 0.02)
        stagnation = 0 if dh > 0 else stagnation + 1
        bucket = 0 if stagnation == 0 else 1 if stagnation < 5 else 2
        next_state = 2 * bucket + int(ds < 0)
        reward = hv_reward + 0.2 * sp_reward
        return dict(next_state=next_state, hv_before=hv_old, hv_after=hv,
                    sp_before=sp_old, sp_after=sp, hv_change=dh, sp_improvement=ds,
                    hv_reward=hv_reward, sp_reward=sp_reward, sp_comparable=comparable,
                    stagnation=stagnation, reward=reward)

    def update(self, state, action, before, after, alpha, gamma, *, stagnation, use_spacing):
        # 模型无关的 Q-learning：从本次执行得到的 (s,a,r,s_next) 样本学习，
        # 不预先定义或估计 P(s_next|s,a)。六个状态结合停滞程度与间距变化。
        feedback = self.feedback(before, after, stagnation=stagnation, use_spacing=use_spacing)
        next_state, reward = feedback["next_state"], feedback["reward"]
        old = self.table[state][action]
        # alpha 为学习率，gamma 为折扣因子；目标为即时奖励加下一状态最大动作价值。
        # 必须更新旧状态的 Q[state,action]，而不是先把 state 改为 next_state。
        new = old + alpha * (reward + gamma * max(self.table[next_state]) - old)
        self.table[state][action] = new
        return dict(state=state, action=action, **feedback, q_before=old, q_after=new)

    @staticmethod
    def feasible(item):
        """可行性由码头调度解码器决定，不使用惩罚个体计算档案指标。"""
        return bool(item.plan.get("feasible", False)) and math.isfinite(item.z1) and math.isfinite(item.z2)

    @staticmethod
    def crowding(pool, indices):
        distances = {i: 0.0 for i in indices}
        for value in (lambda p: p.z1, lambda p: p.z2):
            ordered = sorted(indices, key=lambda i: value(pool[i]))
            span = value(pool[ordered[-1]]) - value(pool[ordered[0]])
            if span <= 0:
                continue
            distances[ordered[0]] = distances[ordered[-1]] = math.inf
            for left, i, right in zip(ordered, ordered[1:], ordered[2:]):
                distances[i] += (value(pool[right]) - value(pool[left])) / span
        return distances

    @classmethod
    def survivors(cls, pool, size, archive, rng):
        """优先使用非支配解；容量不足才逐层补齐，拥挤距离维持解集分散性。"""
        remaining, selected = list(range(len(pool))), []
        while remaining and len(selected) < size:
            front = {id(p) for p in archive([pool[i] for i in remaining])}
            indices = [i for i in remaining if id(pool[i]) in front] or list(remaining)
            diversity = cls.crowding(pool, indices)
            chosen = sorted(indices, key=lambda i: -diversity[i])[:size-len(selected)]
            selected.extend(pool[i] for i in chosen)
            chosen = set(chosen)
            remaining = [i for i in remaining if i not in chosen]
        if len(selected) < size:
            selected += rng.choices(selected, k=size-len(selected))
        return selected
