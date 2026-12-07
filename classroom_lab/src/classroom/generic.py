"""通用规则教师（任意英雄）：LaneRule 基线。

公孙离（199）继续使用 final_policy.GongsunliTeacher（连招/回伞），
其它英雄走这里：只做保守的补兵/清线/撤退/塔下规避，技能主要交给 PPO 学。
"""
from .rules import LaneRule


class GenericTeacher:
    def __init__(self):
        self.lane = LaneRule()
        self.last_reason = ""

    def decide(self, state, history):
        # 仍用 v4 的 History 维护意图/目标（与特征一致），动作交给通用 lane 规则。
        history.observe(state)
        action = self.lane.decide(state)
        self.last_reason = self.lane.last_reason
        return action
