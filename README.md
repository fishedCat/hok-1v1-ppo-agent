# HoK 1v1 Agent

基于腾讯 `hok_env` SDK 的《王者荣耀》1v1 智能体。核心方法是 **规则教师 → 全量标注模仿（BC / DAgger ×2）→ 价值头校准 → PPO 微调 → 冻结推理包**，观测为 235 维具名语义特征，策略网络是 2×256 的 MLP。

> 本仓库只包含训练/推理代码与一份小预算的预训练权重。**Gamecore 模拟器需要王者荣耀官方授权，不随仓库分发**。

---

## 1. 重要说明

| 项目 | 说明 |
|---|---|
| 运行平台 | Linux / WSL2（`GameSession` 使用 `signal.SIGALRM`），Python **3.8** |
| SDK | `hok_env/` 是官方 SDK 的 1v1 子集，Apache-2.0，含 `interface.cpython-38-x86_64-linux-gnu.so` |
| 模拟器 | 需要单独获取授权的 `hok_env_gamecore/`（含 `gamecore-server` 与回放工具） |
| 运行目录 | **必须在 `classroom_lab/` 目录下启动脚本**：SDK 会读取当前目录的 `config.json`，缺失会导致模拟器启动断言失败 |
| 对手 | 所有训练/评测局中，对手都是 gamecore 内置 AI（`use_common_ai=[False, True]`） |
| 阵营 | 己方固定 camp 0；`final-training-plan.json`中的`hero_id` 可配置 |
|

---

## 2. 仓库结构

```
.
├── classroom_lab/                     # 1v1 智能体实现
│   ├── config.json                    # SDK 运行期读取（勿删）
│   ├── configs/
│   │   ├── final-training-plan.json   # 完整训练计划（5 英雄池）
│   │   ├── v4-smoke-plan.json         # 小预算链路自检
│   │   ├── default-demo.json          # 预训练包指针
│   │   └── hero_names.json            # 英雄 id → 名称（仅阅读用）
│   ├── scripts/
│   │   ├── final_pipeline.py          # 教师→BC→DAgger×2→PPO→冻结 全流程
│   │   ├── gongsunli_experiment.py    # 教师对局 / 学生评估 / DAgger 数据采集
│   │   ├── train_gongsunli.py         # 离线 BC
│   │   ├── ppo_final.py               # PPO 训练（含 BC 锚点、cohort 更新）
│   │   ├── freeze_final.py            # 冻结推理包并跑一局证明
│   │   ├── frozen_demo.py             # 冻结包入口模板（由 freeze 复制进 bundle）
│   │   └── evaluate_checkpoint.py     # 单独评测某个 checkpoint
│   ├── src/classroom/
│   │   ├── environment.py             # GameSession：拉起对局、奖励、结果/回放归档
│   │   ├── semantic_runtime.py        # 每局随机英雄池、观测打包
│   │   ├── final_policy.py            # v4：宏意图 director + 公孙离教师 + 235 维特征
│   │   ├── gongsunli.py               # 实体解析、History、v2 基础教师
│   │   ├── tactics.py                 # v3 中间层（History/特征被 v4 复用）
│   │   ├── generic.py                 # 通用教师：LaneRule 包装
│   │   ├── rules.py                   # 补兵/清线/撤退/无掩护塔规避规则
│   │   ├── policy.py                  # ActorCritic（6 个动作头）
│   │   ├── ppo.py                     # PPO 更新 + BC 锚点
│   │   ├── value_warmup.py            # 价值头校准
│   │   ├── training_state.py          # 原子 checkpoint / RNG / 续训
│   │   └── provenance.py              # 源码快照与哈希（防止改动后误续训）
│   └── pretrained/gongsunli-199/      # 冻结推理包（公孙离单英雄，1.8 MB）
├── hok_env/                           # 官方 SDK 1v1 子集（可 pip install -e）
├── reports/                           # 总结与历史诊断报告
├── requirements.txt
└── LICENSE
```

---

## 3. 快速开始

### 3.1 环境

```bash
# Python 3.8（重要：SDK 只提供 cpython-38 的 .so）
python3.8 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e hok_env
```

已验证组合：Python 3.8.20 / numpy 1.24.4 / torch 2.4.1 / CPU。
使用wsl要注意网络问题，可能会找不到本地的端口

### 3.2 准备 Gamecore（需官方授权）

把授权得到的 `hok_env_gamecore/` 放到仓库同级目录（或仓库内），然后在 Windows 侧启动服务：

```powershell
cd <你的路径>\hok_env_gamecore\gamecore
.\gamecore-server.exe server --server-address :23432 --scene-abs-save-rate 0
```

代码会按以下顺序寻找游戏核心：`CLASSROOM_GAMECORE` 环境变量 → 自下而上查找 `hok_env_gamecore/` 目录。

### 3.3 跑预训练模型

```bash
cd classroom_lab
python pretrained/gongsunli-199/frozen_demo.py --run-dir ../runs/demo-01
```

输出示例（本机实测）：

```
RESULT {"games": 1, "wins": 1, "mean_return": 34.92, "mean_steps": 2539.0}
```

`--sample` 使用采样动作，默认 argmax。`--bundle` 可显式指定其它冻结包。该包会先校验 `bundle-manifest.json` 中所有文件哈希，再加载策略。

### 3.4 跑通小流水线（4+4+4 局，512 PPO 步）

用于确认链路可用，不代表策略强度：

```bash
cd classroom_lab
python scripts/final_pipeline.py \
  --run-dir ../runs/smoke-01 \
  --config configs/v4-smoke-plan.json
```

### 3.5 完整训练

```bash
cd classroom_lab
python scripts/final_pipeline.py \
  --run-dir ../runs/full-01 \
  --config configs/final-training-plan.json
```

计划内容：24 局教师 → BC 100 epoch → DAgger 16 局 + BC 60 → DAgger 16 局 + BC 50 → 价值头 20 epoch → PPO 1,048,576 步 → 冻结 + 证明局。耗时以本机实测为准。

### 3.6 续训与改动约束

- 同一 `--run-dir` 重跑会自动跳过已完成阶段；`ppo` 阶段按已提交的 cohort 续训。
- 流水线会记录源码/配置哈希（`pipeline-identity.json`）。**改动 `src/classroom` 后无法续训旧目录**，必须换新的 `--run-dir`（有意设计，防止数据与代码不一致）。
- 冻结阶段把新 bundle 写到 `<run-dir>/frozena0/`，指针写在同目录的 `default-demo.json`；只有 `--run-dir` 位于 `classroom_lab/` 内时才会覆盖仓库的 `configs/default-demo.json`，仓库自带的预训练指针不会被本地训练改写。
- 运行新 bundle 的 demo：`python <run-dir>/frozena0/frozen_demo.py --run-dir <新的空目录>`。

---

## 4. 技术路线

### 4.1 观测与动作

- 观测：**235 维具名语义特征**（`SCHEMA = gongsunli-intent-assisted-v4`），包括补刀候选、技能/普攻冷却与可用性、金钱/等级差、目标保持槽位、4 个宏意图 one-hot、goal 位移、无掩护塔下危险等。
- 宏意图：`recover / duel / clear / push`，由规则 director 维护，带迟滞与 30 帧目标承诺；它是**公共输入**，不覆盖网络动作。
- 动作：SDK 6 维离散动作 `button(12) × move(16×16) × aim(16×16) × target(8)`，训练时按合法掩码采样。

### 4.2 教师

教师不训练，是确定性的标注函数：

- **公孙离（199）**：`final_policy.GongsunliTeacher` —— 补刀、清线、连招（1→回伞、2 换位、3 拆火）、治疗/闪现、无掩护不越塔。
- **其它英雄**：`GenericTeacher` → `rules.LaneRule` —— 只做补刀、清线、撤退、无掩护塔规避；技能基本留给 PPO 学。

### 4.3 训练流水线

1. **教师对局**：每帧保存 `(观测, 教师动作, 合法掩码, 权重)`。
2. **BC**：加权联合 NLL，整局切分验证集，按验证集保存 best。
3. **DAgger ×2**：学生执行（`teacher_mix=0`），教师对**学生走到的状态**逐帧标注，聚合重训；这两轮把分布偏移纳入了数据。
4. **Critic 校准**：冻结共享层与策略头，只训价值头若干 epoch。
5. **PPO**：`SDK 奖励 + γ·Φ(next) − Φ(current)`（终局 Φ=0），4096 样本一个 cohort、批内策略冻结、4 epoch、KL<0.01；loss 中保留 BC 锚点（系数 0.3→0.1），抑制策略漂移。
6. **冻结**：导出模型 + 源码快照 + 哈希清单，并用一局真实对局验证。

### 4.4 奖励

只使用 SDK 原始奖励 + 一项有界势差（当前意图目标的距离），不加技能/连击计数奖励。另外对“无掩护进入敌方塔”按步给 -0.02（单局最多 60 步）。

---

## 5. 实验结果

> 评测对象均为 gamecore 内置 AI；seed 固定但引擎不保证完全确定性，小样本结果只用于链路验证。

### 预训练包来源

`classroom_lab/pretrained/gongsunli-199/` 是**本项目自己训练并冻结**的产物，**不是** HoK-AI-demo 提供的权重：

- 训练实验：本项目 `experiments/v4-smoke-02/frozena0`（2026-11-26），由本仓库同一套 `final_pipeline.py` 产出；
- 配置：单英雄公孙离 199，教师 4 局 → DAgger 4+4 局 → BC 3/2/2 epoch → PPO 512 步；
- `metadata.json` 中记录 `vendor_weights_used: false`；HoK-AI-demo 仅作为方法参考，未使用其任何模型或权重。

### 5.1 早期路线：规则 planner + goal-conditioned PPO

| 阶段 | 规模 | 评估胜率 | 备注 |
|---|---|---|---|
| 首轮 | 52 局 | 10%（1/10） | 样本复用 727×，unique 4,092 块 |
| 第二轮 | 90 局 | 0%（0/18） | K/D 0.30/4.88，伤害/帧 6.27 |
| 4 小时版 | 633 局 | 1.7%（1/59） | 金币/帧 0.31，K/D 0.20/3.42，bc_cost 停在 9.09 |

诊断详见 `reports/training_report*.html` 与 `reports/gap_vs_demo_20261126.html`。

### 5.2 v4 流水线（移植 HoK-AI-demo 方法）

| 实验 | 英雄池 | 预算 | 结果 |
|---|---|---|---|
| `v4-smoke-02` | 199 | 4+4+4 局，512 PPO 步 | 教师 4/4、DAgger-2 4/4、初始/最终评估 1/1、冻结证明 1/1（return +33.0） |
| `v4-smoke-05` | 199/112/111/134/110 | 同上 | 教师 1/4、DAgger-1 0/4、DAgger-2 2/4、评估 0/1、冻结证明 0/1 |
| `v4-full-07` | 同上 | 24+16+16 局，1,048,576 PPO 步 | 教师 19/24（79.2%）、DAgger-1 9/16、DAgger-2 10/16；BC 验证 NLL 0.663/0.780/0.888；BC 初始评估 1/5；**PPO 在 261,360/1,048,576 步中断，无最终评估** |

**能下的结论**：单英雄、小预算下 v4 全链路可以产出能击败内置 AI 的策略；5 英雄池下教师质量波动明显，大预算训练未完成，尚不能给出端到端强度结论。

---

## 6. 已知问题

1. **通用教师太弱**：非 199 英雄只做补兵/清线，不用技能；5 英雄池里教师胜率在 1/4 ~ 19/24 之间波动。
2. **无英雄身份输入**：策略靠 `atk_range`、技能配置等隐式推断英雄，扩英雄后不同英雄的语义容易冲突。
3. **大预算训练未完成**：完整 PPO 只跑到约 25%，没有最终评估与冻结包。
4. **评估样本过小**：smoke 每个模式仅 1 局；完整计划初始评估也只有 5 局。
5. **内置 AI 不可监督**：`use_common_ai=True` 的阵营由引擎内部驱动，Python 侧拿不到它的动作，无法直接把它当教师（详见 `reports/SUMMARY.md`）。
6. **工程约束多**：必须在 `classroom_lab/` 下启动（`config.json`）；每局需要成功导出非空 `.abs`，否则该局不计入训练数据；引擎侧 seed 不可控。
7. **规则补丁风险**：曾尝试“被塔攻击就撤退”，同时改动了教师标签、director 意图与奖励，导致位移/战斗退化，已整体回退。

---

## 7. 回放与诊断

- 每局的结果、`.stat`、`.abs` 会归档到 `--run-dir/<阶段>/replays/`。
- 原始产物在 `hok_env_gamecore/gamecore/simulator_output/`。
- 回放查看器：`hok_env_gamecore/replay_tool/ABSTool.exe`（把 `.abs` 放进 `replay_tool/Replays/` 后打开）。
- 训练阶段日志：`--run-dir/logs/*.log`；阶段汇总：各阶段 `summary.json`；整体进度：`pipeline.json`。

---

## 8. 总结的经验
**强化学习只能增强已有表现！！！教师不会的强化学习也不会凭空生成！！！**

---

## 9. 许可与致谢

- `hok_env/` 来自 Tencent AI Lab 的 [hok_env](https://github.com/tencent-ailab/hok_env)，Apache-2.0。
- Gamecore 与游戏素材版权归腾讯所有，需官方授权后使用，不在本仓库中。
- 训练流水线的设计参考了 [HoK-AI-demo](https://github.com/Highsun/HoK-AI-demo) 的公开方法说明，代码为在本仓库内独立实现。
- 感谢D老师(deepseek-v4-flash)的大力支持
