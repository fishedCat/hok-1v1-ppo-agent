import os
from pathlib import Path

# classroom_lab 根目录（含 src/ scripts/ configs/）
ROOT = Path(os.environ.get("CLASSROOM_ROOT", str(Path(__file__).resolve().parents[2])))


def _default_gamecore():
    # 向上逐级寻找仓库内/同级的 hok_env_gamecore（需要王者官方授权，不随仓库分发）。
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "hok_env_gamecore"
        if candidate.is_dir():
            return candidate
    return Path(__file__).resolve().parents[-1] / "hok_env_gamecore"


# 本地 gamecore 包（gamecore/ + replay_tool/ + version），可用环境变量覆盖。
GAMECORE = Path(os.environ.get("CLASSROOM_GAMECORE", str(_default_gamecore())))
