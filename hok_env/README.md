# hok_env（1v1 子集）

这是 [Tencent AI Lab hok_env](https://github.com/tencent-ailab/hok_env) 的 **1v1 运行子集**，保留训练/推理实际用到的部分：

- `hok/hok1v1/`：`HoK1v1` 环境、动作/观测定义、`lib/interface.cpython-38-x86_64-linux-gnu.so`、`config.dat`、英雄配置。
- `hok/common/`：`gamecore_client`（拉起对局）、日志、camp 配置。

已移除：`hok3v3/`、`hok1v1/unit_test/`、独立 AI server（`server.py` / `server_delay.py` / `agent.py`）、其它 Python 版本的 `.so`。

安装：

```bash
pip install -e .
```

要求 Python 3.8（与 `.so` 的 ABI 一致）。Gamecore 模拟器不在此目录，需官方授权后单独获取。

License: Apache-2.0，见仓库根目录 `LICENSE`。
