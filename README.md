# myrl_exp

本仓库用于 Atari 训练实验，`rsl_rl` 以 Git submodule 方式管理。

## 1. 仓库地址与子模块

顶层仓库远程（origin）：

```bash
https://github.com/APLaS-Plus/myrl_exp.git
```

子模块地址（.gitmodules）：

```bash
https://github.com/APLaS-Plus/rsl_rl.git
```

首次克隆建议：

```bash
git clone --recurse-submodules https://github.com/APLaS-Plus/myrl_exp.git
cd myrl_exp
```

若已克隆但未初始化子模块：

```bash
git submodule update --init --recursive
```

## 2. 使用 uv 管理环境（推荐）

本仓库使用顶层 `pyproject.toml` + `uv.lock` 实现可复现安装。

Windows PowerShell 示例：

```powershell
uv python pin 3.10
uv sync
```

后续严格复现（CI 或多人协作）建议：

```powershell
uv sync --frozen
```

## 3. 版本信息（当前环境基线）

当前 `.venv` 检测到的关键版本：

- Python 3.10.16
- torch 2.7.1+cu118（wheel 直链）
- gymnasium 1.2.3
- ale-py 0.11.2
- numpy 2.2.6
- tensordict 0.12.1
- GitPython 3.1.46
- tensorboard 2.20.0

说明：`onnx` 与 `onnxscript` 在项目中由 uv 解析并写入 `uv.lock`，以 lock 文件为准。

## 4. 常用命令

列出任务：

```powershell
uv run python atari/scripts/list_tasks.py
```

训练：

```powershell
uv run python atari/scripts/train.py --task pong
```

推理 / 回放：

```powershell
uv run python atari/scripts/play.py --task pong --checkpoint <model_path>
```

## 5. 子模块更新

```bash
git submodule update --remote rsl_rl
```

更新后请在顶层仓库提交子模块指针变更。
