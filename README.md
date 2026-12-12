# anti_tdx

处理通达信（Tongdaxin）股票数据的 Python 工具项目，基于 `uv` + `pandas` + `pyarrow` 构建。

## 环境要求

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)

## 快速开始

```bash
# 同步依赖并创建虚拟环境
uv sync

# 运行命令行入口
uv run anti-tdx

# 运行测试
uv run pytest

# 代码检查与格式化
uv run ruff check .
uv run ruff format .
```

## 项目结构

```text
anti_tdx/
├── .agents/environment.json   # Antigravity 云端环境自动初始化配置
├── .github/workflows/ci.yml   # GitHub Actions CI（ruff + pytest）
├── src/anti_tdx/              # 核心源码包
├── tests/                     # 单元测试
├── pyproject.toml             # 项目与工具链统一配置
├── uv.lock                    # 依赖锁文件
├── .python-version            # Python 版本声明
├── AGENTS.md                  # AI Agent 协作约定
└── README.md
```
