# 🧬 Molecular RL Agent

**AReaL 强化学习练手项目：靶向分子生成智能体**

基于 AReaL 框架实现 Agentic RL 训练，用于靶向分子生成、性质筛选和逆合成规划。

## 🎯 项目目标

- 掌握 AReaL 框架接入方法
- 实现 Agentic RL 训练流程
- 完成靶向分子生成任务

## 📁 项目结构

```
molecular-rl-agent/
├── README.md
├── requirements.txt
├── config.yaml              # AReaL 配置文件
├── agent/
│   └── molecular_agent.py  # 分子智能体核心
├── configs/
│   └── reward_config.py    # 奖励函数配置
├── examples/
│   └── openclaw接入.py     # OpenClaw 接入示例
└── scripts/
    └── train.sh            # 训练脚本
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动 AReaL 训练服务

```bash
uv run python3 examples/openclaw/train.py --config examples/openclaw/config.yaml
```

### 3. 配置你的 Agent

修改 `agent/molecular_agent.py` 中的配置，指向 AReaL 网关地址。

## 📚 学习路线

| 周次 | 内容 | 里程碑 |
|------|------|--------|
| 1 | AReaL 基础 + OpenClaw 示例 | 跑通示例 |
| 2 | 接入分子 Agent | Agent 连通 |
| 3 | 设计奖励函数 | 有奖励反馈 |
| 4 | 端到端训练 | 训练收敛 |

## 🔗 参考资源

- [AReaL GitHub](https://github.com/inclusionAI/AReaL)
- [AReaL 论文](https://arxiv.org/abs/2505.24298)
- [OpenClaw 文档](https://openclaw.ai)
- [AReaL OpenClaw 示例](https://github.com/inclusionAI/AReaL/tree/main/examples/openclaw)

## 📝 License

MIT

---

**开始你的 RL 之旅！** 🎉