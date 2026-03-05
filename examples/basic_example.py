"""
AReaL OpenClaw 接入示例

参考: https://github.com/inclusionAI/AReaL/tree/main/examples/openclaw
"""

import os
import sys
import yaml
import argparse
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent.molecular_agent import MolecularRLAgent


def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description='分子智能体 RL 训练')
    parser.add_argument(
        '--config', 
        type=str, 
        default=str(PROJECT_ROOT / 'config.yaml'),
        help='配置文件路径'
    )
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    print(f"加载配置: {config['project']} - {config['experiment']}")
    
    # 创建智能体
    agent = MolecularRLAgent(config=config.get('reward', {}))
    print("✅ 分子智能体创建成功")
    
    # 模拟 AReaL 连接（实际使用 AReaL SDK）
    # gateway_url = config['areal']['gateway_url']
    # agent.set_gateway(gateway_url)
    
    # 测试决策循环
    target = "EGFR kinase inhibitor"
    state = agent.reset(target)
    
    print(f"\n🎯 靶点: {target}")
    print("-" * 50)
    
    for step in range(5):
        # 获取动作
        action = agent.get_action(state)
        
        # 执行动作
        state, reward, done = agent.execute_action(action)
        
        # 打印结果
        print(f"Step {step + 1}: 动作={action.action_type}")
        print(f"  分子: {state.current_molecule[:30] if state.current_molecule else 'None'}...")
        print(f"  评分: activity={state.property_scores.get('activity', 0):.3f}, "
              f"synth={state.property_scores.get('synthesizability', 0):.3f}")
        print(f"  奖励: {reward:.4f}")
        
        if done:
            print(f"\n✅ 任务完成!")
            break
    
    print("-" * 50)
    print("示例运行成功！接下来接入 AReaL 进行正式训练。")
    
    print("\n📝 下一步:")
    print("  1. 启动 AReaL 训练服务")
    print("  2. 修改 config.yaml 中的 gateway_url")
    print("  3. 使用 AReaL SDK 连接训练")


if __name__ == "__main__":
    main()