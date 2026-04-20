# 任务计划

## 目标
按 `todo.md` 的要求，将 `agent_ppo` 从当前“82 维手工特征 + 单 MLP”改为：
- `21x21x6` 局部空间网格
- `30` 维摘要特征
- `CNN + MLP + GRU + Actor/Critic`
- 保持训练链路闭合，不引入兼容分支或双轨实现

## 步骤
- [completed] 读取 `todo.md`，确认本次落地采用正式版：6 通道 CNN 网格 + 30 维摘要 + `seq_len=8`
- [completed] 核对 `agent_ppo` 当前特征、模型、采样与训练链路，确认现状是 flat observation + 单 MLP
- [completed] 重构 `feature/preprocessor.py`，输出单帧 `grid + vec`，并在预处理阶段维护最近 8 帧历史窗口
- [completed] 重构 `conf.py`，将观测维度切换到序列化后的 `seq_len * (grid_flat + vec)` 配置
- [completed] 重构 `model.py`，实现 `CNN + MLP + GRU + Actor/Critic`
- [completed] 检查采样/训练链路是否需要同步调整，确认新观测结构可直接沿用现有 PPO 采样与训练接口
- [completed] 更新 `findings.md` 与 `progress.md`
- [completed] 运行最小验证，完成 AST 语法校验、模型前向 shape 校验、preprocessor 输出维度校验

## 约束
- 以 `todo.md` 的正式版要求为准，不做“30 维和扩展维并存”的兼容方案
- 保持修改集中在 `code/agent_ppo` 内
- 必须保证推理与训练都使用同一套序列输入定义
