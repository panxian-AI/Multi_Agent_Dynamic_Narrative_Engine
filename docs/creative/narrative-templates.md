# 叙事结构模板

MADNE 用两套叙事结构模板组织一次故事生成：**冷启动（cold_start）**与**续写（continuation）**。
它们既是 `madne/engine/templates.py` 里的静态步骤表（LLM 规划输出不可用时的降级路径），也是整条
「世界 → 框架 → 角色 → 场景 → 台本」流水线的设计基准。

## 冷启动 cold_start

**适用**：第一次生成，世界中还没有任何设定。

| 顺序 | step_id | Agent | 输入 | 输出 | 失败处理 |
| --- | --- | --- | --- | --- | --- |
| 1 | 01_world | world | brief | world | retry |
| 2 | 02_framework | framework | world、compressed_memory、player_input | framework | retry |
| 3 | 03_npc | npc | brief、world | npcs | retry |
| 4 | 04_filler | filler | framework、world、npcs | scene | retry |
| 5 | 05_script | script | scene、npcs、world | script | retry |

设计意图：先立世界（规则与红线），再生成主线框架与角色池，最后填充单场景与对白台本。

## 续写 continuation

**适用**：世界观已经建立，玩家做出了选择。

| 顺序 | step_id | Agent | 输入 | 输出 | 失败处理 |
| --- | --- | --- | --- | --- | --- |
| 1 | 01_npc_update | npc_update | npcs、player_choice | npcs | skip |
| 2 | 02_framework | framework | world、compressed_memory、player_input、previous_framework、previous_scene、prefetched_choices | framework | retry |
| 3 | 03_filler | filler | framework、world、npcs、previous_scene | scene | retry |
| 4 | 04_script | script | scene、npcs、world | script | retry |

设计意图：先根据玩家选择更新角色状态，再复用世界观延续主线；上一轮的框架、场景与预取选项都会作为输入，
保证长程叙事不穿帮。

## 降级规则

- 规划智能体输出非法或缺失时，回落到 `cold_start`（无既有世界观）或 `continuation`（有既有世界观）；
- 单步失败按上表的 `retry` / `skip` 处理；
- 模板只决定步骤顺序与数据依赖，具体提示词与输出仍由各 Agent 负责。
