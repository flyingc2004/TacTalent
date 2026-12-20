# TouchMem-Bench 无模型接入检查

这个分支在 TacTalent 的 `eval --benchmark TouchMemBench --backend smoke` 接口下
检查本机任务适配。不会调用 Astra、生成代码、采集专家轨迹或提交成绩。原版
UniVTAC / OpenViTac 列表、模型评测和任务预算保持独立。控制运行时代码参与原版
reference 指纹计算；已有 reference 请保留，用对应版本运行或重新验证构建。

## 任务与输入

| 任务名 | 输入与控制 |
| --- | --- |
| `weight_classify` | 轻重随机，轻放蓝盘、重放黄盘 |
| `grasp_classify` | 粗糙棱柱放橙垫、光滑棱柱放绿垫；由原生 pre-move 完成起抓 |
| `hardness_classify` | 软硬随机，软放蓝盘、硬放黄盘 |
| `tactile_memory_match` | 使用独立组合任务目录；按原生种子抽取三物体场景，忽略标定 YAML 固定样本对 |
| `bulb_tightening` | 原生灯泡参数与控制周期 |
| `tension_strap` | 原生两段拉力任务；张开夹爪接近把手后交接 |
| `blind_pick_balls` | 仅左右触觉图、本体和公开目标；无外部、腕部或录像相机输入 |
| `arm_shadow_piano` | 固定场景 RGB、食指 GelSight Mini、本体和公开六音曲目；腕部 XYZ 与食指弯曲角 |

前六项保留原始头部和腕部 RGB、双指 GelSight RGB 与本体状态，调用 TacTalent
Panda 控制器。盲盒是独立 Gym 环境，原生 `tactile.left.rgb` 和 `tactile.right.rgb`
是带 marker 的触觉图，不是场景 RGB。它固定手腕朝向，使用原生四维动作
（TCP xyz 与单侧开度）和差分 IK；这里只验证接口，不宣称已实现盲盒的 RoboICL
模型策略或训练示范转换。没有黑图占位。空罐不在此检查范围。

钢琴使用 `arm_shadow_piano.yml` 的 GelSight Mini / UIPC 配置，按本机 CaP-X
协议从 C4 至 B4 白键中抽取六音及各音力度，保持 0.12 秒再释放。原生
`record_video=True` 用于创建场景相机；输入是 `task.render()` 的原始 RGB
（`head`，960×640）和 `tactile.index.rgb`（`tactile_index`，320×240，带 marker）。
不使用腕部相机，不复制食指图，不传入按键力、按键角度或判分进度。
只保存诊断图和动作回执，不录制示范，不测试演奏成功率。

## 本地配置

在仓库根目录的 `.env.touchmem` 中设置以下变量（已被 Git 忽略），或从 shell 导出：

```bash
export ASTRA_PYTHON=/path/to/simulator-env/bin/python
export ASTRA_TOUCHMEM_ROOT=/path/to/OpenTacBench
export UNIVTAC_COMPOSABLE_ROOT=/path/to/UniVTAC
export ASTRA_STORAGE_ROOT=/absolute/path/to/runs
# 只有当 TacEx 不在对应任务仓库的 third_party/TacEx 下时才需要覆盖：
# export ASTRA_TOUCHMEM_TACEX_ROOT=/path/to/TacEx
# export ASTRA_COMPOSABLE_TACEX_ROOT=/path/to/composable/TacEx
# 钢琴可选本地资产；不设置时沿用 Isaac 的资产解析方式
# export SHADOW_HAND_USD=/path/to/shadow_hand.usd
# export PANDA_USD=/path/to/panda.usd
```

```bash
# 不启动仿真，检查环境源码、配置、TacEx 和指纹
bash scripts/touchmem_smoke.sh --dry-run all

# 先用空闲卡单独检查重量，再按需选择其他任务。编号为示例。
GPU_ID=2 bash scripts/touchmem_smoke.sh weight_classify
GPU_ID=2 bash scripts/touchmem_smoke.sh blind_pick_balls
GPU_ID=2 bash scripts/touchmem_smoke.sh arm_shadow_piano
# all 串行执行八项，每项独立进程，出错即停
GPU_ID=2 bash scripts/touchmem_smoke.sh all
```

默认 `TOUCHMEM_SMOKE_SEED=1000000`，沿用 TacTalent 的独立诊断种子范围。
输出位于 `$ASTRA_STORAGE_ROOT/touchmem_<时间>_<PID>/<任务>/`。检查
`initial_panel.png`、`runtime.json`（相机、触觉挂接数、实际包路径）、
`smoke_receipts.json` 和 `result.json`。通过条件包括两次控制命令（保持、上移
0.2 mm 的目标）、所有实际指尖非空挂接和有效图像。前七项共四个物理步；
钢琴为 240 Hz 物理、30 Hz 控制，共十六个物理步。钢琴可分别查看
`initial_head.png` 和 `initial_tactile_index.png`。无负载微动不验证抓取、
接触力标定或分类正确率。`smoke_passed` 不计入任务成功率，`native_success`
为 null。此入口拒绝 live、训练 reference 和正式评测 case。
