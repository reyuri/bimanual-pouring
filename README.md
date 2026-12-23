# Bimanual Pouring

[English](README.en.md) · [交互式遥测](https://reyuri.github.io/bimanual-pouring/#servo) · [数据集](https://huggingface.co/datasets/reyqiao/dual-arm-pouring-150) · [证据与复现边界](results/README.md)

**基于多视角视觉感知与 π0.5 的双臂协同倒水真机闭环系统**

用 **ZDL 14-DOF 双臂**抓起两只奶茶杯，实现双向倒水。左右臂各 7 轴，加上两个夹爪，共 16 维控制。平台采用 RK3588 DDS 主控板和三路 RealSense 相机，头部为 D455，左右腕各一台 D405。杯内用纸团模拟液体。

用视觉控制器自动采集 **150 条真机示范**，在单卡 A100 上完成 π0.5 LoRA 微调，再部署到 Jetson Thor，接入双臂真机做闭环测试。

## 成果展示

**左 · 动态追杯　7–14 s　｜　右 · 双臂倒水　26–40 s**<br>
原速回放。两只霸王茶姬奶茶杯内用纸团模拟水，便于观察转移过程。

https://github.com/user-attachments/assets/766b7c3e-765d-4c79-8981-1ea4a7362702

**完整流程 · 2×**　从接近、移杯追抓到倒水、回正和放置，原片 56.8 秒。

https://github.com/user-attachments/assets/c09bbe7a-5559-4283-801d-1b1412bc1779

### 真机上暴露的六个问题

| 现象 | 证据 | 处理方式 |
|---|---|---|
| 倒水倒到一半突然冻结 | 流控看门狗固定 1.8 s，而一条倒水轨迹更长 | [时限随轨迹时长变化，C++ 测试复现冻结与修复](#c-流式控制核心) |
| 跟踪误差随速度线性增大 | 平移约 0.34 s 后，均方根误差从 **81.7 降到 5.1 mrad** | [复盘发现误差主要是滞后，提速时可按 0.34 s × 速度估算](#跟踪误差从哪里来) |
| 轨迹衔接处反复停顿 | 分段执行 24.58 s，连续执行 **14.92 s** | [120 ms 余弦拼接，保持同一个 100 Hz 会话](#02方案零--传统视觉实现) |
| 单步训练慢，显存却有富余 | 嵌套重计算让每层前向执行 **3 次** | [拆除嵌套，改用小微批量累积，吞吐 +81%](#单卡吞吐优化) |
| 关节误差最低的检查点不适合上机 | 9k 关节最准，8k 的夹爪切换误差低 **24%** | [按任务最脆弱的环节选点](#04π05-微调与模型选择) |
| 推理慢于动作执行，机械臂走走停停 | 早期每次推理 462 ms，执行窗口只有 400 ms | [前缀与去噪拆成两张图，去噪减到 4 步，降到 **117 ms**](#jetson-thor-端侧推理) |

## 01　系统架构

两条路线共用同一套双臂控制接口。视觉控制器既能独立完成任务，也为 π0.5 生成训练数据。策略上机后，控制端根据执行状态决定何时接管、何时交回策略。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/fig/system.zh.dark.svg">
  <img src="results/fig/system.zh.light.svg" alt="真机闭环、策略支路、数据与训练三条链路，共用 100 Hz 流式控制">
</picture>

| 计算平台 | 职责 |
| --- | --- |
| **控制端** · RTX 3080 台式机 | 三相机采集、视觉感知、14 轴运动规划、FastHarness 安全检查与 C++ 100 Hz 控制守护进程 |
| **云端** · A100 40 GB | LeRobot 数据处理、π0.5 LoRA 微调与离线验证 |
| **推理端** · Jetson Thor T5000 | 通过千兆有线网络接收观测、返回动作块，控制端执行后继续反馈新观测 |

## 02　方案零 · 传统视觉实现

[164 次测试](data/attempts.csv)中 151 次通过验收，**成功率 92.1%**。

<table>
<thead><tr><th width="136">阶段</th><th>关键问题与实现</th></tr></thead>
<tbody>
<tr><td>头部粗定位</td><td>D455 累积 5 帧点云，保留桌面上方 25–165 mm 的点并去除离群点。相机主要看到杯子前壁，直接取中值会偏向相机。沿视线取杯壁点的第 10 百分位，再补偿 38 mm 杯半径，估计杯心。</td></tr>
<tr><td>双腕精定位</td><td>到达预抓位后，在两侧 D405 图像中用 <strong>YOLO11n-seg</strong> 分割目标，结合掩码内的深度重估杯心。用图像采集时刻的关节角做正运动学，将结果转换到基座坐标系。</td></tr>
<tr><td>触杯与验抓</td><td>两臂独立监测夹爪两指间的深度。连续两帧达到近距阈值就停止前进，左侧 64 mm、右侧 65 mm。闭爪后和倒水前分别以 90 mm、92 mm 为上限复查，减少空抓。</td></tr>
<tr><td>协同倒水</td><td>按指令确定哪只手臂倒水、哪只手臂接水。联合求解双臂逆运动学，检查整段路径的碰撞间隙。接水侧保持杯子稳定，倒水侧靠近杯口、倒水、回正，最后两臂协同放回杯子。</td></tr>
</tbody>
</table>

**运动中如何追杯？** 当夹爪距目标至少 42 mm、腕部检测到杯心变化达到 8 mm 时，重新规划尚未到位一侧的抓取路径。单次修正上限为 95 mm。新路径通过间隙检查后直接接入当前轨迹，另一侧已到位的夹爪保持位置。开场录像展示了这一过程。[几何与拼接代码](scripts/control_core.py)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/fig/control.zh.dark.svg">
  <img src="results/fig/control.zh.light.svg" alt="左：接近途中三次更新抓取目标。右：不同速度下倒水与回正的耗时与峰值误差">
</picture>

<sub>左图数据：[三次目标更新](data/splices.json)。右图数据：[倒水与回正遥测](data/pour.csv)，每档速度一次录制。</sub>

**为什么选 0.25 rad/s？** 采用连续轨迹后，倒水与回正耗时从 24.58 s 缩短到 **14.92 s（−39.3%）**，峰值跟踪误差也从 0.0966 降至 0.0892 rad。提速到 0.29 rad/s 只再节省 1.89 s，峰值误差却升至 0.1051 rad。

### 跟踪误差从哪里来？

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/fig/servo.zh.dark.svg">
  <img src="results/fig/servo.zh.light.svg" alt="左：指令与实测的 J5 转角。右：时间对齐前后的均方根误差">
</picture>

四档速度下，峰值误差几乎与速度成正比，比例系数为 0.358 s，R² = 0.997。把指令整体后移 324 – 344 ms，右臂 J5 的均方根误差降低 93% – 95%。机械臂走的是同一条路径，只是到得更晚。

这 0.34 s 不全是纯时延。用“纯时延 + 一阶惯性”拟合，四档速度的残差都最小。0.25 rad/s 时约为 **0.10 s 时延加 0.24 s 惯性**：指令停住后，手臂会越来越慢地贴近终点。

这是项目结束后重新分析遥测得到的结论，为后续提速给出了方向：路径形状已经很准，可以优先提前下发指令。提速前可用**总滞后 × 速度**估算落后量，需要精确对准的动作等滞后消退再执行。[计算脚本](scripts/servo_lag.py) · [拟合结果](results/README.md#总滞后的拟合方法) · [网页中可拖动查看误差变化](https://reyuri.github.io/bimanual-pouring/#servo)

### C++ 流式控制核心

[stream_core.hpp](control/stream_core.hpp) 是从真机控制程序中整理出的独立实现，不依赖机器人 SDK，单个头文件即可编译。

| 机制 | 作用 |
|---|---|
| 双轨迹余弦融合 | 新旧轨迹各按自己的时钟采样，120 ms 内完成过渡，前馈速度包含权重变化项 |
| 前馈加比例修正 | 目标速度 = 轨迹速度 + 8 × 位置差，再限速 0.34 rad/s、限加速度 2.2 rad/s² |
| 随轨迹变化的看门狗 | 时限取 max(1.8 s, 轨迹时长 + 1.5 s)，上层失联后减速停住 |
| 周期钳位 | 单拍时间限制在 1 – 15 ms，回调迟到不会引起大步跳变 |

[测试程序](control/stream_test.cpp)在运动中切换到相差 0.05 rad 的新轨迹，单拍最大位移为 0.0034 rad。换回固定 1.8 s 的看门狗，6 s 的倒水动作停在 0.47 / 1.50 rad，与真机冻结现象一致。

### 相机标定

ChArUco 标定板每台相机采集 22 张，3 张不参与内参拟合。手眼标定用留出姿态检验一致性。

| 相机 | 安装方式 | 内参重投影误差 | 留出姿态平移差，均值 / 最大 | 旋转差，均值 |
|---|---|---:|---:|---:|
| 头部 D455 | 固定 | 0.22 px | 5.42 / 8.71 mm | 0.34° |
| 左腕 D405 | 随臂运动 | 0.08 px | 0.78 / 0.90 mm | 0.08° |
| 右腕 D405 | 随臂运动 | 0.13 px | 1.00 / 1.22 mm | 0.08° |

头部相机外参经左腕相机传递，误差约为腕部的 5 – 7 倍。因此头部只负责粗定位，进入抓取前必须由腕部重新估计杯心。

## 03　自动采集数据集

方案零能稳定完成抓杯、倒水和放杯，因此可以直接用作自动采集程序。每轮放杯前，程序随机采样下一轮杯位，同时检查放置路径和下一轮抓取是否可行。这样既能连续采集，也能主动加入偏移，让示范包含从偏差中恢复的动作。

[**Dual-Arm Pouring 150 · Hugging Face**](https://huggingface.co/datasets/reyqiao/dual-arm-pouring-150)　LeRobot v3.0 · 15 Hz · 166,755 帧 · 3.09 小时

| 倒水方向 | 常规轨迹 | 抓取纠偏 | 高位对准纠偏 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| 右 → 左 | 50 | 12 | 13 | 75 |
| 左 → 右 | 50 | 12 | 13 | 75 |
| **合计** | **100** | **24** | **26** | **150** |

**杯位覆盖。** 150 条示范中，左杯初始位置的 X、Y 跨度为 **113.8 × 82.8 mm**，右杯为 **122.6 × 92.4 mm**。下图每个点对应一次采集开始时的杯心估计。两侧分别以各轴最小值为起点。[杯位与纠偏记录](data/cup_positions.csv)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/fig/positions.zh.dark.svg">
  <img src="results/fig/positions.zh.light.svg" alt="左杯与右杯各 150 个起始杯位，按常规、抓取纠偏、高位对准纠偏着色">
</picture>

**主动纠偏。** 24 条抓取纠偏示范先让倒水侧手臂横向偏离目标 **16.6–23.9 mm**，再重新对准。另 26 条在高位对准时加入 **28.5–53.5 mm** 的三维偏移，再修正两杯的相对位置。

**首条示范 · 原速**　从左到右为头部 D455、左腕 D405、右腕 D405。三路 640 × 480 RGB 与 16 维实测状态、同序控制目标同步记录。两种方向共使用 8 种英文指令。[数据字段](dataset/README.md) · [训练划分](dataset/split.json)

https://github.com/user-attachments/assets/165a1f84-7b4d-42bc-b7c8-79126189cfda

<details>
<summary>播放器加载异常时，展开查看完整三视角动图</summary>

![首条双臂倒水示范的三路同步画面](media/three-views.webp)

</details>

## 04　π0.5 微调与模型选择

**输入**　三路 RGB ＋ 英文指令 ＋ 16 维本体状态。<br>
**输出**　20 × 16 动作块，覆盖约 1.33 s。14 个关节目标相对观测时刻的关节角表示，两个夹爪使用绝对命令。

按完整轨迹划分 **140 条训练、10 条验证**，仅用训练集计算归一化统计量。冻结 SigLIP，在注意力 Q/K/V/O 和多模态投影上加入 LoRA（r=32，α=64），全量更新动作输入输出投影和时间 MLP。学习率 1e−4，预热 350 步，共训练 10,000 步。

<table>
<thead><tr><th width="148">实验</th><th>结果与取舍</th></tr></thead>
<tbody>
<tr><td><a href="data/action_space.csv">动作表示</a></td><td>在独立的 100 条轨迹先导实验中，改用相对关节目标，570 个评估帧上的首步 MAE 从 0.01185 降至 0.00557 rad，约降 <strong>53%</strong>。</td></tr>
<tr><td><a href="data/validation.csv">预测长度</a></td><td>在 150 条倒水数据上，30 步和 20 步分别训练 1,000 步。缩短后整块关节 MAE 降低 28.2%，其中包含预测范围缩短的影响。固定比较第 6 步仍降低 <strong>6.9%</strong>，夹爪切换误差则升高 17.3%。</td></tr>
<tr><td><a href="data/validation.csv">检查点选择</a></td><td>在 775 个验证帧上比较 7k–10k 及 8k/9k 权重平均（SWA）。9k 的整体关节误差最低，<strong>8k 的夹爪切换误差最低</strong>，因此选择 8k 上机。</td></tr>
</tbody>
</table>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/fig/selection.zh.dark.svg">
  <img src="results/fig/selection.zh.light.svg" alt="五个检查点的关节误差与夹爪切换误差，蓝色为部署的 8k">
</picture>

夹爪闭合太晚可能抓空，过早打开则会掉杯。相比 10k，8k 的整块关节 MAE 高 2.9%，但开合切换窗口 MAE 从 0.1442 降到 0.1031，低 **28.5%**。[评估方法](results/README.md)

### 单卡吞吐优化

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/fig/training.zh.dark.svg">
  <img src="results/fig/training.zh.light.svg" alt="九种梯度重计算与微批量配置的单步耗时、峰值显存和前向次数">
</picture>

梯度重计算用时间换显存。框架默认在整个网络外再包一层，反向传播时外层先重算全部 18 层，内层又各重算一次，每层共前向 **3 次**。拆掉外层后降到 2 次。进一步缩小微批量，省下的显存足以关闭重计算，每层只前向 1 次。[最小复现](training/nested_checkpoint.py)中，几种配置的梯度一致，差异在 1e−16 量级。

再加上冻结视觉分支使用 BF16 与 SDPA、序列上限从 200 降到 112，单步耗时从优化前约 4.82 s 降到 **2.662 s**，吞吐提升 **81%**，10,000 步训练用时约 8 小时。[九组配置](data/checkpoint_bench.csv)

### 已有约 92% 的采集验收率，为什么还要训练 π0.5？

换一只杯子，38 mm 的杯半径先验、指间深度阈值和杯口对接姿态都可能需要重调。视觉控制器既提供了可检查的基线，也能低成本生成包含纠偏动作的示范。训练 π0.5 是为了验证同一个策略能否根据语言切换倒水方向、根据观测调整动作，并找出哪些阶段仍需要几何控制。

## 05　四套真机方案

方案零提供示范和控制基线。方案一至三共用冻结的 8k 权重，逐步增加执行端的辅助。

<table>
<thead><tr><th width="180">方案</th><th>控制分工</th><th>真机记录</th></tr></thead>
<tbody>
<tr><td><strong>零&nbsp;·&nbsp;传统视觉</strong></td><td>视觉定位、双臂规划、独立验抓与在线追杯</td><td>采集验收通过 151/164，支持双向倒水</td></tr>
<tr><td><strong>一&nbsp;·&nbsp;纯&nbsp;π0.5</strong></td><td>模型决定动作，底层限幅并连续执行</td><td>2 次均触发停滞保护，出现空抓后继续抬升</td></tr>
<tr><td><strong>二&nbsp;·&nbsp;视觉对准</strong></td><td>几何控制接管预抓与高位对准，杯子倾斜至 65° 后交回 π0.5</td><td>1 次回到原位、2 次停滞、1 次放置规划异常</td></tr>
<tr><td><strong>三&nbsp;·&nbsp;FastHarness</strong></td><td>在方案二上增加动作预审、异常开合拦截、停滞回正与软放置</td><td>含移杯测试共 4 次，2 次回到原位、2 次停滞</td></tr>
</tbody>
</table>

[10 次右倒左调试](data/rollouts.csv)记录了不同配置的程序末态。回到原位不代表纸团已成功转移。

### Jetson Thor 端侧推理

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/fig/latency.zh.dark.svg">
  <img src="results/fig/latency.zh.light.svg" alt="左：10 次流式测试的平均往返时延。右：控制周期分布">
</picture>

π0.5 每次推理先编码图像与指令，再对动作反复去噪。图像和指令在一次请求内不变，因此只需编码一次，把每层的 K、V 缓存下来，供所有去噪步复用。

| 阶段 | 单次推理 | 主要改动 |
|---|---:|---|
| 早期部署 | 462 ms | 160 次请求均值 |
| 两张编译图，去噪 10 步 | 161 ms | 前缀 79 ms + 去噪 81 ms，三路图像合批编码，融合 LoRA 权重，SDPA，固定序列长度 |
| 两张编译图，去噪 4 步 | **117 – 118 ms** | [10 次流式测试](data/stream_runs.csv)，平均往返 125 ms |

首次调用需要约 69 s 编译，第 4 次后稳定，因此服务启动时先[预热 5 次](data/thor_warmup.csv)再接收请求。加速后的输出与逐层原生实现相比，平均差异为 0.0015 rad。[two_graph.py](inference/two_graph.py) 用缩小模型演示同样的拆分，10 步去噪的前缀计算从 10 次降到 1 次，输出逐位相同。

按 15 Hz 执行 6 步动作约需 400 ms，控制端可以在当前动作结束前拿到下一块预测。

### 如何消除动作块之间的停顿？

1. **提前请求**　Thor 将视觉语言前缀和动作去噪分开编译，去噪从 10 步缩至 4 步。每次预测 20 步，滚动执行前 6 步。首次预留 150 ms，此后根据最近 5 次往返耗时均值加 25 ms 提前发起请求。
2. **平滑衔接**　用旧预测未执行的部分与新预测前 3 步渐变融合。只混合 14 个关节，保留夹爪开合时机。对每条手臂的关节增量等比例限幅，保持运动方向。[动作适配代码](scripts/policy_core.py)
3. **连续下发**　C++ 控制器保持同一个 100 Hz 会话，用 120 ms 余弦权重过渡到新轨迹。[9 段录制](data/loop_timing.csv)共 45,759 拍，中位周期 10.06 ms，最长 10.28 ms。

### 一次混合策略如何从停滞中恢复？

[方案三移杯测试](data/hybrid.json)中，右杯倾至 **115.1°** 后触发停滞保护。第 39 周期，FastHarness 停止当前动作流，重新读取关节状态，规划回正并交还 π0.5。第 54 周期，控制器将仍悬空的右杯缓慢放下。第 87 周期开爪回到原位。

![第 39 周期右杯回正规划的动态回放](media/recovery.webp)

*2× 规划回放 · 根据[49 个规划路点](data/recovery.csv)重建右杯倾角。停流后重新采样，规划从 109.6° 开始，12.88 s 内回到直立。图中显示规划值，未使用现场录像或实测轨迹。*

### 已完成的泛化与抗扰验证

| 验证项 | 测试方法与结果 |
| --- | --- |
| **杯位变化** | 在 10 条留出轨迹上按采集批次分组。近中距组与远端组的关节 MAE 分别为 **5.57 和 5.15 mrad**，纠偏组为 6.17 mrad。 |
| **指令改写** | 用同义句替换主指令，同组帧的关节 MAE 增加 **0.51 mrad**。这些改写在训练数据中出现过。 |
| **倒水方向** | 固定图像、状态和采样噪声，只对调左右倒水指令。40 个对照点中，24 个的动作变化方向与示范参考一致，方向区分仍有提升空间。 |
| **真机移杯** | 方案零在接近中连续更新目标。方案三在移杯测试中由左腕修正 **52.6 mm** 后继续执行，该数值为视觉修正量。 |

前三项来自 [8k 离线验证](data/robustness.json)，反映固定杯型下的策略表现。真机移杯包含视觉接管，尚未开展跨杯型和大范围扰动的系统测试。

## 06　代码与复现

| 文件 | 内容 |
|---|---|
| [control/](control/) | C++17 流式控制核心与无硬件测试 |
| [scripts/control_core.py](scripts/control_core.py) · [policy_core.py](scripts/policy_core.py) | 杯心估计、验抓去抖、动作块融合、停滞检测 |
| [inference/two_graph.py](inference/two_graph.py) | 前缀与去噪拆图、KV 缓存一致性验证 |
| [training/nested_checkpoint.py](training/nested_checkpoint.py) | 嵌套重计算的前向次数与梯度一致性 |
| [scripts/servo_lag.py](scripts/servo_lag.py) | 从公开遥测拟合总滞后，并拆成时延与惯性 |
| [scripts/reproduce.py](scripts/reproduce.py) | 重新计算本页的采集、控制、时延与训练指标 |

~~~bash
python -m pip install -r requirements.txt
python scripts/reproduce.py                 # 重新计算指标
python scripts/servo_lag.py                 # 总滞后、时延与惯性
g++ -std=c++17 -O2 -o stream_test control/stream_test.cpp && ./stream_test
python inference/two_graph.py               # 需要 PyTorch，CPU 即可
python training/nested_checkpoint.py
~~~

## 07　下一步计划

- **配对测试**　冻结权重与标定，逐项改变杯径、杯高、初始位置与移杯幅度，在相同条件下双向比较四套方案。
- **分阶段评分**　记录双杯抓稳、纸团转移、无碰撞放回、接管阶段和耗时，分别统计无接管成功率与系统完成率。
