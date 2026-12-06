# 开源强化学习自起立不倒翁 · 纯本地全流程教程（零网页工具）

> 👶 **零基础想先秒懂原理？** 👉 **[5 岁小朋友也能听懂的通俗原理版 (README_EASY.md)](README_EASY.md)**
>
> 🛠️ **想举一反三用到其他机器人？** 👉 **[从建模到单片机固件万能全链路指南 (GUIDE_ANY_ROBOT.md)](GUIDE_ANY_ROBOT.md)**
>
> **完全脱离官方网页平台（SimReady / Sim2Real），在本地电脑独立跑通「强化学习训练 → MuJoCo 3D 仿真验证 → ESP32-S3 真机无线部署」的零基础保姆级实战项目。**

本项目面向购买了 **StackForce 黑色底板套件版（ESP32-S3 Super Mini + BMI160 + 双 MG90S）** 的开发者和强化学习入门新手。无需依赖闭源固件、无需使用在线网页工具、无需安装笨重的 Arduino/ESP-IDF IDE，只需要一台普通电脑（CPU 即可，约 35 秒训完），就能从零亲手训练出属于自己的强化学习策略并烧录到实物中无线运行。

---

## 目录

- [1. 先看懂全局：3 分钟搞懂 Sim2Real 到底在干什么](#1-先看懂全局3-分钟搞懂-sim2real-到底在干什么)
- [2. 硬件规格与目录结构](#2-硬件规格与目录结构)
- [3. 本地环境准备](#3-本地环境准备)
- [4. 第一部分：本地训练（Training）—— 造大脑](#4-第一部分本地训练training-造大脑)
- [5. 第二部分：本地 3D 仿真验证（Sim-to-Sim）—— 电脑彩排与导出](#5-第二部分本地-3d-仿真验证sim-to-sim-电脑彩排与导出)
- [6. 第三部分：本地实物部署（Sim-to-Real）—— 装进真机无线运行](#6-第三部分本地实物部署sim-to-real-装进真机无线运行)
- [7. 常见踩坑与排错宝典](#7-常见踩坑与排错宝典)
- [8. 进阶玩法](#8-进阶玩法)
- [9. 来源与致谢](#9-来源与致谢)

---

## 1. 先看懂全局：3 分钟搞懂 Sim2Real 到底在干什么

让一个只有两只舵机的不倒翁在倒地后自己站起来，靠人手写 `if-else` 非常困难。强化学习（RL）的思路非常直观，整个流程分为首尾相接的 **3 个阶段**：

```text
[1. 训练 Training]  ──产出：策略模型──▶  [2. 仿真验证 Sim-to-Sim]  ──确认合格──▶  [3. 实物部署 Sim-to-Real]
  在虚拟物理世界试错                        在电脑里按真机规则彩排                       导出C代码烧进 ESP32-S3
```

| 阶段 | 一句话理解 | 运行位置 | 本仓库核心脚本 |
| :--- | :--- | :--- | :--- |
| **1. 训练** | 在 MuJoCo 物理引擎里反复推倒虚拟不倒翁，通过「模仿热身 + 强化试错」训出神经网络权重 | 本地电脑（Python） | `local_rl/env.py`<br>`local_rl/train_bc_ppo.py` |
| **2. 仿真验证** | **不训练，只验货。** 把训好的大脑装回 3D 虚拟不倒翁，按 50 Hz 真机节奏亲眼看它能不能稳起，防炸机 | 本地电脑（Python） | `local_rl/verify_and_export.py` |
| **3. 实物部署** | 把神经网络权重导出为纯 C 数组，连同传感器驱动、姿态解算和舵机 PWM 一起编进 ESP32-S3，脱离电脑无线运行 | ESP32-S3 单片机（C++） | `local_firmware/src/main.cpp`<br>`local_firmware/cli.py` |

### 神经网络“大脑”长什么样？

这个项目的策略网络非常小巧，是一个经典的 **4 → 64 (`tanh`) → 64 (`tanh`) → 2** 多层感知机（MLP），每 **20 ms（50 Hz）** 计算一次：

* **输入（4 维观测 `obs`）**：
  1. `roll`：底座横滚角（弧度）
  2. `pitch`：底座俯仰角（弧度）
  3. `last_target0`：上一拍发给底部舵机 A0 的目标角（弧度）
  4. `last_target1`：上一拍发给顶部舵机 A1 的目标角（弧度）
  > 为什么不直接读舵机真实角度？因为低成本 MG90S 舵机没有角度编码器反馈，喂“上一拍下发的目标角”就能让网络记住自己的动作状态。
* **输出（2 维动作 `action`）**：
  * 范围 `[-1, +1]`，表示本拍两只舵机目标角的**增量**：
    $$\text{target}_{t} = \text{clip}\big(\text{target}_{t-1} + \text{clip}(\text{action}, -1, 1) \times 0.08,\; -1.55,\; +1.55\big)$$
* **部署极轻量**：整个网络只有几千个 `float` 权重，直接导出为纯 C 头文件 `policy_network.h`，**不需要 ONNX Runtime 或 TFLite**，ESP32-S3 单次推理耗时不到 1 ms！

---

## 2. 硬件规格与目录结构

### 硬件核对（⚠️ 套件版 vs DIY 版区别）

| 器件 | 原仓库 DIY 版（红底座） | 本教程适配的官方套件版（黑底板） |
| :--- | :--- | :--- |
| **主控芯片** | 原版 ESP32 (LOLIN32 Lite) | **ESP32-S3 Super Mini**（4MB Flash，原生 USB-Serial/JTAG） |
| **姿态传感器 (IMU)** | BNO055（9 轴） | **BMI160**（6 轴，`HW-661`，I2C 地址 **`0x69`**，`SDA=GPIO8`, `SCL=GPIO7`） |
| **底部舵机 (A0 / `servo1_joint`)** | GPIO 25 | **GPIO 5**（底板 5 号口） |
| **顶部舵机 (A1 / `servo2_joint`)** | GPIO 26 | **GPIO 6**（底板 6 号口） |

> 如果你是自己飞线的 DIY 红底座，只需修改 `local_firmware/src/main.cpp` 中的引脚定义和 IMU 驱动即可复用完全相同的训练与部署流程。

### 仓库目录结构

```text
.
├── README.md                          # 本教程文档
├── local_rl/                          # 【第 1、2 部分】本地强化学习训练与 3D 仿真验货
│   ├── model/
│   │   ├── robo1.xml                  # MuJoCo MJCF 物理模型（含质量、惯性张量、关节力矩）
│   │   └── assets/*.stl               # 机器人 3D 网格零件
│   ├── env.py                         # Gymnasium + MuJoCo 强化学习环境与奖励函数
│   ├── preview_demo.py                # 示范动作预览/编辑小工作台（支持单方向慢放）
│   ├── train_bc_ppo.py                # 均衡 BC 模仿热身 (+ 自动 DAgger) -> PPO 强化微调
│   ├── verify_and_export.py           # 3D 仿真验货 + 自由推倒互动 + 一键导出 C 头文件
│   ├── models/                        # 训练产出的模型权重 (.zip)
│   └── policy_network_mine.h          # 导出给 ESP32-S3 的纯 C 神经网络权重头文件
└── local_firmware/                    # 【第 3 部分】纯本地 ESP32-S3 开源固件工程 (PlatformIO)
    ├── platformio.ini                 # ESP32-S3 编译与烧录配置
    ├── include/policy_network.h       # 嵌入固件的神经网络推理头文件
    ├── src/main.cpp                   # BMI160 驱动 + 3D Mahony 滤波 + LEDC PWM + 50Hz 状态机 + 串口校准
    └── cli.py                         # 轻量串口控制台（解决 ESP32-S3 USB-JTAG 误入下载模式问题）
```

---

## 3. 本地环境准备

以下命令以 **Ubuntu / Linux** 为例，**每一条命令都标明了执行目录，按顺序复制即可**。

### 3.0 克隆仓库到本地

```bash
git clone https://github.com/csq66666666/RL-STACFORCE.git
cd RL-STACFORCE
```
> 下文把 `RL-STACFORCE` 统称为 **项目根目录**。

### 3.1 配置训练与仿真 Python 环境

**方式 A：使用 Conda（推荐）**

```bash
conda create -n mujoco_env python=3.10 -y
conda activate mujoco_env
pip install mujoco gymnasium stable-baselines3 torch
```

**方式 B：如果电脑没装 Conda，直接用系统 Python 虚拟环境**

```bash
# 在项目根目录执行
python3 -m venv .venv_rl
source .venv_rl/bin/activate
pip install mujoco gymnasium stable-baselines3 torch
```

> * 首次打开 MuJoCo 3D 窗口如果提示缺少图形库，在 Ubuntu 下执行一次：
>   ```bash
>   sudo apt update && sudo apt install -y libgl1 libglfw3
>   ```
> * 由于策略网络很小，训练脚本默认使用 `device="cpu"`，在普通笔记本 CPU 上约 **35 秒**就能跑完完整 BC + PPO 训练，无需折腾 GPU/CUDA 环境。

### 3.2 配置 ESP32-S3 命令行编译与烧录环境

无需安装笨重的 Arduino IDE 或手动配置 ESP-IDF，在**项目根目录**下建一个极简虚拟环境安装 `esptool` 和 `platformio` 即可：

```bash
# 确保在项目根目录执行
python3 -m venv .venv
.venv/bin/pip install --upgrade pip esptool pyserial platformio
```

### 3.3 配置 Linux USB 串口权限（首次需要）

把当前用户加入 `dialout` 组（加完后**注销电脑重新登录**生效）：

```bash
sudo usermod -aG dialout $USER
```

将 ESP32-S3 用 Type-C 数据线插入电脑后，检查串口号：

```bash
ls -la /dev/ttyACM*
# 正常应看到 /dev/ttyACM0（如果显示的是 /dev/ttyACM1，把下文所有 /dev/ttyACM0 换成 /dev/ttyACM1 即可）
```

---

## 4. 第一部分：本地训练（Training）—— 造大脑

从**项目根目录**进入 `local_rl` 并激活环境（若用方式 B 则是 `source ../.venv_rl/bin/activate`）：

```bash
cd local_rl
conda activate mujoco_env
```

### 4.1 （推荐）先用 MuJoCo 自带 3D 界面看懂机器人的“物理身体”

`local_rl/model/robo1.xml` 不是单纯的外观模型，里面完整记录了每个零件的**质量（`mass`）**、**质心**、**惯性张量（`fullinertia`）**、**关节阻尼**和**舵机力矩上限**。你可以用 MuJoCo 自带的交互界面直接检查：

```bash
python -m mujoco.viewer --mjcf=model/robo1.xml
```

* 左侧栏 **`Rendering`** → 勾选 **`Inertia`** 可直接看到每个零件的质心和等效惯性方块；勾选 **`Joint`** 可看两个舵机旋转轴；勾选 **`Contact Force`** 可看撑地受力箭头。
* 右侧栏 **`Control`** → 拖动 **`servo1_pos`**、**`servo2_pos`** 滑块可以直接掰动虚拟舵机。
* 在编辑器里修改 `robo1.xml` 并保存后，切回 3D 窗口按 **`Ctrl + L`** 可一键热重载。

### 4.2 预览 4 个方向的参考示范动作

本教程采用 **「BC 模仿学习热身 → PPO 强化学习微调」** 两阶段路线：先让神经网络照着 4 个正交倒地方向（`roll_pos` / `roll_neg` / `pitch_pos` / `pitch_neg`）的示范动作学会基本功，再用 PPO 自由探索提速优化。

先预览一遍示范教材（确保 4/4 全 `[PASS]`）：

```bash
# 依次预览全部 4 个方向
python preview_demo.py

# 只看单个方向并 2 倍慢放（演完后窗口保留，终端按回车退出）
python preview_demo.py --pose roll_pos --slow 2
```

> 如果想自己修改起立动作风格，打开 `local_rl/preview_demo.py`，直接修改 `DEMO_WAYPOINTS` 中的角度 `deg(底部A0°, 顶部A1°)` 或过渡时间 `RAMP_SECONDS` 即可。

### 4.3 看懂奖励函数（`env.py` 的核心设计）

打开 `local_rl/env.py`，`REWARD_CONFIG` 决定了 PPO 会把动作优化成什么风格：

* **`upright` & `upright_progress`**：机身越直、相比上一拍抬得越高，得分越多；
* **`servo_zero` & `target_zero`**：机身快站直时，鼓励两只舵机回到 `0°` 中位；
* **`smooth_action` & `smooth_motion`**：动作过大或抖动扣分（调大更柔和省电，调小更猛）；
* **防“刷分漏洞（Reward Hacking）”机制**：
  * 满足 6 条站稳条件（直立度 `> 0.95`、倾角 `< 14.3°`、舵机回中、速度静止）并持续 1 秒即提前通关，给予 **`+400.0` 一次性通关大奖**；
  * 每多拖延 1 步扣 **`-0.5`** 时间惩罚。
  > 如果没有这两句，PPO 会聪明地发现“故意歪在 0.92 不通关、磨蹭满 9 秒白嫖存活分”比乖乖 2 秒通关拿的分还高！

### 4.4 启动本地训练！

```bash
python train_bc_ppo.py --bc-epochs 2000 --ppo-steps 30000
```

全程大约 **35 秒**，你会依次看到两个阶段：
1. **阶段 1（均衡 BC 模仿热身，约 3 秒）**：按 4 个方向等权重拟合示范动作（若有方向未过会自动触发 DAgger 纠偏），训练完保存 `models/bc_warmstart.zip`；
2. **阶段 2（PPO 强化学习微调，约 30 秒）**：定期评测 4 方向，自动保存通关率最高、平均分最高的最佳模型到 `models/my_selfrising_ppo.zip`。

参考训练输出：

```text
[阶段 1: BC 模仿学习] -> 通关率: 4/4 | 四方向平均分: 705.9 (pitch_pos 耗时 6.00s)
[阶段 2: PPO 强化微调]
  [新纪录 @ 4096步]  通关率 4/4 | 平均分 726.8
  [新纪录 @ 12288步] 通关率 4/4 | 平均分 750.5
  [新纪录 @ 28672步] 通关率 4/4 | 平均分 756.8
--- 4 方向快速评测 ---
  roll_pos  : [PASS] | 耗时 3.08s | 最高直立度 1.000 | 总分  796.1
  roll_neg  : [PASS] | 耗时 2.22s | 最高直立度 1.000 | 总分  740.7
  pitch_pos : [PASS] | 耗时 2.74s | 最高直立度 1.000 | 总分  712.4
  pitch_neg : [PASS] | 耗时 3.28s | 最高直立度 1.000 | 总分  777.9
--- 通关率: 4/4 | 四方向平均分: 756.8 ---
```

---

## 5. 第二部分：本地 3D 仿真验证（Sim-to-Sim）—— 电脑彩排与导出

**绝对不要把没验过货的模型直接刷进真机！** 继续在 `local_rl/` 目录下，先在电脑 3D 物理窗口里亲眼验收你刚刚训出来的 `my_selfrising_ppo.zip`：

```bash
# 确保当前在 local_rl/ 目录且已激活 mujoco_env
python verify_and_export.py --model models/my_selfrising_ppo.zip
```

* 程序会先依次演示 4 个方向的起立过程，确认动作流畅、不抽搐、全部站稳；
* 4 个方向演完后会自动进入 **自由互动模式**（窗口不关闭）：在 3D 画面里**双击不倒翁选中它**，按住 **`Ctrl` + 鼠标右键拖动** 即可施加外力随便把它推倒，松手看它自动爬起来！

### 确认满意后，一键导出纯 C 神经网络头文件

```bash
# 仍在 local_rl/ 目录执行
python verify_and_export.py --model models/my_selfrising_ppo.zip --export --no-viewer
```

这会生成 `local_rl/policy_network_mine.h`，里面包含全部浮点权重和 `forward_policy()` 前向推理函数。

---

## 6. 第三部分：本地实物部署（Sim-to-Real）—— 装进真机无线运行

先从 `local_rl/` **退回项目根目录**：

```bash
cd ..
```

### 6.0 极其重要：先备份你的出厂固件！（零风险退路）

在烧录任何自定义代码之前，先把底板电源开关拨到 `OFF`，插上 Type-C 线，先确认串口与芯片信息，再将整片 4MB 出厂 Flash 完整备份到本地（约 17 秒）：

```bash
# 1) 确认串口与 Flash 大小（应显示 ESP32-S3, Detected flash size: 4MB）
.venv/bin/esptool --port /dev/ttyACM0 flash-id

# 2) 完整备份 4MB 出厂固件到本地文件
.venv/bin/esptool --port /dev/ttyACM0 --baud 921600 read-flash 0x0 0x400000 backup_esp32s3_factory_4MB.bin
```

> **随时恢复原厂固件的一键命令**（在项目根目录执行）：
> ```bash
> .venv/bin/esptool --port /dev/ttyACM0 --baud 921600 write-flash 0x0 backup_esp32s3_factory_4MB.bin
> ```

### 6.1 放入你训好的大脑，一键编译并烧录

```bash
# 1) 在项目根目录，把你刚导出的策略头文件覆盖进固件工程
cp local_rl/policy_network_mine.h local_firmware/include/policy_network.h

# 2) 进入固件目录，编译并烧录到 ESP32-S3
#    （首次编译会自动下载 ESP32-S3 工具链，约 2~5 分钟；之后增量烧录仅需约 7 秒）
cd local_firmware
../.venv/bin/pio run -t upload
```

> 如果你的串口不是 `/dev/ttyACM0`，可显式指定端口烧录：
> ```bash
> ../.venv/bin/pio run -t upload --upload-port /dev/ttyACM1
> ```
> 烧录后固件默认处于安全待机模式（`autoGetup=OFF`），不会突然甩动舵机。

### 6.2 串口体检与双轴校准

在 `local_firmware/` 目录下打开本地串口控制脚本：

```bash
# 方式 1：进入交互式串口终端（推荐，像聊天一样逐条输入命令）
../.venv/bin/python cli.py

# 方式 2：也可以单条命令行直接发送（无需进入交互模式）
../.venv/bin/python cli.py "status"
```

先输入 `status` 检查硬件是否就绪（正常应显示 `BMI160 : READY | SDA=GPIO8 SCL=GPIO7 addr=0x69 yaw=90 deg`）。

然后把底板 `ON/OFF` 开关拨到 **`ON`** 给舵机供电，核对下面 **两条极简物理对齐口诀**（确保真机坐标系与仿真 100% 一致）：

1. **检查底部舵机 A0（`roll` 轴）**：
   * 输入 `s0 35`，观察底部摆杆弯向哪一侧；
   * 顺着那一侧把整个机器人放倒 90°，输入 `status`，确认 `roll` 读数为 **正值（约 `+85° ~ +90°`）**；
   * 若弯向反了，输入 `inv0` 翻转方向；若 `roll/pitch` 轴整体转了 90°，用 `yaw 0/90/180/270` 调整。
2. **检查顶部舵机 A1（`pitch` 轴）**：
   * 先输入 `zero` 回中，再输入 `s1 35`，观察顶部白杆弯向哪一侧；
   * 顺着那一侧把机器人放倒 90°，输入 `status`，确认 `pitch` 读数为 **正值（约 `+85° ~ +90°`）**；
   * 若方向相反，输入 `inv1` 翻转。
3. **微调中位（可选）**：
   * 输入 `zero` 后如果某根杆没完全垂直，可用 `off0 <微秒>` / `off1 <微秒>`（例如 `off0 20`）微调中位，直到目测笔直。

#### `cli.py` 常用串口命令速查

| 命令 | 作用 |
| :--- | :--- |
| `status` | 查看 BMI160 引脚、加速度、当前 `roll/pitch`、舵机配置与运行模式 |
| `imu` | 开关 10 Hz 实时姿态与动作遥测流 |
| `zero` | 两只舵机回到 `0°` 中位 |
| `s0 <角度>` / `s1 <角度>` | 手动点动底部 A0 / 顶部 A1 舵机（`-90 ~ +90`） |
| `inv0` / `inv1` | 翻转 A0 / A1 舵机正反向 |
| `off0 <us>` / `off1 <us>` | 微调 A0 / A1 中位脉宽偏移（`-300 ~ +300 us`） |
| `span <us>` | 设置 `±90°` 对应的半行程脉宽（默认 `1000`，即 `500~2500 us`） |
| `yaw <0\|90\|180\|270>` | 调整 BMI160 相对机身的安装旋转角 |
| `calgyro` | 静止状态下重新校准陀螺仪零偏 |
| `getup` | 立即手动触发一次强化学习起立测试 |
| `auto on` / `auto off` | 开启 / 关闭「倒地 0.3 秒后自动起立」 |
| `stop` | 紧急停止起立并关闭自动模式 |
| `save` | 将所有校准参数与 `auto` 开关永久保存到 ESP32-S3 Flash (NVS) |

### 6.3 现场测试 & 开启纯电池无线自动起立！

1. 给桌面四周留出约 20 cm 空间，将机器人放倒在桌上，输入 **`getup`**，亲眼看它 1~2 秒内自动撑地站直！
2. 前、后、左、右 4 个方向都测试通过后，依次输入：
   ```text
   auto on
   save
   ```
3. 退出 `cli.py`（`Ctrl+C`），**直接拔掉 Type-C 数据线**！
4. 之后每次玩耍：将机器人直立放稳 → 拨开底板 `ON` 开关并静置 **0.5 秒**等待陀螺仪去零偏 → 随便往哪个方向推倒，它都会自动站起来！

---

## 7. 常见踩坑与排错宝典

### Q1：为什么前面 3 个方向都能起来，唯独 `-pitch`（后倒）时舵机一动不动？
* **原因**：原版训练环境 `quat_to_roll_pitch()` 使用标准欧拉角定义。当机器人向 `-pitch` 倒过 `-90°` 时，标准欧拉角的 `roll` 会跳变到 `±180°`。如果你把姿态公式改成强制把 `roll` 压回 `0°`，就会刚好撞进神经网络的一个不动点死区。
* **解决**：本固件 `local_firmware/src/main.cpp` 已严格对齐训练时的欧拉角定义，并在 `±90°` 附近加入了流域保护，彻底解决 `-pitch` 死锁。

### Q2：ESP32-S3 在 Linux 下用 `pyserial` 连串口时老是卡死或 `Write timeout`？
* **原因**：ESP32-S3 使用原生 USB-Serial/JTAG（`HWCDC`）。Linux 默认打开/关闭串口时会翻转 `DTR/RTS`，容易把芯片误拉进 ROM 下载模式（`waiting for download`）；此外未接终端时 `Serial.print()` 默认可能阻塞。
* **解决**：
  1. 固件 `setup()` 中调用了 `Serial.setTxTimeoutMs(0)`，保证即使脱离 USB 纯电池运行也绝不阻塞；
  2. 电脑端请直接使用仓库里的 `local_firmware/cli.py`（已配置 `dtr=False, rts=False`），不要随意用会拉扯流控线的脚本打开串口。

### Q3：斜 45° 倒地或者在很光滑的桌面上偶尔起不来？
* **原因**：
  1. 桌面太滑（如玻璃/烤漆桌）导致白杆撑地打滑，垫一张鼠标垫或普通纸即可明显改善；
  2. 本基础教程只练了 4 个正交倒地方向，且仿真模型用的是原版红底座尺寸和重心（与黑色大底板+电池存在一定 Sim2Real 差距）。
* **解决**：见下方「进阶玩法」，直接在本地改 `env.py` 与 `robo1.xml` 重新训练即可彻底攻克！

---

## 8. 进阶玩法

打通上述闭环后，只需在现有工程上改几行代码就能解锁更高阶的机器人强化学习实验：

1. **360° 全方向起立 + 域随机化（Domain Randomization）**：
   * 在 `local_rl/env.py` 的 `reset()` 中，把固定 4 方向改成随机偏航/斜角倒地，并随机扰动桌面摩擦系数 `model.geom_friction` 和底座质量 `model.body_mass`，重新训练即可显著提升斜角和光滑桌面的成功率。
2. **真实物理参数对齐**：
   * 用电子秤称出你手里黑底板 + 电池 + ESP32-S3 的真实质量，修改 `local_rl/model/robo1.xml` 中 `foot` 的 `mass` 和碰撞尺寸再重训，减小 Sim2Real 差距。
3. **纯 PPO 从零盲训**：
   * 尝试不跑 BC（`--bc-epochs 0 --ppo-steps 500000`），看 AI 如何在完全没有人类示范的情况下从零摸索出意想不到的起立动作。

---

## 9. 来源与致谢

* 机器人原始结构、起立参考动作与基础强化学习环境源于 **[HomeMadeGarbage / SelfRisingRobot (poco)](https://github.com/homemadegarbage/SelfRisingRobot)**。
* 低成本 MG90S 套件适配与社区推广源于 **[Deng-ge-open-source / RL_SelfRisingRobot_StackForce](https://github.com/Deng-ge-open-source/RL_SelfRisingRobot_StackForce)**。
* 本项目在其基础上提供完全离线、纯本地化的开源 ESP32-S3（BMI160 + GPIO5/6）固件与均衡 BC → PPO 本地训练工具链，仅供学习与交流使用。
