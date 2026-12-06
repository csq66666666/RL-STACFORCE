"""
第 2 步（本地 3D 仿真验证）+ 第 3 步衔接（导出 ESP32-S3 可用的 policy_network.h）
用法:
  1) 3D 仿真验货:
     python verify_and_export.py --model models/my_selfrising_ppo.zip
  2) 确认 4 个方向都满意后，导出 C 头文件:
     python verify_and_export.py --model models/my_selfrising_ppo.zip --export
"""
import argparse
import os
import time
from pathlib import Path
import numpy as np
import mujoco.viewer
from stable_baselines3 import PPO

from env import SelfRisingEnv, POSE_NAMES


def export_to_c_header(model: PPO, out_path: Path):
    """把 Stable-Baselines3 的 (4->64 tanh->64 tanh->2) 权重直接导出为 ESP32 固件头文件"""
    sd = model.policy.state_dict()
    w0 = sd["mlp_extractor.policy_net.0.weight"].cpu().numpy()
    b0 = sd["mlp_extractor.policy_net.0.bias"].cpu().numpy()
    w1 = sd["mlp_extractor.policy_net.2.weight"].cpu().numpy()
    b1 = sd["mlp_extractor.policy_net.2.bias"].cpu().numpy()
    w2 = sd["action_net.weight"].cpu().numpy()
    b2 = sd["action_net.bias"].cpu().numpy()

    def fmt_1d(name, arr):
        vals = ", ".join(f"{float(v):.8f}" for v in arr)
        return f"static const float {name}[{len(arr)}] = {{\n{vals}}};\n"

    def fmt_2d(name, arr):
        rows = []
        for r in arr:
            rows.append("    {" + ", ".join(f"{float(v):.8f}" for v in r) + "},")
        return f"static const float {name}[{arr.shape[0]}][{arr.shape[1]}] = {{\n" + "\n".join(rows) + "\n};\n"

    code = f"""// Auto-generated local RL Policy (4 -> 64 tanh -> 64 tanh -> 2)
#pragma once

#define OBS_DIM 4
#define ACTION_DIM 2

{fmt_2d("mlp_extractor_policy_net_0_weight_weight", w0)}
{fmt_1d("mlp_extractor_policy_net_0_bias_bias", b0)}
{fmt_2d("mlp_extractor_policy_net_2_weight_weight", w1)}
{fmt_1d("mlp_extractor_policy_net_2_bias_bias", b1)}
{fmt_2d("action_net_weight_weight", w2)}
{fmt_1d("action_net_bias_bias", b2)}
#include <math.h>

static inline float tanhf_fast(float x) {{ return tanhf(x); }}

static inline void forward_policy(const float input[], float output[]) {{
    static float layer0[64];
    for (int i = 0; i < 64; i++) {{
        float s = mlp_extractor_policy_net_0_bias_bias[i];
        for (int j = 0; j < 4; j++) s += mlp_extractor_policy_net_0_weight_weight[i][j] * input[j];
        layer0[i] = tanhf_fast(s);
    }}
    static float layer1[64];
    for (int i = 0; i < 64; i++) {{
        float s = mlp_extractor_policy_net_2_bias_bias[i];
        for (int j = 0; j < 64; j++) s += mlp_extractor_policy_net_2_weight_weight[i][j] * layer0[j];
        layer1[i] = tanhf_fast(s);
    }}
    for (int i = 0; i < 2; i++) {{
        float s = action_net_bias_bias[i];
        for (int j = 0; j < 64; j++) s += action_net_weight_weight[i][j] * layer1[j];
        output[i] = s;
    }}
}}
"""
    out_path.write_text(code, encoding="utf-8")
    print(f"\n[导出成功] 已生成纯 C 策略头文件: {out_path}")
    print("要部署到你手里的 ESP32-S3 真机，只需把该文件覆盖到 local_firmware/include/policy_network.h 再编译烧录！")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/my_selfrising_ppo.zip")
    parser.add_argument("--export", action="store_true", help="导出为 policy_network_mine.h")
    parser.add_argument("--no-viewer", action="store_true", help="仅导出，不打开 3D 窗口")
    args = parser.parse_args()

    model_path = Path(args.model)
    model = PPO.load(str(model_path), device="cpu")

    if args.export:
        out_h = Path(__file__).resolve().parent / "policy_network_mine.h"
        export_to_c_header(model, out_h)
        if args.no_viewer:
            return

    env = SelfRisingEnv()
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        for pose in POSE_NAMES:
            if not viewer.is_running():
                break
            obs, _ = env.reset(options={"pose": pose})
            total_r = 0.0
            print(f"\n=== [Sim-to-Sim 验货] 测试你自己训的模型: {pose} ===")
            for step in range(env.max_steps):
                if not viewer.is_running():
                    break
                act, _ = model.predict(obs, deterministic=True)
                obs, r, terminated, truncated, info = env.step(act)
                total_r += r
                viewer.sync()
                time.sleep(0.02)
                if terminated:
                    print(f"  >>> {pose} 站稳通关！耗时 {step * 0.02:.2f}s，累计奖励 {total_r:.1f}")
                    time.sleep(0.6)
                    break
                if truncated:
                    print(f"  >>> {pose} 超时未站稳 (最高直立度 {info['upright']:.2f})")
                    break

        if viewer.is_running():
            print("\n=== 4 个方向验货完成！现在进入自由互动模式：按住 Ctrl+鼠标右键 随便推倒它玩，关闭窗口即可退出 ===")
            obs, _ = env.reset(options={"pose": "roll_pos"})
            # 放回直立状态方便手动推倒
            env.data.qpos[0:3] = [0.0, 0.0, 0.08]
            env.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            env.data.qvel[:] = 0.0
            env.target[:] = 0.0
            env.data.ctrl[:] = 0.0
            import mujoco as _mj
            _mj.mj_forward(env.model, env.data)
            in_getup = False
            fall_ticks = 0
            up_ticks = 0
            while viewer.is_running():
                obs = env._get_obs()
                roll, pitch = float(obs[0]), float(obs[1])
                fallen = abs(roll) > 0.75 or abs(pitch) > 0.75
                upright = abs(roll) < 0.25 and abs(pitch) < 0.25
                if not in_getup:
                    if fallen:
                        fall_ticks += 1
                        if fall_ticks >= 15:
                            in_getup = True
                            fall_ticks = 0
                            up_ticks = 0
                    else:
                        fall_ticks = 0
                    act = np.clip((np.zeros(2) - env.target) / env.target_delta, -1.0, 1.0)
                else:
                    act, _ = model.predict(obs, deterministic=True)
                    if upright:
                        up_ticks += 1
                        if up_ticks >= 35:
                            in_getup = False
                            up_ticks = 0
                    else:
                        up_ticks = 0
                env.step(act)
                viewer.sync()
                time.sleep(0.02)

    os._exit(0)


if __name__ == "__main__":
    main()
