"""
人类示范动作编辑器 & 预览器
你可以直接修改下面 DEMO_WAYPOINTS 里的角度（单位：度 °，范围 -89 ~ +89）和每段耗时！

常用命令:
  python preview_demo.py --pose roll_pos          # 只测试你正在改的 roll_pos，演完保留窗口
  python preview_demo.py --pose roll_pos --slow 2 # 2 倍慢放看细节
  python preview_demo.py                          # 依次验收全部 4 个方向
"""
import argparse
import os
import time
import numpy as np
import mujoco.viewer
from env import SelfRisingEnv, POSE_NAMES


def deg(a0: float, a1: float) -> list[float]:
    """把 [底部舵机角度°, 顶部舵机角度°] 转成弧度"""
    return [float(np.deg2rad(a0)), float(np.deg2rad(a1))]


# ==============================================================================
# 你可以在这里亲手修改或设计自己的起立动作！(每个 deg(底部A0°, 顶部A1°) 是一个关键帧)
# ==============================================================================
RAMP_SECONDS = 0.35  # 每两个关键帧之间的过渡时间（秒），越小甩得越猛，越大越轻柔

DEMO_WAYPOINTS = {
    "roll_pos":  np.array([deg( 87.4,  85.0), deg( 88.8,   4.0), deg(0, 0)]),
    "roll_neg":  np.array([deg(-88.8, -88.8), deg(-88.8,   0.0), deg(0, 0)]),
    "pitch_pos": np.array([deg( 53.3,  85.3), deg( 85.3,  84.4), deg( 79.9,  76.1), deg( 12.9,  57.2), deg(0, 0)]),
    "pitch_neg": np.array([deg( 14.3, -66.0), deg( 83.8, -76.9), deg( 59.7,  58.2), deg(  1.4,  82.3), deg(0, 0)]),
}


def build_target_schedule(sequence: np.ndarray, frame_skip: int = 20, ramp_sim_steps: int | None = None):
    """把关键帧展开成 50Hz 的平滑目标角序列"""
    if ramp_sim_steps is None:
        ramp_sim_steps = max(20, int(round(RAMP_SECONDS * 1000)))
    targets = []
    prev = np.zeros(2, dtype=np.float64)
    for wp in sequence:
        for i in range(ramp_sim_steps):
            t = (i + 1) / ramp_sim_steps
            ctrl = (1.0 - t) * prev + t * wp
            if i % frame_skip == frame_skip - 1:
                targets.append(ctrl.copy())
        prev = wp
    for _ in range(120):
        targets.append(np.zeros(2, dtype=np.float64))
    return targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pose", choices=("all",) + POSE_NAMES, default="all", help="测试单个方向或全部")
    parser.add_argument("--slow", type=float, default=1.0, help="慢放倍数，例如 2 表示 2 倍慢放")
    args = parser.parse_args()

    poses = POSE_NAMES if args.pose == "all" else (args.pose,)
    env = SelfRisingEnv()

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        for pose in poses:
            if not viewer.is_running():
                break
            obs, _ = env.reset(options={"pose": pose})
            schedule = build_target_schedule(DEMO_WAYPOINTS[pose], env.frame_skip)
            total_reward = 0.0
            best_upright = -1.0
            passed = False
            last_info = {}
            print(f"\n=== 测试示范动作: {pose} (共 {len(DEMO_WAYPOINTS[pose])} 个关键帧, 每段 {RAMP_SECONDS}s) ===")

            for step, desired_target in enumerate(schedule):
                if not viewer.is_running():
                    break
                act = np.clip((desired_target - env.target) / env.target_delta, -1.0, 1.0)
                obs, reward, terminated, truncated, info = env.step(act)
                total_reward += reward
                best_upright = max(best_upright, info["upright"])
                last_info = info

                viewer.sync()
                time.sleep(0.02 * args.slow)

                if step % 20 == 0 or terminated:
                    print(
                        f"  t={step*0.02:4.2f}s | roll={np.rad2deg(obs[0]):+6.1f}° pitch={np.rad2deg(obs[1]):+6.1f}° "
                        f"| upright={info['upright']:+.2f} | r={reward:+.2f}"
                    )
                if terminated:
                    passed = True
                    print(f"  [PASS] {pose} 站稳通关！耗时 {step * 0.02:.2f}s，累计奖励 {total_reward:.1f}")
                    break

            if not passed:
                print(
                    f"  [FAIL] {pose} 未通关！最高直立度={best_upright:.2f} "
                    f"(需要 >0.95 且回中保持 1s)，最终 roll={np.rad2deg(obs[0]):.1f}° pitch={np.rad2deg(obs[1]):.1f}°"
                )

            if args.pose != "all":
                print("\n（单方向模式：窗口保持打开，你可以按 Ctrl+鼠标右键 拖它玩；在终端按回车键结束）")
                input()

    os._exit(0)


if __name__ == "__main__":
    main()
