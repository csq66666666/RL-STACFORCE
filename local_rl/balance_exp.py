"""
玩法 2：抗推「不倒翁护体」(Push Recovery —— 纯 PPO 从零训练)
训练期间每隔 ~1.5 秒用随机外力推它一下，逼着它学会瞬间反向甩臂产生反作用力矩稳住机身不倒！
注意：这里引入了 BMI160 自带的陀螺仪角速度 (gx, gy)，观测从 4 维升级为 6 维：
  obs = [roll, pitch, gx, gy, t0, t1]

用法:
  1) 训练 (约 40 秒):
     python balance_exp.py train --steps 100000
  2) 3D 窗口亲自推它测试抗推能力 (按住 Ctrl + 鼠标右键推它!):
     python balance_exp.py play
"""
import argparse
import math
import os
import time
from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco.viewer
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

from env import quat_to_roll_pitch


BALANCE_REWARD = {
    "alive":       1.5,    # 每坚持站稳一拍就给分
    "upright":     2.0,    # 越接近垂直分越高
    "tilt_cost":  -2.0,    # 歪斜惩罚
    "angvel_cost": -0.05,  # 机身剧烈晃动惩罚
    "center_cost": -2.0,   # 重罚平时偷懒“扎马步”，逼着它平时站直、只在被推瞬间甩臂自救！
    "action_cost": -0.02,  # 平滑动作
    "fall_penalty": -40.0, # 摔倒扣大分
}


class PushBalanceEnv(gym.Env):
    def __init__(self, xml_path: str | Path | None = None, enable_random_push: bool = True):
        super().__init__()
        if xml_path is None:
            xml_path = Path(__file__).resolve().parent / "model" / "robo1.xml"
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)

        self.frame_skip = 20          # 50 Hz
        self.max_steps = 400          # 每局 8 秒
        self.target_delta = 0.12      # 抗推需要更快的瞬时反应速度
        self.target_limit = 1.55
        self.enable_random_push = enable_random_push

        self.foot_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "foot")
        self.arm2_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "arm2")

        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=np.array([-math.pi, -math.pi, -20.0, -20.0, -1.55, -1.55], dtype=np.float32),
            high=np.array([ math.pi,  math.pi,  20.0,  20.0,  1.55,  1.55], dtype=np.float32),
            dtype=np.float32,
        )
        self.target = np.zeros(2, dtype=np.float64)
        self.step_count = 0
        self.push_timer = 0
        self.push_steps_left = 0
        self.push_force = np.zeros(3, dtype=np.float64)

    def _get_obs(self) -> np.ndarray:
        r, p = quat_to_roll_pitch(self.data.qpos[3:7])
        # free joint qvel[3:6] 为机身角速度 (rad/s)
        gx, gy = float(self.data.qvel[3]), float(self.data.qvel[4])
        return np.array([r, p, gx, gy, self.target[0], self.target[1]], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.push_timer = int(self.np_random.integers(25, 60))
        self.push_steps_left = 0
        self.push_force[:] = 0.0

        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        self.data.qpos[0:3] = [0.0, 0.0, 0.08]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.target[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        for _ in range(100):
            mujoco.mj_step(self.model, self.data)
        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.target = np.clip(self.target + action * self.target_delta,
                              -self.target_limit, self.target_limit)

        # 随机周期性外力推搡（仅在训练/自动测试时改写 xfrc_applied，play 模式下保留用户的鼠标推力！）
        if self.enable_random_push:
            self.data.xfrc_applied[:] = 0.0
            if self.push_steps_left > 0:
                self.data.xfrc_applied[self.arm2_id, 0:3] = self.push_force
                self.push_steps_left -= 1
            else:
                self.push_timer -= 1
                if self.push_timer <= 0:
                    angle = float(self.np_random.uniform(0.0, 2.0 * math.pi))
                    mag = float(self.np_random.uniform(0.25, 0.55))  # 0.25 ~ 0.55 N 短促推力
                    self.push_force = np.array([mag * math.cos(angle), mag * math.sin(angle), 0.0])
                    self.push_steps_left = 4  # 持续 0.08 秒
                    self.push_timer = int(self.np_random.integers(50, 95))

        for _ in range(self.frame_skip):
            self.data.ctrl[:] = self.target
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        obs = self._get_obs()
        r, p, gx, gy = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3])
        upright = float(self.data.xmat[self.foot_id].reshape(3, 3)[2, 2])
        fallen = upright < 0.45

        w = BALANCE_REWARD
        reward = (
            w["alive"]
            + w["upright"] * upright
            + w["tilt_cost"] * (r * r + p * p)
            + w["angvel_cost"] * (gx * gx + gy * gy)
            + w["center_cost"] * float(np.sum(self.target ** 2))
            + w["action_cost"] * float(np.sum(action ** 2))
        )
        if fallen:
            reward += w["fall_penalty"]

        terminated = fallen
        truncated = self.step_count >= self.max_steps
        return obs, float(reward), terminated, truncated, {"upright": upright}


def make_env():
    return PushBalanceEnv(enable_random_push=True)


def cmd_train(steps: int, n_envs: int):
    out_dir = Path(__file__).resolve().parent / "models"
    out_dir.mkdir(exist_ok=True)
    save_path = out_dir / "my_balance_ppo.zip"

    vec_env = SubprocVecEnv([make_env for _ in range(n_envs)]) if n_envs > 1 else DummyVecEnv([make_env])
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        policy_kwargs=dict(net_arch=[64, 64], activation_fn=torch.nn.Tanh),
        device="cpu",
        verbose=1,
    )
    print(f"[纯 PPO 训练抗推护体] 并行环境={n_envs}，总步数={steps}...")
    model.learn(total_timesteps=steps)
    model.save(str(save_path))
    vec_env.close()

    # 评测 1：无推力时是否笔直站立（验证没有偷懒扎马步）
    env_idle = PushBalanceEnv(enable_random_push=False)
    obs, _ = env_idle.reset(seed=0)
    max_idle_deg = 0.0
    for _ in range(150):
        act, _ = model.predict(obs, deterministic=True)
        obs, _, _, _, _ = env_idle.step(act)
        max_idle_deg = max(max_idle_deg, float(np.rad2deg(np.max(np.abs(env_idle.target)))))

    # 评测 2：连续扛 10 局随机推搡的平均坚持秒数
    env = PushBalanceEnv(enable_random_push=True)
    surv_s = []
    for ep in range(10):
        obs, _ = env.reset(seed=100 + ep)
        for s in range(env.max_steps):
            act, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(act)
            if term or trunc:
                surv_s.append((s + 1) * 0.02)
                break
    print(f"\n[训练完成] 已保存到 {save_path}")
    print(f">>> 无人推时最大舵机偏角: {max_idle_deg:.1f}° (越小说明站得越笔直)")
    print(f">>> 10 局随机推搡测试，平均扛住时长: {np.mean(surv_s):.2f}s / 8.00s")


def cmd_play(model_path: str):
    model = PPO.load(model_path, device="cpu")
    env = PushBalanceEnv(enable_random_push=False)
    obs, _ = env.reset()
    print("=== 抗推 3D 互动模式：双击机身，按住 Ctrl+鼠标右键 轻轻戳它，看它怎么甩臂救自己！ ===")
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            act, _ = model.predict(obs, deterministic=True)
            obs, _, term, _, info = env.step(act)
            if term:
                print("  [被推倒了！0.8 秒后自动扶正继续...]")
                time.sleep(0.8)
                obs, _ = env.reset()
            viewer.sync()
            time.sleep(0.02)
    os._exit(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("train", "play"))
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--model", type=str, default="models/my_balance_ppo.zip")
    args = parser.parse_args()

    if args.mode == "train":
        cmd_train(args.steps, args.envs)
    else:
        cmd_play(args.model)


if __name__ == "__main__":
    main()
