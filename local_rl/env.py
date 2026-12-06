"""
SelfRising 不倒翁强化学习环境 (Gymnasium + MuJoCo)
与你手里 ESP32-S3 真机的控制接口保持 100% 一致：
  - 观测 (4维): [roll(rad), pitch(rad), last_target0(rad), last_target1(rad)]
  - 动作 (2维): [-1, 1] -> 每 20ms (50Hz) 对舵机目标角做增量更新 (delta = 0.08 rad)
"""
import math
from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


# ==============================================================================
# 你可以自由调整的奖励函数权重（强化学习的“指挥棒”）
# ==============================================================================
REWARD_CONFIG = {
    "upright":          2.0,   # 机身越接近竖直（cos 倾角越接近 1），每步给分越高
    "upright_progress": 8.0,   # 相比上一拍“站得更直了”，给予额外进步奖励
    "tilt_penalty":     0.2,   # 倾角过大扣分
    "servo_zero":       0.5,   # 快站直时鼓励舵机回中 (0 rad)
    "target_zero":      0.2,   # 快站直时鼓励指令目标回中
    "height_penalty":   5.0,   # 快站直时鼓励底座回到正常站立高度
    "smooth_action":    0.005, # 动作过大惩罚（调大 -> 动作更温柔省电；调小 -> 动作更猛）
    "smooth_motion":    0.02,  # 舵机指令剧烈抖动惩罚
    "goal_bonus":       5.0,   # 满足完全站稳条件时的每步大奖（连续 50 步 = 1 秒即通关）
}

# 4 个正交倒地初态（roll, pitch）弧度
FALLEN_POSES = {
    "roll_pos":  ( math.pi / 2.0,  0.0),
    "roll_neg":  (-math.pi / 2.0,  0.0),
    "pitch_pos": ( 0.0,  math.pi / 2.0),
    "pitch_neg": ( 0.0, -math.pi / 2.0),
}
POSE_NAMES = tuple(FALLEN_POSES.keys())


def roll_pitch_to_quat(roll: float, pitch: float) -> np.ndarray:
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    return np.array([cr * cp, sr * cp, cr * sp, -sr * sp], dtype=np.float64)


def quat_to_roll_pitch(q) -> tuple[float, float]:
    """与你 ESP32-S3 固件里 quatToRollPitch() 完全一致的标准欧拉角公式"""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    return roll, pitch


class SelfRisingEnv(gym.Env):
    def __init__(self, xml_path: str | Path | None = None, poses=None):
        super().__init__()
        if xml_path is None:
            xml_path = Path(__file__).resolve().parent / "model" / "robo1.xml"
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)

        self.frame_skip = 20          # 0.001s * 20 = 0.02s (50 Hz，与真机一致)
        self.max_steps = 450          # 最长 9 秒
        self.target_delta = 0.08      # 单步最大角增量 (rad)
        self.target_limit = 1.55      # 舵机限幅 (±88.8°)
        self.poses = list(poses or POSE_NAMES)
        self.current_pose = self.poses[0]

        self.foot_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "foot")
        j1 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "servo1_joint")
        j2 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "servo2_joint")
        self.qpos_s1, self.qpos_s2 = self.model.jnt_qposadr[j1], self.model.jnt_qposadr[j2]
        self.qvel_s1, self.qvel_s2 = self.model.jnt_dofadr[j1], self.model.jnt_dofadr[j2]

        self.standing_height = self._measure_standing_height()

        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=np.array([-math.pi, -math.pi, -1.55, -1.55], dtype=np.float32),
            high=np.array([ math.pi,  math.pi,  1.55,  1.55], dtype=np.float32),
            dtype=np.float32,
        )

        self.step_count = 0
        self.success_count = 0
        self.prev_upright = 0.0
        self.target = np.zeros(2, dtype=np.float64)

    def _measure_standing_height(self) -> float:
        d = mujoco.MjData(self.model)
        d.qpos[0:3] = [0.0, 0.0, 0.08]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(self.model, d)
        for _ in range(200):
            mujoco.mj_step(self.model, d)
        return float(d.xpos[self.foot_id, 2])

    def _upright(self) -> float:
        return float(self.data.xmat[self.foot_id].reshape(3, 3)[2, 2])

    def _get_obs(self) -> np.ndarray:
        roll, pitch = quat_to_roll_pitch(self.data.qpos[3:7])
        return np.array([roll, pitch, self.target[0], self.target[1]], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.success_count = 0

        pose = (options or {}).get("pose")
        if pose is None:
            pose = str(self.np_random.choice(self.poses))
        self.current_pose = pose

        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.qpos[0:3] = [0.0, 0.0, 0.08]
        r, p = FALLEN_POSES[pose]
        self.data.qpos[3:7] = roll_pitch_to_quat(r, p)
        self.target[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        # 先让它在物理引擎里自然落稳到地面上
        for _ in range(200):
            self.data.ctrl[:] = 0.0
            mujoco.mj_step(self.model, self.data)

        self.prev_upright = self._upright()
        return self._get_obs(), {"pose": self.current_pose}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        old_target = self.target.copy()
        self.target = np.clip(self.target + action * self.target_delta,
                              -self.target_limit, self.target_limit)

        for _ in range(self.frame_skip):
            self.data.ctrl[:] = self.target
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        obs = self._get_obs()
        roll, pitch = float(obs[0]), float(obs[1])
        upright = self._upright()
        upright_progress = upright - self.prev_upright
        self.prev_upright = upright

        servo_ang = np.array([self.data.qpos[self.qpos_s1], self.data.qpos[self.qpos_s2]])
        servo_vel = np.array([self.data.qvel[self.qvel_s1], self.data.qvel[self.qvel_s2]])
        height_err = float(self.data.xpos[self.foot_id, 2]) - self.standing_height

        # ---- 计算奖励 ----
        w = REWARD_CONFIG
        stand_gate = float(np.clip((upright - 0.65) / 0.35, 0.0, 1.0))
        reward = (
            w["upright"] * upright
            + w["upright_progress"] * upright_progress
            - w["tilt_penalty"] * (roll * roll + pitch * pitch)
            - stand_gate * w["servo_zero"] * float(np.sum(servo_ang ** 2))
            - stand_gate * w["target_zero"] * float(np.sum(self.target ** 2))
            - stand_gate * w["height_penalty"] * (height_err ** 2)
            - 0.01 * float(np.sum(self.data.qvel[0:6] ** 2))
            - 0.005 * float(np.sum(servo_vel ** 2))
            - w["smooth_action"] * float(np.sum(action ** 2))
            - w["smooth_motion"] * float(np.sum((self.target - old_target) ** 2))
        )

        goal_pose = (
            upright > 0.95
            and abs(roll) < 0.25
            and abs(pitch) < 0.25
            and np.max(np.abs(servo_ang)) < 0.12
            and abs(height_err) < 0.02
            and np.linalg.norm(self.data.qvel[0:6]) < 0.25
        )
        if goal_pose:
            self.success_count += 1
            reward += w["goal_bonus"]
        else:
            self.success_count = 0

        terminated = self.success_count >= 50
        if terminated:
            reward += 400.0  # 通关终极奖励：永远比拖时间磨蹭分高！
        reward -= 0.5        # 每拖延一步扣 0.5 分，逼着 AI 尽快站起来
        truncated = self.step_count >= self.max_steps
        info = {
            "pose": self.current_pose,
            "upright": upright,
            "goal_pose": goal_pose,
            "success": terminated,
        }
        return obs, float(reward), terminated, truncated, info
