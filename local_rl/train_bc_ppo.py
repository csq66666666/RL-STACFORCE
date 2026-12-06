"""
本地训练脚本：第 1 阶段 均衡 BC 模仿学习热身 (+ 自动 DAgger 纠偏) -> 第 2 阶段 PPO 强化学习微调
用法:
  python train_bc_ppo.py --bc-epochs 2000 --ppo-steps 30000
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import mujoco
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from env import SelfRisingEnv, FALLEN_POSES, POSE_NAMES, roll_pitch_to_quat
from preview_demo import DEMO_WAYPOINTS, build_target_schedule


def reset_with_offset(env: SelfRisingEnv, pose: str, d_roll_deg: float = 0.0, d_pitch_deg: float = 0.0):
    r0, p0 = FALLEN_POSES[pose]
    r = r0 + np.deg2rad(d_roll_deg)
    p = p0 + np.deg2rad(d_pitch_deg)
    env.data.qpos[:] = 0.0
    env.data.qvel[:] = 0.0
    env.data.qpos[0:3] = [0.0, 0.0, 0.08]
    env.data.qpos[3:7] = roll_pitch_to_quat(r, p)
    env.target[:] = 0.0
    env.data.ctrl[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    for _ in range(200):
        env.data.ctrl[:] = 0.0
        mujoco.mj_step(env.model, env.data)
    env.step_count = 0
    env.success_count = 0
    env.prev_upright = env._upright()
    env.current_pose = pose
    return env._get_obs()


def collect_balanced_demos():
    """收集 4 个方向的无冲突标准示范，并按方向做权重均衡（每个方向权重相等）"""
    env = SelfRisingEnv()
    obs_l, act_l, w_l = [], [], []
    for pose in POSE_NAMES:
        sch = build_target_schedule(DEMO_WAYPOINTS[pose], env.frame_skip)
        obs = reset_with_offset(env, pose)
        p_obs, p_act = [], []
        for desired_target in sch:
            act = np.clip((desired_target - env.target) / env.target_delta, -1.0, 1.0).astype(np.float32)
            p_obs.append(obs.copy())
            p_act.append(act.copy())
            obs, _, terminated, truncated, _ = env.step(act)
            if terminated or truncated:
                break
        pw = 1.0 / max(1, len(p_obs))
        obs_l.extend(p_obs)
        act_l.extend(p_act)
        w_l.extend([pw] * len(p_obs))
    return obs_l, act_l, w_l


def evaluate_4_poses(model: PPO, verbose: bool = True):
    """无图形界面快速评测 4 个正方向是否全部通关、耗时与总分"""
    env = SelfRisingEnv()
    passed_cnt = 0
    total_score = 0.0
    if verbose:
        print("\n--- 4 方向快速评测 ---")
    for pose in POSE_NAMES:
        obs, _ = env.reset(options={"pose": pose})
        ep_r = 0.0
        best_up = -1.0
        ok = False
        steps = 0
        for s in range(env.max_steps):
            act, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, info = env.step(act)
            ep_r += r
            best_up = max(best_up, info["upright"])
            steps = s + 1
            if terminated:
                ok = True
                break
            if truncated:
                break
        if ok:
            passed_cnt += 1
        total_score += ep_r
        if verbose:
            mark = "PASS" if ok else "FAIL"
            print(f"  {pose:10s}: [{mark}] | 耗时 {steps*0.02:4.2f}s | 最高直立度 {best_up:.3f} | 总分 {ep_r:6.1f}")
    if verbose:
        print(f"--- 通关率: {passed_cnt}/4 | 四方向平均分: {total_score/4.0:.1f} ---\n")
    return passed_cnt, total_score / 4.0


class BestModelCallback(BaseCallback):
    """在 PPO 训练期间定期评测 4 方向，自动保存通关率最高、平均分最高的最佳模型"""
    def __init__(self, save_path: Path, eval_freq: int = 4096, init_passed: int = 0, init_score: float = -1e9):
        super().__init__()
        self.save_path = save_path
        self.eval_freq = eval_freq
        self.best_passed = init_passed
        self.best_score = init_score
        self.last_eval = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_eval >= self.eval_freq:
            self.last_eval = self.num_timesteps
            passed, avg_score = evaluate_4_poses(self.model, verbose=False)
            if (passed > self.best_passed) or (passed == self.best_passed and avg_score > self.best_score):
                self.best_passed = passed
                self.best_score = avg_score
                self.model.save(str(self.save_path))
                print(f"  [新纪录 @ {self.num_timesteps}步] 通关率 {passed}/4 | 平均分 {avg_score:.1f} -> 已保存最佳模型")
        return True


def train_bc(model: PPO, epochs: int, lr: float):
    """阶段 1：均衡权重 BC + 自动 DAgger 纠偏，确保在进 PPO 前就达到 4/4 通关"""
    obs_l, act_l, w_l = collect_balanced_demos()
    device = model.device
    policy = model.policy
    policy.train()

    env = SelfRisingEnv()
    for rnd in range(3):
        obs_t = torch.as_tensor(np.asarray(obs_l, dtype=np.float32), device=device)
        act_t = torch.as_tensor(np.asarray(act_l, dtype=np.float32), device=device)
        w_t = torch.as_tensor(np.asarray(w_l, dtype=np.float32), device=device).unsqueeze(1)
        w_t = w_t / w_t.sum()

        cur_epochs = epochs if rnd == 0 else max(600, epochs // 2)
        cur_lr = lr if rnd == 0 else lr * 0.4
        opt = torch.optim.Adam(policy.parameters(), lr=cur_lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cur_epochs, eta_min=1e-4)

        print(f"[阶段 1: BC 模仿学习 第 {rnd+1} 轮] 样本={len(obs_l)}，训练 {cur_epochs} 轮...")
        for ep in range(1, cur_epochs + 1):
            pred = policy.get_distribution(obs_t).distribution.mean
            loss = torch.sum(w_t * (pred - act_t) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if ep == 1 or ep % max(1, cur_epochs // 5) == 0 or ep == cur_epochs:
                print(f"  BC epoch {ep:4d}/{cur_epochs} | weighted MSE = {float(loss.detach()):.6f}")

        passed, avg_score = evaluate_4_poses(model, verbose=True)
        if passed == 4:
            break

        # 若有方向未过，自动执行一轮 DAgger：采集当前策略偏离后的专家纠偏标签
        print("  [DAgger 纠偏] 采集当前策略偏离状态下的专家动作，进行下一轮 BC...")
        for pose in POSE_NAMES:
            sch = build_target_schedule(DEMO_WAYPOINTS[pose], env.frame_skip)
            obs, _ = env.reset(options={"pose": pose})
            for dt in sch:
                expert_act = np.clip((dt - env.target) / env.target_delta, -1.0, 1.0).astype(np.float32)
                obs_l.append(obs.copy())
                act_l.append(expert_act)
                w_l.append(1.0 / len(sch))
                pol_act, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, _ = env.step(pol_act)
                if terminated or truncated:
                    break

    # 将初始探索标准差设小，避免 PPO 第一步把 BC 学好的策略冲坏
    with torch.no_grad():
        policy.log_std.fill_(-2.5)  # std ≈ 0.08


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bc-epochs", type=int, default=2000, help="BC 模仿学习轮数")
    parser.add_argument("--bc-lr", type=float, default=3e-3, help="BC 初始学习率 (带余弦退火)")
    parser.add_argument("--ppo-steps", type=int, default=30000, help="PPO 强化学习微调步数 (设 0 则只跑 BC)")
    parser.add_argument("--ppo-lr", type=float, default=5e-5, help="PPO 微调学习率")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "models"
    out_dir.mkdir(exist_ok=True)

    vec_env = DummyVecEnv([lambda: SelfRisingEnv()])
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=args.ppo_lr,
        n_steps=1024,
        batch_size=128,
        n_epochs=4,
        gamma=0.99,
        clip_range=0.1,
        ent_coef=0.0,
        policy_kwargs=dict(net_arch=[64, 64], activation_fn=torch.nn.Tanh),
        device="cpu",
        seed=args.seed,
        verbose=1,
    )

    # ===== 阶段 1：BC 模仿学习热身 =====
    train_bc(model, epochs=args.bc_epochs, lr=args.bc_lr)
    bc_path = out_dir / "bc_warmstart.zip"
    model.save(str(bc_path))
    bc_passed, bc_score = evaluate_4_poses(model, verbose=False)
    print(f"[已保存 BC 模型] {bc_path} (通关 {bc_passed}/4, 平均分 {bc_score:.1f})")

    # ===== 阶段 2：PPO 强化学习微调 =====
    ppo_path = out_dir / "my_selfrising_ppo.zip"
    if args.ppo_steps > 0:
        # 先把 BC 备份为初始最佳，防止 PPO 波动导致退化
        model.save(str(ppo_path))
        cb = BestModelCallback(ppo_path, eval_freq=4096, init_passed=bc_passed, init_score=bc_score)
        print(f"\n[阶段 2: PPO 强化学习微调] 开始按 env.py 的 REWARD_CONFIG 优化 {args.ppo_steps} 步...")
        model.learn(total_timesteps=args.ppo_steps, callback=cb)
        best_model = PPO.load(str(ppo_path), device="cpu")
        print(f"\n[最终最佳 PPO 模型已保存] {ppo_path}")
        evaluate_4_poses(best_model, verbose=True)


if __name__ == "__main__":
    main()
