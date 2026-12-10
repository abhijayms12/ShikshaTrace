"""Train and compare PPO, DQN, A2C and simple PathForge baselines.

Run from the repository root: ``python -m ml.pathforge.train``.
The SB3 zip, CSV summary and episode learning curves are written to this folder.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np

from ml.pathforge.env import CBSEStudentEnv, MAX_EPISODE_STEPS, NUM_CONCEPTS

OUT = Path(__file__).resolve().parent


def _deps():
    try:
        from stable_baselines3 import A2C, DQN, PPO
    except ImportError as exc:
        raise SystemExit("Install PathForge training dependencies: pip install -r ml/pathforge/requirements.txt") from exc
    return PPO, DQN, A2C


def _rollout(policy, seed: int, affect_blind: bool = False):
    env = CBSEStudentEnv(seed=seed, mask_affect=affect_blind)
    obs, _ = env.reset(seed=seed)
    total_reward = 0.0
    frustrated_turns = 0
    visited = set()
    for _ in range(MAX_EPISODE_STEPS):
        action = int(policy(obs, env))
        visited.add(action)
        frustrated_turns += int(env.affect_code >= .99)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break
    metrics = {
        "steps": env.steps, "reward": total_reward,
        "final_mastery": float(env.mastery.mean()),
        "frustrated_turns": frustrated_turns, "diversity": len(visited) / 5.0,
    }
    env.close()
    return metrics


def _evaluate(name, policy, seeds, affect_blind=False):
    rows = [_rollout(policy, seed, affect_blind) for seed in seeds]
    return {"policy": name, **{key: float(np.mean([row[key] for row in rows])) for key in rows[0]}}


def _baseline(name):
    rng = random.Random(19)
    def policy(obs, env):
        if name == "random":
            return rng.randrange(5)
        if name == "linear_syllabus":
            return 0 if env.bottleneck_id < NUM_CONCEPTS - 1 else 1
        if name == "greedy_lowest_mastery":
            return 1
        raise ValueError(name)
    return policy


def _train_reinforce(total_timesteps, seed):
    """Small episodic REINFORCE baseline used for the comparison table."""
    try:
        import torch
        from torch import nn
        from torch.distributions import Categorical
    except ImportError as exc:
        raise SystemExit("REINFORCE comparison requires PyTorch (included with stable-baselines3)") from exc
    torch.manual_seed(seed)
    policy_net = nn.Sequential(nn.Linear(18, 64), nn.Tanh(), nn.Linear(64, 5))
    optimizer = torch.optim.Adam(policy_net.parameters(), lr=3e-4)
    env = CBSEStudentEnv(seed=seed)
    steps = 0
    while steps < total_timesteps:
        obs, _ = env.reset()
        log_probs, rewards = [], []
        done = False
        while not done and steps < total_timesteps:
            logits = policy_net(torch.as_tensor(obs, dtype=torch.float32))
            distribution = Categorical(logits=logits)
            action = distribution.sample()
            log_probs.append(distribution.log_prob(action))
            obs, reward, terminated, truncated, _ = env.step(int(action.item()))
            rewards.append(reward); steps += 1
            done = terminated or truncated
        returns, running = [], 0.0
        for reward in reversed(rewards):
            running = reward + .99 * running
            returns.append(running)
        returns = torch.tensor(list(reversed(returns)), dtype=torch.float32)
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std(unbiased=False) + 1e-8)
        loss = -(torch.stack(log_probs) * returns).sum()
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    env.close()
    def deterministic(obs, _env):
        with torch.no_grad():
            return int(policy_net(torch.as_tensor(obs, dtype=torch.float32)).argmax().item())
    return deterministic


def train(total_timesteps=50_000, seed=19, compare=True):
    PPO, DQN, A2C = _deps()
    constructors = (("PPO", PPO), ("DQN", DQN), ("A2C", A2C)) if compare else (("PPO", PPO),)
    results = []
    curves = []
    seeds = list(range(seed, seed + 50))
    for name, algorithm in constructors:
        env = CBSEStudentEnv(seed=seed)
        model = algorithm("MlpPolicy", env, seed=seed, verbose=0, device="cpu")
        checkpoints = sorted(set([max(1, total_timesteps * i // 5) for i in range(1, 6)]))
        learned = 0
        for checkpoint in checkpoints:
            chunk = checkpoint - learned
            model.learn(total_timesteps=chunk, reset_num_timesteps=False, progress_bar=False)
            learned = checkpoint
            curve = _evaluate(name, lambda obs, _env, m=model: m.predict(obs, deterministic=True)[0], seeds[:10])
            curves.append({"timesteps": checkpoint, **curve})
        if name == "PPO":
            model.save(str(OUT / "pathforge_ppo"))
        if compare:
            results.append(_evaluate(name, lambda obs, _env, m=model: m.predict(obs, deterministic=True)[0], seeds))
        env.close()
    if compare:
        # Retrain PPO with affect hidden from the policy, while keeping affect
        # in the simulator transition and reward, for a proper state ablation.
        blind_env = CBSEStudentEnv(seed=seed, mask_affect=True)
        blind_model = PPO("MlpPolicy", blind_env, seed=seed, verbose=0, device="cpu")
        blind_model.learn(total_timesteps=total_timesteps, progress_bar=False)
        results.append(_evaluate("PPO_affect_blind", lambda obs, _env, m=blind_model: m.predict(obs, deterministic=True)[0], seeds, True))
        blind_env.close()
        reinforce = _train_reinforce(total_timesteps, seed)
        results.append(_evaluate("REINFORCE", reinforce, seeds))
        curves.append({"timesteps": total_timesteps, **_evaluate("REINFORCE", reinforce, seeds[:10])})
    if compare:
        for name in ("random", "linear_syllabus", "greedy_lowest_mastery"):
            results.append(_evaluate(name, _baseline(name), seeds))
        with (OUT / "pathforge_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]))
            writer.writeheader(); writer.writerows(results)
    if curves:
        with (OUT / "pathforge_learning_curves.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(curves[0]))
            writer.writeheader(); writer.writerows(curves)
    return results, curves


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--no-compare", action="store_true", help="train agents without evaluation baselines")
    args = parser.parse_args()
    train(args.timesteps, args.seed, compare=not args.no_compare)
