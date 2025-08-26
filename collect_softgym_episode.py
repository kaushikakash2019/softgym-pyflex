import os
import sys
from pathlib import Path

# Try to use real SoftGym; fall back to mock_env in this repo if not available (e.g., no NVIDIA GPU)
SOFTGYM_ROOT = Path("third_party/softgym").resolve()
if SOFTGYM_ROOT.exists():
    sys.path.append(str(SOFTGYM_ROOT))


def _create_env(env_name="ClothFlatten", **kwargs):
    # Prefer real SoftGym
    try:
        from softgym.registered_env import make

        return make(
            env_name,
            obs_mode=kwargs.get("obs_mode", "rgb"),
            headless=kwargs.get("headless", True),
            render=True,
            action_repeat=kwargs.get("action_repeat", 8),
        )
    except Exception:
        try:
            from softgym.registered_env import create_env

            return create_env(
                env_name,
                obs_mode=kwargs.get("obs_mode", "rgb"),
                headless=kwargs.get("headless", True),
            )
        except Exception:
            # Fallback: local mock_env (CPU-only demo)
            from mock_env import create_env as mock_create_env

            return mock_create_env(env_name, obs_mode=kwargs.get("obs_mode", "rgb"))


def _get_rgb(obs):
    if isinstance(obs, dict):
        for k in ("rgb", "image", "img", "pixels"):
            if k in obs:
                return obs[k]
    return obs


def collect_episode(
    env_name="ClothFlatten",
    demo_id="0001",
    steps=30,
    out_root="data/softgym_demo",
    seed=0,
):
    import imageio
    import numpy as np

    video_dir = Path(out_root) / "videos" / demo_id
    cap_dir = Path(out_root) / "captions"
    video_dir.mkdir(parents=True, exist_ok=True)
    cap_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[collector] Initializing env for '{env_name}' (real SoftGym if available, else mock)..."
    )
    env = _create_env(env_name=env_name, obs_mode="rgb", headless=True)
    if hasattr(env, "seed"):
        env.seed(seed)

    obs = env.reset()
    rgb = _get_rgb(obs)
    if rgb is None:
        raise RuntimeError("No RGB in observation; check obs_mode='rgb'")

    n_saved = 0

    def save(arr, idx):
        # HWC uint8
        if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = arr.transpose(1, 2, 0)
        arr = arr.astype("uint8")
        imageio.imwrite(video_dir / f"{idx:04d}.png", arr)

    save(rgb, n_saved)
    n_saved += 1

    for t in range(steps):
        act = env.action_space.sample() if hasattr(env, "action_space") else None
        obs, _, done, _ = env.step(act)
        rgb = _get_rgb(obs)
        if rgb is None:
            break
        save(rgb, n_saved)
        n_saved += 1
        if done:
            break

    if hasattr(env, "close"):
        env.close()

    # Simple placeholder caption (edit later if you have GT)
    gt_caption = "A robot manipulates a cloth; the cloth is stretched and flattened."
    (cap_dir / f"{demo_id}.txt").write_text(gt_caption + "\n", encoding="utf-8")

    print(f"[collector] Saved {n_saved} frames -> {video_dir}")
    print(f"[collector] Wrote GT caption -> {cap_dir / (demo_id + '.txt')}")
    return str(video_dir), str(cap_dir / f"{demo_id}.txt")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="ClothFlatten")
    ap.add_argument("--demo_id", default="0001")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--out_root", default="data/softgym_demo")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    collect_episode(
        env_name=a.env,
        demo_id=a.demo_id,
        steps=a.steps,
        out_root=a.out_root,
        seed=a.seed,
    )
