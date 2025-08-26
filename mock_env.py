import numpy as np


class _Space:
    def sample(self):
        # no-op action placeholder
        return None


class MockEnv:
    def __init__(self, obs_mode="rgb", H=360, W=640, steps=30, seed=0):
        self.obs_mode = obs_mode
        self.H, self.W = H, W
        self._t = 0
        self.max_episode_steps = steps
        self.action_space = _Space()
        self._rng = np.random.RandomState(seed)

    def seed(self, s):
        self._rng = np.random.RandomState(s)

    def reset(self):
        self._t = 0
        return {"rgb": self._frame()}

    def step(self, action=None):
        self._t += 1
        obs = {"rgb": self._frame()}
        reward = 0.0
        done = self._t >= self.max_episode_steps
        info = {}
        return obs, reward, done, info

    def close(self):
        pass

    def _frame(self):
        # simple moving color blocks, HWC uint8
        img = np.full((self.H, self.W, 3), 255, dtype=np.uint8)
        for k in range(12):
            h, w = self.H, self.W
            x0 = int((self._t * 7 + 23 * k) % (w - 160))
            y0 = int((self._t * 5 + 17 * k) % (h - 120))
            x1 = x0 + self._rng.randint(20, 160)
            y1 = y0 + self._rng.randint(20, 120)
            color = self._rng.randint(40, 230, size=3, dtype=np.uint8)
            img[y0:y1, x0:x1] = color
        return img


def create_env(env_name="ClothFlatten", obs_mode="rgb"):
    # ignore env_name in mock; return a deterministic mock env
    return MockEnv(obs_mode=obs_mode)
