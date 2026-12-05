"""Record agents playing side by side to an MP4, with no screen needed (works on Colab).

Each panel plays one full game (all lives) of the same seed. A finished panel freezes on its last
frame with its final score until every panel is done.
"""
import argparse
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor

from atari import ENV_ID, make_env
from evaluate import RandomAgent

ALGOS = {"ppo": PPO, "dqn": DQN}
FPS = 15  # the agent acts every 4 frames of a 60 fps game, so this plays at real speed
SCALE = 3
HEADER = 96
GAP = 12
BG, WHITE, GREY, YELLOW = (18, 18, 18), (245, 245, 245), (150, 150, 150), (255, 214, 0)


def steps_label(n):
    return f"{n / 1e6:.3g}M" if n >= 999_500 else f"{n / 1e3:.3g}k"


class Panel:
    def __init__(self, spec, seed):
        self.env = make_env(n_envs=1, seed=seed, render_mode="rgb_array")
        if spec == "random":
            self.agent, self.deterministic = RandomAgent(self.env), False
            self.env.action_space.seed(seed)
            self.label = "UNTRAINED (random moves)"
        else:
            algo, _, path = spec.partition(":")
            if algo not in ALGOS or not path:
                raise SystemExit(f"Panel '{spec}' should be 'random' or '<ppo|dqn>:<model.zip>'")
            self.agent, self.deterministic = ALGOS[algo].load(path, device="auto"), True
            self.label = f"{algo.upper()} - {steps_label(self.agent.num_timesteps)} steps"
        # Monitor sits under the Atari wrappers, so it sees the real (unclipped) points
        inner = self.env.venv.envs[0]
        while not isinstance(inner, Monitor):
            inner = inner.env
        self.monitor = inner
        self.obs = self.env.reset()
        self.frame = self.env.get_images()[0]
        self.score, self.done = 0, False

    def step(self):
        if self.done:
            return
        action, _ = self.agent.predict(self.obs, deterministic=self.deterministic)
        self.obs, _, _, infos = self.env.step(action)
        if "episode" in infos[0]:
            # Whole game over; the env has already reset, so keep the last frame we drew
            self.score, self.done = int(infos[0]["episode"]["r"]), True
            self.env.close()
        else:
            self.score = int(sum(self.monitor.rewards))
            self.frame = self.env.get_images()[0]

    def draw(self):
        h, w = self.frame.shape[:2]
        game = cv2.resize(self.frame, (w * SCALE, h * SCALE), interpolation=cv2.INTER_NEAREST)
        panel = np.full((HEADER + game.shape[0], game.shape[1], 3), BG, np.uint8)
        panel[HEADER:] = game
        text(panel, self.label, (14, 36), 0.8, WHITE)
        if self.done:
            text(panel, f"GAME OVER  score {self.score}", (14, 76), 0.9, YELLOW)
            panel[HEADER:] = (panel[HEADER:] * 0.45).astype(np.uint8)
        else:
            text(panel, f"score {self.score}", (14, 76), 0.9, WHITE)
        return panel


def compose(panels):
    """Panels left to right with a thin gap between them."""
    images = [p.draw() for p in panels]
    gap = np.full((images[0].shape[0], GAP, 3), BG, np.uint8)
    return np.concatenate(sum([[img, gap] for img in images], [])[:-1], axis=1)


def text(img, s, xy, size, color):
    # OpenCV's built-in font is ASCII only (a "·" would be drawn as "??")
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 2, cv2.LINE_AA)


class Writer:
    """H.264 through ffmpeg when available (plays in browsers and Google Slides); OpenCV otherwise."""

    def __init__(self, path, width, height):
        self.ffmpeg = shutil.which("ffmpeg")
        if self.ffmpeg:
            self.proc = subprocess.Popen(
                [self.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(path)],
                stdin=subprocess.PIPE)
        else:
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (width, height))

    def write(self, rgb):
        if self.ffmpeg:
            self.proc.stdin.write(rgb.tobytes())
        else:
            self.cv.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def close(self):
        if self.ffmpeg:
            self.proc.stdin.close()
            self.proc.wait()
        else:
            self.cv.release()


def main():
    parser = argparse.ArgumentParser(description=f"Record agents playing {ENV_ID} side by side to an MP4")
    parser.add_argument("panels", nargs="+", help="'random', or '<ppo|dqn>:<model.zip>', one per panel, left to right")
    parser.add_argument("--out", default="before_after.mp4", help="output video")
    parser.add_argument("--seed", type=int, default=1000, help="game seed (same for every panel); try others for a different game")
    parser.add_argument("--max-minutes", type=float, default=5, help="cut the video off after this long")
    args = parser.parse_args()

    panels = [Panel(spec, args.seed) for spec in args.panels]
    height, width = compose(panels).shape[:2]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = Writer(out, width, height)

    print(f"Recording {len(panels)} panel(s) of {ENV_ID}, seed {args.seed}...")
    max_frames = int(args.max_minutes * 60 * FPS)
    frames = 0
    while frames < max_frames:
        for p in panels:
            p.step()
        writer.write(compose(panels))
        frames += 1
        if all(p.done for p in panels):
            break
    # Hold the final scores on screen for 3 seconds
    last = compose(panels)
    for _ in range(3 * FPS):
        writer.write(last)
    writer.close()

    for p in panels:
        status = f"final score {p.score}" if p.done else f"{p.score} when the video was cut off (still playing)"
        print(f"  {p.label}: {status}")
    print(f"Video ({frames / FPS:.0f} s) saved to {out}")


if __name__ == "__main__":
    main()
