"""Turn episode videos written by `evaluate.py --video DIR` into one tiled GIF.

    python scripts/make_gifs.py VIDEO_DIR OUT.gif [--episodes 0 1 2 3] [--cols 2] [--scale 0.6] [--fps 12]

Each stable_worldmodel video frame has three panels (agent, dataset replay, goal). The GIF keeps agent and goal for
each episode and tiles the episodes in a grid. Episodes that end early hold their last frame.
"""
import argparse, os
import imageio.v2 as imageio
import numpy as np
from PIL import Image


def load(path, scale):
    out = []
    for f in imageio.mimread(path, memtest=False):
        w = f.shape[1] // 3
        f = np.concatenate([f[:, :w], f[:, 2 * w:3 * w]], 1)              # agent | goal
        im = Image.fromarray(f)
        out.append(np.asarray(im.resize((int(im.width * scale), int(im.height * scale)), Image.BILINEAR)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dir"); ap.add_argument("out")
    ap.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--scale", type=float, default=0.6)
    ap.add_argument("--fps", type=int, default=12)
    args = ap.parse_args()
    clips = [load(os.path.join(args.video_dir, f"env_{e}.mp4"), args.scale) for e in args.episodes]
    T = max(len(c) for c in clips); h, w = clips[0][0].shape[:2]
    rows = -(-len(clips) // args.cols)
    frames = []
    for t in range(T):
        canvas = np.full((rows * h, args.cols * w, 3), 255, np.uint8)
        for k, c in enumerate(clips):
            r, q = divmod(k, args.cols)
            canvas[r * h:(r + 1) * h, q * w:(q + 1) * w] = c[min(t, len(c) - 1)]
        frames.append(canvas)
    imageio.mimsave(args.out, frames, duration=1000 / args.fps, loop=0)
    print(f"wrote {args.out}: {T} frames, {len(clips)} episodes, {os.path.getsize(args.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
