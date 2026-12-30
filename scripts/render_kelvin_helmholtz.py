"""Render lich_kelvin_helmholtz density frames as a video and still images.

Every image shows log10(density) with one fixed scale for all times. Values are
mapped directly to a 256-entry colormap; nothing is smoothed or sharpened.
Falls back to an animated GIF when ffmpeg with H.264 is unavailable.
"""

import argparse
import csv
import pathlib
import shutil
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def label_font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow older than 10.1
        return ImageFont.load_default()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=pathlib.Path)
    parser.add_argument("--fps", type=int, default=25)
    args = parser.parse_args()
    root = args.directory

    with (root / "series.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("empty series")
    n = int(rows[0]["n"])

    def field(index):
        data = np.fromfile(root / f"rho_{index:04d}.f32", dtype="<f4")
        if data.size != n * n or not (np.isfinite(data).all() and (data > 0).all()):
            raise ValueError(f"invalid density frame {index}")
        return np.log10(data.reshape(n, n))

    low = np.log10(min(float(r["rho_min"]) for r in rows))
    high = np.log10(max(float(r["rho_max"]) for r in rows))
    colors = matplotlib.colormaps["inferno"]
    palette = (colors(np.arange(256))[:, :3] * 255).round().astype(np.uint8)
    scale = max(1, 512 // n)
    size = n * scale
    font = label_font(max(14, size // 32))
    margin = size // 50

    def image(index):
        values = np.clip((field(index) - low) / (high - low), 0, 1)
        pixels = np.flipud((values * 255).round().astype(np.uint8))
        pixels = np.ascontiguousarray(pixels.repeat(scale, 0).repeat(scale, 1))
        picture = Image.fromarray(pixels)
        picture.putpalette(palette.tobytes())
        draw = ImageDraw.Draw(picture)
        text = f"t = {float(rows[index]['time']):.2f}"
        box = draw.textbbox((margin, margin), text, font=font)
        pad = margin // 2
        draw.rectangle((box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad), fill=0)
        draw.text((margin, margin), text, fill=255, font=font)
        return picture

    image(len(rows) - 1).save(root / "final.png")

    video = root / "kelvin_helmholtz.mp4"
    made = False
    if shutil.which("ffmpeg"):
        encoder = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt",
             "rgb24", "-s", f"{size}x{size}", "-r", str(args.fps), "-i", "-",
             "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(video)], stdin=subprocess.PIPE)
        try:
            for index in range(len(rows)):
                encoder.stdin.write(image(index).convert("RGB").tobytes())
            encoder.stdin.close()
        except BrokenPipeError:
            pass
        made = encoder.wait() == 0 and video.is_file() and video.stat().st_size > 0
    if not made:
        video.unlink(missing_ok=True)
        video = root / "kelvin_helmholtz.gif"
        stride = 2 if len(rows) > 80 else 1
        frames = []
        for index in range(0, len(rows), stride):
            picture = image(index)
            if size > 512:
                picture = picture.resize((512, 512), Image.Resampling.NEAREST)
            frames.append(picture)
        frames[0].save(video, save_all=True, append_images=frames[1:], loop=0,
                       duration=round(1000 * stride / args.fps))

    figure, axes = plt.subplots(2, 2, figsize=(11, 10), constrained_layout=True)
    for axis, part in zip(axes.flat, (0, 1 / 3, 2 / 3, 1)):
        index = round(part * (len(rows) - 1))
        shown = axis.imshow(field(index), origin="lower", extent=(-1, 1, -1, 1),
                            cmap=colors, vmin=low, vmax=high,
                            interpolation="nearest")
        axis.set(title=f"t = {float(rows[index]['time']):.2f}", xlabel="x", ylabel="y")
    figure.colorbar(shown, ax=axes, label="log10 rest-mass density", shrink=0.8)
    figure.suptitle(f"Lich: relativistic Kelvin-Helmholtz instability, {n} x {n} cells")
    figure.savefig(root / "evolution.png", dpi=150)
    plt.close(figure)
    print(f"KH VIDEO={video} FRAMES={len(rows)} PIXELS={size}")
    print(f"KH STILLS={root / 'final.png'} {root / 'evolution.png'}")


if __name__ == "__main__":
    main()
