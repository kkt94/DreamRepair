"""mediapy-compatible read_video / write_video on imageio-ffmpeg, for venvs without mediapy (the vla venv)."""
import numpy as np


def read_video(path):
    import imageio.v2 as iio
    with iio.get_reader(path, "ffmpeg") as r:
        return np.stack([f for f in r])


def write_video(path, frames, fps=20):
    import imageio.v2 as iio
    with iio.get_writer(path, "ffmpeg", fps=fps, codec="libx264", quality=8, macro_block_size=1) as w:
        for f in frames: w.append_data(np.asarray(f, np.uint8))
