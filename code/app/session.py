"""Everything the window needs that is not drawing: scene checks, presets and the
training process. Has no user interface code, so it can be tested or scripted alone.
"""
import json
import os
import queue
import subprocess
import sys
import threading

from utils.general import glob_imgs

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(CODE_DIR)
MESSAGE_PREFIX = "@@app "

# label: folder in confs/embedder_conf_var. Only encoders that run on all hardware.
METHODS = {
    "Neural Fourier Filter Banks": "FFB",
    "Style-modulated NFFB": "FFB_StyleMod",
    "Hash grid": "MultiResHashPointsAndViewDirs",
    "Fourier features": "FourierFeatures",
    "Positional encoding (original IDR)": "PosEnc",
}

# Config values replaced by each preset. "Full" is the thesis configuration, which took about
# 1 second per step on an RX 9060 XT: a day or more for 50 photos. So "Preview" comes first.
QUALITY = {
    "Preview": {"max_side": 400, "epochs": 40, "mesh_resolution": 64, "conf": {
        "train.num_pixels": 1024,
        "model.implicit_network.dims": [256] * 4,
        "model.implicit_network.skip_in": [],
        "model.rendering_network.dims": [256] * 2,
        "model.ray_tracer.n_steps": 64}},
    "Full": {"max_side": 1600, "epochs": 400, "mesh_resolution": 100, "conf": {}},
}


def check_scene(folder):
    """Return (image paths, list of problems). No problems means it can be trained."""
    if not folder or not os.path.isdir(folder):
        return [], ["Choose a scene folder."]
    images = sorted(glob_imgs(os.path.join(folder, "image")))
    masks = glob_imgs(os.path.join(folder, "mask"))
    problems = []
    if not images:
        problems.append("No images found in the 'image' subfolder.")
    if len(masks) != len(images):
        problems.append(f"Needs one mask per image in the 'mask' subfolder: {len(images)} images, {len(masks)} masks.")
    if not os.path.exists(os.path.join(folder, "cameras.npz")):
        problems.append("No cameras.npz with the camera positions.")
    return images, problems


class TrainingSession:
    """One training run in its own process, so a crash or a slow step never freezes the window."""

    def __init__(self, scene, method, quality, gpu="auto", output=None, preview_seconds=20, epochs=None):
        self.output = output or os.path.join(PROJECT_ROOT, "exps", "app")
        self.history = []  # loss of every step
        self.progress = None
        self.preview = None  # latest render, PNG path
        self.mesh = None  # latest surface, PLY path
        self.hardware = None
        self.error = None
        self.state = "running"  # running, stopping, stopped, finished, failed
        self.log = []
        options = dict(scene=scene, conf=METHODS[method], quality=quality, gpu=gpu, output=self.output,
                       preview_seconds=preview_seconds, epochs=epochs)
        self._events = queue.Queue()
        self._process = subprocess.Popen(
            [sys.executable, "-u", os.path.join(CODE_DIR, "app", "worker.py"), json.dumps(options)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self._process.stdout:
            self._events.put(line.rstrip("\n"))
        self._events.put(None)

    @property
    def active(self):
        return self.state in ("running", "stopping")

    def poll(self):
        """Apply everything the worker has reported. Call once per frame."""
        while True:
            try:
                line = self._events.get_nowait()
            except queue.Empty:
                return
            if line is None:
                code = self._process.wait()
                if code == 0:
                    self.state = "stopped" if self.state == "stopping" else "finished"
                else:
                    self.state = "failed"
                    self.error = self.error or "\n".join(self.log[-5:]) or f"Training ended with code {code}."
                return
            if not line.startswith(MESSAGE_PREFIX):
                self.log = (self.log + [line])[-200:]
                continue
            message = json.loads(line[len(MESSAGE_PREFIX):])
            kind = message.pop("kind")
            if kind == "progress":
                self.progress = message
                self.history.append(message["loss"])
            else:  # hardware, preview, mesh, error
                setattr(self, kind, message["value"])

    def stop(self):
        """Finish the current step, save a checkpoint and end."""
        if self.state == "running":
            self.state = "stopping"
            try:
                self._process.stdin.write("stop\n")
                self._process.stdin.flush()
            except OSError:
                pass  # already exited; poll() will report how

    def close(self, timeout=20):
        """Stop and wait, for when the window closes. Kills the worker if it does not react."""
        self.stop()
        try:
            self._process.wait(timeout)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
