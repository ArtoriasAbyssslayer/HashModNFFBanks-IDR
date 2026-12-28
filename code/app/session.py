"""Everything the window needs that is not drawing: scene checks, presets and the
worker processes. Has no user interface code, so it can be tested or scripted alone.
"""
import json
import os
import queue
import re
import shutil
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
# 1 second per step on an RX 9060 XT. So "Preview" comes first. The length is set in steps, one photo
# each, so that a few photos train as long as many.
QUALITY = {
    "Preview": {"max_side": 400, "steps": 2000, "mesh_resolution": 128, "conf": {
        "train.num_pixels": 1024,
        "model.implicit_network.dims": [256] * 4,
        "model.implicit_network.skip_in": [],
        "model.rendering_network.dims": [256] * 2,
        "model.ray_tracer.n_steps": 64}},
    "Full": {"max_side": 1600, "steps": 20000, "mesh_resolution": 128, "conf": {}},
}


def check_scene(folder):
    """Return (image paths, list of problems). No problems means it can be trained."""
    if not folder or not os.path.isdir(folder):
        return [], ["Add photos, or open a scene folder."]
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


def new_scene_folder(photos):
    """An unused folder under scenes/, named after the photo folder."""
    name = re.sub(r"[^\w\- ]", "_", os.path.basename(os.path.normpath(photos))) or "scene"
    folder, number = os.path.join(PROJECT_ROOT, "scenes", name), 2
    while os.path.exists(folder):
        folder, number = os.path.join(PROJECT_ROOT, "scenes", f"{name}-{number}"), number + 1
    return folder


class WorkerProcess:
    """A task in its own process, so a crash or a slow step never freezes the window."""

    def __init__(self, options):
        self.progress = None
        self.error = None
        self.state = "running"  # running, stopping, stopped, finished, failed
        self.log = []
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

    def on_message(self, kind, message):
        if kind == "progress":
            self.progress = message
        else:
            setattr(self, kind, message["value"])

    def poll(self):
        """Apply everything the worker has reported. Call once per frame."""
        while True:
            try:
                line = self._events.get_nowait()
            except queue.Empty:
                return
            if line is None:
                code = self._process.wait()
                if self.state == "stopping":
                    self.state = "stopped"
                elif code == 0:
                    self.state = "finished"
                else:
                    self.state = "failed"
                    self.error = self.error or "\n".join(self.log[-5:]) or f"The task ended with code {code}."
                self.on_end()
                return
            if line.startswith(MESSAGE_PREFIX):
                message = json.loads(line[len(MESSAGE_PREFIX):])
                self.on_message(message.pop("kind"), message)
            else:
                self.log = (self.log + [line])[-200:]

    def on_end(self):
        pass


class TrainingSession(WorkerProcess):
    def __init__(self, scene, method, quality, gpu="auto", output=None, preview_seconds=20, epochs=None):
        self.output = output or os.path.join(PROJECT_ROOT, "exps", "app")
        self.history = []  # loss of every step
        self.preview = None  # latest render, PNG path
        self.mesh = None  # latest surface, PLY path
        self.hardware = None
        super().__init__(dict(task="train", scene=scene, conf=METHODS[method], quality=quality, gpu=gpu,
                              output=self.output, preview_seconds=preview_seconds, epochs=epochs))

    def on_message(self, kind, message):
        super().on_message(kind, message)
        if kind == "progress":
            self.history.append(message["loss"])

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


class PreparationSession(WorkerProcess):
    """Turns a folder of photos into a scene folder. Never writes to the photo folder."""

    def __init__(self, photos, scene=None, max_side=1600):
        self.scene = scene or new_scene_folder(photos)
        self.summary = None  # set at the end, see prepare_scene
        os.makedirs(self.scene)  # fails rather than reuse a folder, so on_end only removes its own
        super().__init__(dict(task="prepare", photos=photos, scene=self.scene, max_side=max_side))

    def stop(self):
        """Nothing half-done is worth keeping, so end at once."""
        if self.state == "running":
            self.state = "stopping"
            self._process.kill()

    def close(self):
        self.stop()
        self._process.wait()
        self.on_end()

    def on_end(self):
        if self.summary is None:
            shutil.rmtree(self.scene, ignore_errors=True)
