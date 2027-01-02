"""The process behind TrainingSession and PreparationSession. Reports JSON lines on stdout.
Training stops when "stop" arrives on stdin, and both tasks end when the window goes away."""
import json
import math
import os
import sys
import threading
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from PIL import Image
from pyhocon import ConfigFactory, HOCONConverter

from app.session import CODE_DIR, MESSAGE_PREFIX, QUALITY, check_scene
from training.idr_train import IDRTrainRunner
from utils import plots
from utils.device import to_device

PREVIEW_SIDE = 160


def take_stdin():
    """The pipe from the window. Libraries that look at standard input while they load would wait
    forever on a pipe that another thread is reading (pycolmap does on Windows), so they get an empty one."""
    pipe = os.fdopen(os.dup(0), encoding="utf-8")
    empty = os.open(os.devnull, os.O_RDONLY)
    os.dup2(empty, 0)
    os.close(empty)
    return pipe


def send(kind, **message):
    print(MESSAGE_PREFIX + json.dumps({"kind": kind, **message}), flush=True)


class AppTrainer(IDRTrainRunner):
    def plot_view(self, epoch):
        pass  # replaced by the timed previews below

    def render_preview(self, path):
        """The first camera's view at low resolution."""
        height, width = self.img_res
        step = max(1, max(height, width) // PREVIEW_SIDE)
        v, u = torch.meshgrid(torch.arange(0, height, step), torch.arange(0, width, step), indexing="ij")
        uv = torch.stack([u, v], -1).reshape(1, -1, 2).float()
        view = to_device({"uv": uv, "object_mask": torch.ones(1, uv.shape[1], dtype=torch.bool),
                          "intrinsics": self.train_dataset.intrinsics_all[0][None],
                          "pose": self.train_dataset.pose_all[0][None]}, self.device)
        self.model.eval()
        colours = []
        for start in range(0, uv.shape[1], 8192):
            part = {**view, "uv": view["uv"][:, start:start + 8192],
                    "object_mask": view["object_mask"][:, start:start + 8192]}
            colours.append(self.model(part)["rgb_values"].detach().cpu())
        self.model.train()
        image = ((torch.cat(colours).reshape(*u.shape, 3) + 1) * 127.5).clamp(0, 255).numpy().astype(np.uint8)
        Image.fromarray(image).save(path)

    def export_mesh(self, folder, name, resolution):
        with torch.no_grad():
            trace = plots.get_surface_trace(folder, name, lambda x: self.model.implicit_network(x)[:, 0],
                                            resolution, device=self.device)
        return os.path.join(folder, f"surface_{name}.ply") if trace else None


# What the app changes in the thesis configs. Each was compared on scan0, scan 65 and objects with a known surface.
FOR_ALL_METHODS = {
    "train.learning_rate": 3e-4,
    "train.grid_lr_factor": 10.0,
    "train.surface_points_weight": 5.0,
    "model.hash_interpolation": True,
    "model.encode_points_for_colour": True,
    # encoding the viewing direction with a hash grid or NFFB memorises the photos
    "model.rendering_network.viewdirs_embed_type": "NerfPos",
}
WAVELET_NFFB = {
    "model.nffb_wavelets": True,
    "model.implicit_network.dims": [256] * 3,
    "model.implicit_network.skip_in": [],
    "model.rendering_network.dims": [256] * 2,
    "model.embedding_network.bound": 1.0,
    "model.embedding_network.base_resolution": 8,
    "model.embedding_network.log2_max_hash_size": 18,
    "model.embedding_network.max_points_per_entry": 4,
}
FOR_METHOD = {
    "FFB": WAVELET_NFFB,
    "FFB_StyleMod": WAVELET_NFFB,
    "MultiResHashPointsAndViewDirs": {"model.implicit_network.multires": 12},
}


def write_conf(options, folder):
    quality = QUALITY[options["quality"]]
    conf = ConfigFactory.parse_file(os.path.join(
        CODE_DIR, "confs", "embedder_conf_var", options["conf"], "dtu_fixed_cameras.conf"))
    for values in (quality["conf"], FOR_ALL_METHODS, FOR_METHOD.get(options["conf"], {})):
        for key, value in values.items():
            conf.put(key, value)
    conf.put("train.schedule_steps", options.get("run_steps", quality["steps"]))
    conf.put("train.expname", options["conf"])
    conf.put("dataset", ConfigFactory.from_dict({"data_dir": "", "max_side": quality["max_side"]}))
    path = os.path.join(folder, "app.conf")
    with open(path, "w", encoding="utf-8") as file:
        file.write(HOCONConverter.to_hocon(conf))
    return path


def prepare(options, window):
    from app.prepare import prepare_scene

    def end_with_window():
        window.read()  # returns only when the window is gone
        os._exit(1)

    threading.Thread(target=end_with_window, daemon=True).start()
    summary = prepare_scene(options["photos"], options["scene"], max_side=options["max_side"],
                            report=lambda fraction, text: send("progress", fraction=fraction, text=text))
    send("summary", value=summary)


def train(options, window):
    quality = QUALITY[options["quality"]]
    os.makedirs(options["output"], exist_ok=True)
    shown = {"time": 0.0, "count": 0}

    def show_result(final=False):
        shown["count"] += 1
        # alternate two names: the window may still be reading the previous file
        name = f"live{shown['count'] % 2}"
        preview = os.path.join(trainer.plots_dir, name + ".png")
        trainer.render_preview(preview)
        send("preview", value=preview)
        # the CPU gets coarser surfaces, so that they do not take most of the training time
        resolution = quality["mesh_resolution"] if trainer.device.type != "cpu" else 64
        mesh = trainer.export_mesh(trainer.plots_dir, name, resolution * 3 // 2 if final else resolution)
        if mesh:
            send("mesh", value=mesh)
        shown["time"] = time.time()

    def on_progress(progress):
        send("progress", **progress)
        if time.time() - shown["time"] > options["preview_seconds"]:
            show_result()

    # an epoch shows every photo once, and the trainer runs epochs 0 to nepochs
    photos = max(1, len(check_scene(options["scene"])[0]))
    epochs = options["epochs"] or max(1, math.ceil(quality["steps"] / photos) - 1)
    options["run_steps"] = (epochs + 1) * photos
    trainer = AppTrainer(
        conf=write_conf(options, options["output"]), batch_size=1, nepochs=epochs,
        expname="", gpu_index=options["gpu"], exps_folder_name=options["output"], is_continue=False,
        timestamp="latest", checkpoint="latest", scan_id=-1, data_dir=options["scene"], train_cameras=False,
        validation_slope_print=False, calc_image_similarity=False, on_progress=on_progress)
    send("hardware", value=str(trainer.hardware))

    def wait_for_stop():
        window.readline()  # "stop", or end of file when the window is gone
        trainer.request_stop()

    threading.Thread(target=wait_for_stop, daemon=True).start()
    trainer.run()
    show_result(final=True)


if __name__ == "__main__":
    task = json.loads(sys.argv[1])
    try:
        {"train": train, "prepare": prepare}[task["task"]](task, take_stdin())
    except Exception as error:
        traceback.print_exc()
        known = type(error).__name__ in ("PreparationError", "MaskModelMissing")  # already worded for people
        send("error", value=str(error) if known else f"{type(error).__name__}: {error}")
        sys.exit(1)
