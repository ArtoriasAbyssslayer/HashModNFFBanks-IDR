"""The app window. Start with: python code/app/main.py [scene folder]"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import trimesh
from imgui_bundle import hello_imgui, imgui, immapp, implot
from imgui_bundle import portable_file_dialogs as pfd
from PIL import Image

from app.session import METHODS, QUALITY, PreparationSession, TrainingSession, check_scene
from app.viewer import MeshViewer, make_texture
from utils.device import CPU, detect_gpus
from utils.general import glob_imgs

RED = imgui.ImVec4(0.95, 0.45, 0.40, 1.0)
THUMBNAILS = 12


class Picture:
    """An image file shown as a texture, reloaded when the path changes."""

    def __init__(self, max_side=None, mask=None):
        self.path, self.texture, self.size, self.max_side = None, None, (1, 1), max_side
        self.mask = mask  # optional mask file: everything outside it is dimmed

    def show(self, path, width, height):
        if path != self.path:
            image = Image.open(path).convert("RGB")
            if self.mask:
                image = Image.composite(image, image.point(lambda value: value // 6), Image.open(self.mask).convert("L"))
            if self.max_side:
                image.thumbnail((self.max_side, self.max_side))
            if self.texture:
                from OpenGL import GL
                GL.glDeleteTextures(1, [self.texture])
            self.path, self.size, self.texture = path, image.size, make_texture(np.asarray(image))
        scale = min(width / self.size[0], height / self.size[1])
        imgui.image(imgui.ImTextureRef(self.texture), imgui.ImVec2(self.size[0] * scale, self.size[1] * scale))


class App:
    def __init__(self, scene=""):
        self.hardware = detect_gpus() + [CPU]
        self.hardware_index = 0  # best first
        self.methods, self.method = list(METHODS), 0
        self.qualities, self.quality = list(QUALITY), 0
        self.session = None
        self.viewer = MeshViewer()
        self.shown_mesh = None
        self.render = Picture()
        self.dialog = self.save_dialog = self.photo_dialog = None
        self.preparation = None
        self.show_masks = True
        self.notice = ""
        self.open_scene(scene)

    def open_scene(self, folder):
        self.scene = folder
        self.images, self.problems = check_scene(folder)
        masks = sorted(glob_imgs(os.path.join(folder, "mask"))) if folder else []
        matched = len(masks) == len(self.images)
        self.thumbnails = [(path, Picture(max_side=160), Picture(max_side=160, mask=masks[i] if matched else None))
                           for i, path in enumerate(self.images[:THUMBNAILS])]

    # --- panels

    def scene_panel(self):
        if self.preparation and self.preparation.active:
            progress = self.preparation.progress or {"fraction": 0, "text": "Starting up"}
            imgui.text_wrapped(progress["text"])
            imgui.progress_bar(progress["fraction"], imgui.ImVec2(-1, 0))
            if imgui.button("Cancel"):
                self.preparation.stop()
            return
        busy = bool(self.session and self.session.active)
        imgui.begin_disabled(busy)
        if imgui.button("Add photos...") and not self.photo_dialog:
            self.photo_dialog = pfd.select_folder("Folder with photos of one object")
        imgui.same_line()
        if imgui.button("Open scene folder...") and not self.dialog:
            self.dialog = pfd.select_folder("Scene folder with image, mask and cameras.npz")
        imgui.end_disabled()
        if self.dialog and self.dialog.ready():
            if self.dialog.result():
                self.open_scene(self.dialog.result())
            self.dialog = None
        if self.photo_dialog and self.photo_dialog.ready():
            if self.photo_dialog.result():
                self.preparation = PreparationSession(self.photo_dialog.result())
            self.photo_dialog = None
        if self.preparation and self.preparation.state == "failed":
            imgui.push_style_color(imgui.Col_.text, RED)
            imgui.text_wrapped(self.preparation.error)
            imgui.pop_style_color()
        if self.scene:
            imgui.text_wrapped(self.scene)
        if self.preparation and self.preparation.summary and self.preparation.scene == self.scene:
            left_out = self.preparation.summary["left_out"]
            if left_out and imgui.collapsing_header(f"{len(left_out)} photos left out"):
                for name, reason in left_out.items():
                    imgui.text_wrapped(f"{name}: {reason}")
        for problem in self.problems:
            imgui.push_style_color(imgui.Col_.text, RED)
            imgui.text_wrapped(problem)
            imgui.pop_style_color()
        if self.images:
            imgui.text(f"{len(self.images)} images")
            imgui.same_line()
            _, self.show_masks = imgui.checkbox("Show masks", self.show_masks)
            size = hello_imgui.em_size(5)
            for index, (path, plain, masked) in enumerate(self.thumbnails):
                if index % 3:
                    imgui.same_line()
                (masked if self.show_masks else plain).show(path, size, size)

    def settings_panel(self):
        busy = bool(self.session and self.session.active)
        imgui.begin_disabled(busy)
        imgui.text("Hardware")
        imgui.set_next_item_width(-1)
        _, self.hardware_index = imgui.combo("##hardware", self.hardware_index, [
            h.name + (f" ({h.memory_gb:.0f} GB)" if h.memory_gb else "") for h in self.hardware])
        imgui.text("Method")
        imgui.set_next_item_width(-1)
        _, self.method = imgui.combo("##method", self.method, self.methods)
        imgui.text("Quality")
        imgui.set_next_item_width(-1)
        _, self.quality = imgui.combo("##quality", self.quality, self.qualities)
        preset = QUALITY[self.qualities[self.quality]]
        imgui.text_disabled(f"Images up to {preset['max_side']} px, {preset['steps']} steps")
        imgui.end_disabled()

        imgui.spacing()
        wide = imgui.ImVec2(-1, hello_imgui.em_size(2.2))
        if busy:
            imgui.begin_disabled(self.session.state == "stopping")
            if imgui.button("Stopping..." if self.session.state == "stopping" else "Stop and save", wide):
                self.session.stop()
            imgui.end_disabled()
        else:
            imgui.begin_disabled(bool(self.problems or (self.preparation and self.preparation.active)))
            if imgui.button("Start training", wide):
                self.start()
            imgui.end_disabled()

    def start(self, **options):
        device = self.hardware[self.hardware_index].device
        self.viewer.clear()
        self.shown_mesh, self.notice = None, ""
        self.session = TrainingSession(self.scene, self.methods[self.method], self.qualities[self.quality],
                                       gpu="cpu" if device.type == "cpu" else str(device.index), **options)

    def progress_panel(self):
        session = self.session
        if not session:
            imgui.text_disabled("Not started.")
            return
        if session.state == "failed":
            imgui.push_style_color(imgui.Col_.text, RED)
            imgui.text_wrapped("Training failed: " + session.error)
            imgui.pop_style_color()
        elif session.progress is None:
            imgui.text("Loading images and starting up...")
        if session.progress:
            p = session.progress
            done = (p["epoch"] + (p["step"] + 1) / p["n_steps"]) / (p["n_epochs"] + 1)
            imgui.progress_bar(done, imgui.ImVec2(-1, 0), f"Epoch {p['epoch']} of {p['n_epochs']}")
            imgui.text(f"{session.state.capitalize()}   loss {p['loss']:.3f}   colour {p['rgb_loss']:.3f}   mask {p['mask_loss']:.4f}")
        if session.hardware:
            imgui.text_disabled(session.hardware)
        if len(session.history) > 1 and implot.begin_plot("##loss", imgui.ImVec2(-1, -1)):
            implot.setup_axes("Step", "Loss", implot.AxisFlags_.auto_fit, implot.AxisFlags_.auto_fit)
            implot.setup_axis_scale(implot.ImAxis_.y1, implot.Scale_.log10)
            stride = len(session.history) // 2000 + 1  # enough points for any screen
            values = np.maximum(np.array(session.history[::stride], dtype=np.float64), 1e-6)
            implot.plot_line("Loss", np.arange(len(values), dtype=np.float64) * stride, values)
            implot.end_plot()

    def view_panel(self):
        session = self.session
        if session and session.mesh and session.mesh != self.shown_mesh:
            self.viewer.load(session.mesh)
            self.shown_mesh = session.mesh
        if not self.viewer.count:
            imgui.text_disabled("The surface appears here once training has found one.")
            return
        imgui.begin_disabled(self.save_dialog is not None)
        if imgui.button("Export mesh..."):
            self.save_dialog = pfd.save_file("Export mesh", "mesh.ply", ["PLY mesh", "*.ply"])
        imgui.end_disabled()
        if self.save_dialog and self.save_dialog.ready():
            target = self.save_dialog.result()
            if target:
                # previews have y pointing down; most 3D programs expect it to point up
                mesh = trimesh.load(self.shown_mesh, process=False)
                mesh.apply_transform(np.diag([1.0, -1.0, -1.0, 1.0]))
                mesh.export(target)
                self.notice = "Saved " + target
            self.save_dialog = None
        imgui.same_line()
        imgui.text_disabled(self.notice or "Drag to rotate, scroll to zoom")
        area = imgui.get_content_region_avail()
        texture = self.viewer.render(area.x, area.y)
        # OpenGL textures start at the bottom
        imgui.image(imgui.ImTextureRef(texture), area, imgui.ImVec2(0, 1), imgui.ImVec2(1, 0))
        if imgui.is_item_hovered():
            io = imgui.get_io()
            if imgui.is_mouse_dragging(imgui.MouseButton_.left):
                self.viewer.drag(io.mouse_delta.x, io.mouse_delta.y)
            if io.mouse_wheel:
                self.viewer.scroll(io.mouse_wheel)

    def render_panel(self):
        if not (self.session and self.session.preview):
            imgui.text_disabled("A render from the first camera appears here during training.")
            return
        area = imgui.get_content_region_avail()
        width = area.x / 2 - hello_imgui.em_size(0.5)
        self.thumbnail_large.show(self.images[0], width, area.y)
        imgui.same_line()
        self.render.show(self.session.preview, width, area.y)

    def before_frame(self):
        if self.session:
            self.session.poll()
        if self.preparation and self.preparation.active:
            self.preparation.poll()
            if self.preparation.state == "finished":
                self.open_scene(self.preparation.scene)

    def close(self):
        if self.session and self.session.active:
            self.session.close()
        if self.preparation and self.preparation.active:
            self.preparation.close()

    def params(self):
        self.thumbnail_large = Picture(max_side=800)
        params = hello_imgui.RunnerParams()
        params.app_window_params.window_title = "HashMod NFFB: photos to 3D"
        params.app_window_params.window_geometry.size = (1280, 800)
        params.imgui_window_params.default_imgui_window_type = hello_imgui.DefaultImGuiWindowType.provide_full_screen_dock_space
        params.ini_filename = "hashmod_app.ini"
        params.ini_folder_type = hello_imgui.IniFolderType.app_user_config_folder
        params.fps_idling.fps_idle = 10  # training news arrives without mouse input
        split = hello_imgui.DockingSplit
        params.docking_params.docking_splits = [
            split("MainDockSpace", "Left", imgui.Dir.left, 0.26),
            split("Left", "LeftBottom", imgui.Dir.down, 0.45),
            split("MainDockSpace", "Bottom", imgui.Dir.down, 0.38),
            split("Bottom", "BottomRight", imgui.Dir.right, 0.5)]
        params.docking_params.dockable_windows = [
            hello_imgui.DockableWindow("Scene", "Left", self.scene_panel),
            hello_imgui.DockableWindow("Training", "LeftBottom", self.settings_panel),
            hello_imgui.DockableWindow("3D view", "MainDockSpace", self.view_panel),
            hello_imgui.DockableWindow("Progress", "Bottom", self.progress_panel),
            hello_imgui.DockableWindow("Photo and render", "BottomRight", self.render_panel)]
        for window in params.docking_params.dockable_windows:
            # Nothing in the app reopens a closed panel, so closing them all left a black window for good
            window.can_be_closed = False
            window.remember_is_visible = False
        params.callbacks.pre_new_frame = self.before_frame
        params.callbacks.before_exit = self.close
        return params

    def run(self):
        immapp.run(self.params(), immapp.AddOnsParams(with_implot=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?", default="", help="Scene folder to open")
    App(parser.parse_args().scene).run()
