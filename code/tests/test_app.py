"""The app's logic without a window: scene checks, scaling and the training process."""
import os
import sys
import time

import numpy as np
import pytest
import torch
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]

import synthetic
from app.session import TrainingSession, check_scene
from datasets.scene_dataset import SceneDataset


@pytest.fixture
def scene(tmp_path):
    path = str(tmp_path / "scene")
    synthetic.write_scene(path)
    return path


def wait(session, condition, seconds=90):
    end = time.time() + seconds
    while time.time() < end:
        session.poll()
        if condition():
            return
        time.sleep(0.05)
    session.close()
    pytest.fail(f"timed out in state {session.state}: {session.log[-5:]}")


def test_check_scene_names_what_is_missing(scene):
    assert check_scene(scene)[1] == []
    os.remove(os.path.join(scene, "cameras.npz"))
    os.remove(os.path.join(scene, "mask", "000.png"))
    problems = " ".join(check_scene(scene)[1])
    assert "cameras.npz" in problems and "8 images, 7 masks" in problems


def test_scaling_keeps_rays(scene):
    full = SceneDataset(False, scene, scan_id=None)
    half = SceneDataset(False, scene, scan_id=None, max_side=32)
    assert half.img_res == [24, 32]
    assert half.rgb_images[0].shape == (24 * 32, 3) and half.object_masks[0].shape == (24 * 32,)
    # a small pixel covers a 2x2 block, so its centre looks along the block's centre
    small = torch.linalg.solve(half.intrinsics_all[0][:3, :3], torch.tensor([10.0, 5.0, 1.0]))
    large = torch.linalg.solve(full.intrinsics_all[0][:3, :3], torch.tensor([20.5, 10.5, 1.0]))
    assert torch.allclose(small, large, atol=1e-5)


def test_session_trains_previews_and_stops(scene, tmp_path):
    session = TrainingSession(scene, "Positional encoding (original IDR)", "Preview", gpu="cpu",
                              output=str(tmp_path / "out"), preview_seconds=0)
    wait(session, lambda: (session.mesh and session.preview and len(session.history) > 2) or not session.active)
    assert session.state == "running", session.error
    session.stop()
    wait(session, lambda: not session.active)
    assert session.state == "stopped", session.error
    assert "cpu" in session.hardware
    assert len(trimesh.load(session.mesh).faces) > 100
    assert np.isfinite(session.history).all()


def test_session_reports_failure(scene, tmp_path):
    os.remove(os.path.join(scene, "cameras.npz"))
    session = TrainingSession(scene, "Hash grid", "Preview", gpu="cpu", output=str(tmp_path / "out"))
    wait(session, lambda: not session.active)
    assert session.state == "failed" and "cameras.npz" in session.error
