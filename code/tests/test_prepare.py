"""Photo preparation: the parts that need neither the mask model nor real photos."""
import os
import sys
import time

import numpy as np
import pytest
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]

import synthetic
from app import prepare
from app.masks import MaskModelMissing, largest_part, load_masker
from app.session import PreparationSession
from datasets.scene_dataset import SceneDataset


def synthetic_cameras(n_views=12, height=120, width=160):
    K = np.array([[1.2 * width, 0, width / 2], [0, 1.2 * width, height / 2], [0, 0, 1.0]])
    cameras, masks, images = {}, {}, {}
    for i in range(n_views):
        angle = 2 * np.pi * i / n_views
        cam = 2.6 * np.array([np.cos(angle), np.sin(angle), [0.1, 0.9, -0.7][i % 3]])
        R = synthetic.look_at(cam)
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = R, -R @ cam
        name = f"{i:06d}.jpg"
        cameras[name] = K, pose
        images[name], masks[name] = synthetic.render(K, R, cam, height, width)
    return cameras, masks, images


def surface_points():
    directions = np.random.default_rng(0).normal(size=(3000, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    points = np.concatenate([c + r * directions[i::2] for i, (c, r, _) in enumerate(synthetic.SPHERES)])
    return points[np.abs(synthetic.scene_sdf(points)) < 1e-6]


@pytest.mark.parametrize("views", [12, 3])
def test_scene_is_turned_upright(views):
    cameras, _, _ = synthetic_cameras()  # z is up
    tilt = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
    tilt *= np.sign(np.linalg.det(tilt))
    tilted, ups = {}, {}
    for i, name in enumerate(list(cameras)[:views]):
        K, pose = cameras[name]
        pose = pose.copy()
        ups[name] = (0, -1)
        if i % 3 == 1:  # held sideways: what was up now points left in the stored pixels
            pose[:3] = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]) @ pose[:3]
            ups[name] = (-1, 0)
        pose[:3, :3] = pose[:3, :3] @ tilt.T
        tilted[name] = K, pose
    turn = prepare.upright(tilted, ups)
    assert np.allclose(turn @ turn.T, np.eye(3)) and np.linalg.det(turn) > 0
    assert (turn @ tilt @ [0, 0, 1])[2] > 0.99


def test_masks_agree_on_the_whole_object():
    cameras, masks, images = synthetic_cameras()
    points = surface_points()
    pixels = {name: (image * 255).astype(np.uint8) for name, image in images.items()}
    tracks = [[] for _ in points]
    for name, (K, pose) in cameras.items():
        p = (points @ pose[:3, :3].T + pose[:3, 3]) @ K.T
        for track, (u, v) in zip(tracks, p[:, :2] / p[:, 2:]):
            track.append((name, u, v))
    kept = prepare.agree_on_object(pixels, masks, cameras, points, tracks)
    assert all(kept[name] is masks[name] for name in masks)  # complete masks stay as they are
    damaged = dict(masks)
    for name in list(masks)[:3]:
        rows = np.flatnonzero(masks[name].any(1))
        damaged[name] = masks[name].copy()
        damaged[name][rows[len(rows) * 2 // 3]:] = False
    fixed = prepare.agree_on_object(pixels, damaged, cameras, points, tracks)
    for name in list(masks)[:3]:
        overlap = lambda mask: (mask & masks[name]).sum() / (mask | masks[name]).sum()
        assert overlap(damaged[name]) < 0.85 and overlap(fixed[name]) > 0.93


def test_object_sphere_ignores_the_background():
    cameras, masks, _ = synthetic_cameras()
    points = surface_points()
    # a table: many more points than the object has
    table = np.random.default_rng(1).uniform(-3, 3, (5000, 3)) * [1, 1, 0] - [0, 0, 1.5]
    centre, radius = prepare.object_sphere(np.concatenate([points, table]), cameras, masks)
    reach = np.linalg.norm(points - centre, axis=1).max()
    assert reach < radius < 1.6 * reach


def test_object_sphere_reports_bad_masks():
    cameras, masks, _ = synthetic_cameras()
    with pytest.raises(prepare.PreparationError, match="Check the masks"):
        prepare.object_sphere(surface_points(), cameras, {name: np.zeros_like(m) for name, m in masks.items()})


def test_written_scene_loads_with_the_same_cameras(tmp_path):
    cameras, masks, images = synthetic_cameras()
    (tmp_path / "flat").mkdir()
    for name, image in images.items():
        Image.fromarray((image * 255).astype(np.uint8)).save(tmp_path / "flat" / name)
    centre, radius = np.array([0.1, 0.0, 0.2]), 0.8
    prepare.write_scene(str(tmp_path / "scene"), str(tmp_path / "flat"), cameras, masks, centre, radius, np.array([centre, centre + [0, 0, radius]]))
    dataset = SceneDataset(False, str(tmp_path / "scene"), scan_id=None)
    assert np.allclose(dataset.surface_points, [[0, 0, 0], [0, 0, 1]], atol=1e-5)
    for (K, pose), intrinsics, camera in zip(cameras.values(), dataset.intrinsics_all, dataset.pose_all):
        assert np.allclose(intrinsics[:3, :3], K, atol=1e-2)
        position = -pose[:3, :3].T @ pose[:3, 3]
        assert np.allclose(camera[:3, 3], (position - centre) / radius, atol=1e-4)
        assert np.allclose(camera[:3, :3], pose[:3, :3].T, atol=1e-4)


def test_scale_photos_keeps_every_size(tmp_path):
    (tmp_path / "photos").mkdir()
    for i in range(9):
        Image.new("RGB", (400, 300), (i, 0, 0)).save(tmp_path / "photos" / f"p{i}.jpg")
    Image.new("RGB", (300, 400)).save(tmp_path / "photos" / "tall.jpg")
    (tmp_path / "photos" / "broken.jpg").write_bytes(b"not a photo")
    (tmp_path / "photos" / "._hidden.jpg").write_bytes(b"")
    kept, left_out, one_size = prepare.scale_photos(str(tmp_path / "photos"), str(tmp_path / "out"), 200)
    assert sorted(kept.values()) == [f"p{i}.jpg" for i in range(9)] + ["tall.jpg"]
    assert set(left_out) == {"broken.jpg"} and not one_size
    sizes = {name: Image.open(tmp_path / "out" / copy).size for copy, name in kept.items()}
    assert sizes["p0.jpg"] == (200, 150) and sizes["tall.jpg"] == (150, 200)


def test_largest_part_drops_specks():
    mask = np.zeros((20, 20), bool)
    mask[2:12, 2:12] = True
    mask[17, 17] = True
    assert largest_part(mask).sum() == 100
    assert largest_part(np.zeros((4, 4), bool)).sum() == 0


def test_missing_model_says_where_to_get_it(tmp_path):
    with pytest.raises(MaskModelMissing, match="Download https"):
        load_masker(str(tmp_path / "none.onnx"))


def test_failed_preparation_explains_and_cleans_up(tmp_path):
    (tmp_path / "photos").mkdir()
    Image.new("RGB", (40, 30)).save(tmp_path / "photos" / "only.jpg")
    session = PreparationSession(str(tmp_path / "photos"), str(tmp_path / "scene"))
    end = time.time() + 60
    while session.active and time.time() < end:
        session.poll()
        time.sleep(0.05)
    assert session.state == "failed"
    assert "usable photos" in session.error or "mask model is missing" in session.error
    assert not (tmp_path / "scene").exists() and (tmp_path / "photos" / "only.jpg").exists()


def test_import_gets_past_the_camera_library(tmp_path):
    """Loading pycolmap must not hang while the worker listens to the window."""
    (tmp_path / "photos").mkdir()
    for i in range(8):  # nothing to match in plain photos
        Image.new("RGB", (64, 48), (i, 0, 0)).save(tmp_path / "photos" / f"{i}.jpg")
    session = PreparationSession(str(tmp_path / "photos"), str(tmp_path / "scene"))
    end = time.time() + 60
    while session.active and time.time() < end:
        session.poll()
        time.sleep(0.05)
    timed_out = session.active
    if timed_out:
        session.close()
    assert not timed_out
    assert "camera positions could not be found" in session.error or "mask model is missing" in session.error
