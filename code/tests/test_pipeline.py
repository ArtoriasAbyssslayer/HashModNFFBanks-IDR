"""Smoke and regression tests. Run from anywhere with: pytest code/tests

Pipeline tests run on the CPU and, when one works, on the GPU.
"""
import os
import shutil
import sys

import imageio.v2 as imageio
import numpy as np
import pytest
import torch
from pyhocon import ConfigFactory, HOCONConverter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]

import synthetic
from datasets.scene_dataset import SceneDataset
from model.custom_embedder_decoder import NVIDIA_EMBEDDERS, Custom_Embedding_Network
from model.embeddings.hashGridEmbedding import MultiResHashGridMLP, _HashGridMLP
from model.embeddings.wavelet_nffb import WaveletFilterBank
from model.implicit_differentiable_renderer import IDRNetwork
from model.metrics import chamfer_distance
from model.ray_tracing import RayTracing
from training.idr_train import IDRTrainRunner
from utils import device as hw
from utils import plots

CONF = os.path.join(HERE, "small.conf")
DEVICES = ["cpu"] + (["auto"] if hw.detect_gpus() else [])


@pytest.fixture(scope="session")
def scene(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "two_spheres"
    synthetic.write_scene(str(path))
    return str(path)


def runner(scene, out, gpu="cpu", conf=CONF, **kwargs):
    options = dict(conf=conf, batch_size=1, nepochs=1, expname="", gpu_index=gpu, exps_folder_name=str(out),
                   is_continue=False, timestamp="latest", checkpoint="latest", scan_id=-1, data_dir=scene,
                   train_cameras=False, validation_slope_print=False, calc_image_similarity=False)
    return IDRTrainRunner(**{**options, **kwargs})


# --- hardware selection

def test_falls_back_to_cpu_without_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert hw.select_hardware("auto") == hw.CPU


def test_skips_gpu_that_cannot_compute(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(hw, "_usable", lambda device: False)
    assert hw.select_hardware("auto") == hw.CPU


def test_prefers_gpu_with_most_memory(monkeypatch):
    gpus = [hw.Hardware(torch.device("cuda", i), "rocm", f"gpu{i}", gb) for i, gb in ((1, 16.0), (0, 2.0))]
    monkeypatch.setattr(hw, "detect_gpus", lambda: gpus)
    assert hw.select_hardware("auto").name == "gpu1"
    assert hw.select_hardware("0").name == "gpu0"
    with pytest.raises(ValueError, match="not available"):
        hw.select_hardware("7")


# --- training

@pytest.mark.parametrize("gpu", DEVICES)
def test_training_reduces_loss_and_resumes(scene, tmp_path, gpu, capsys):
    history = []
    first = runner(scene, tmp_path, gpu, nepochs=10, on_progress=history.append)
    first.run()
    assert "RGB computation failed" not in capsys.readouterr().out
    assert len(history) == 11 * 8
    assert np.mean([h["loss"] for h in history[-8:]]) < np.mean([h["loss"] for h in history[:8]])
    assert os.path.exists(os.path.join(first.plots_dir, "rendering_0.png"))

    # a checkpoint written on one device must open on the other
    second = runner(scene, tmp_path, "cpu", is_continue=True)
    assert second.start_epoch == 10
    saved = torch.load(os.path.join(first.checkpoints_path, "ModelParameters", "10.pth"), map_location="cpu")
    for key, value in saved["model_state_dict"].items():
        assert torch.equal(value, second.model.state_dict()[key]), key
    assert second.optimizer.state_dict()["state"]


def test_stop_request_saves_checkpoint(scene, tmp_path):
    steps = []

    def stop_on_third(progress):
        steps.append(progress)
        if len(steps) == 3:
            trainer.request_stop()

    trainer = runner(scene, tmp_path, nepochs=50, on_progress=stop_on_third)
    trainer.run()
    assert len(steps) == 3
    assert os.path.exists(os.path.join(trainer.checkpoints_path, "ModelParameters", "latest.pth"))


def test_trainable_cameras(scene, tmp_path):
    trainer = runner(scene, tmp_path, train_cameras=True)
    before = trainer.pose_vecs.weight.detach().clone()
    trainer.run()
    assert not torch.equal(before, trainer.pose_vecs.weight.detach())


@pytest.mark.parametrize("embed_type", ["FFB", "StyleModNFFB", "HashGrid", "FourierFeatures"])
def test_encoders_train_on_cpu(scene, tmp_path, embed_type):
    text = open(CONF).read().replace("embed_type = NerfPos\n        log2", f"embed_type = {embed_type}\n        log2")
    assert f"embed_type = {embed_type}" in text
    conf = tmp_path / "encoder.conf"
    conf.write_text(text)
    trainer = runner(scene, tmp_path, conf=str(conf))
    _, _, values = trainer.train_step(*next(iter(trainer.train_dataloader)))
    assert np.isfinite(values["loss"])


# --- data

def test_resolution_comes_from_images(scene):
    dataset = SceneDataset(False, scene, img_res=[1200, 1600], scan_id=None)
    assert dataset.img_res == [48, 64]
    assert dataset.total_pixels == 48 * 64


def test_images_with_alpha_load(tmp_path):
    synthetic.write_scene(str(tmp_path), n_views=3)
    plain = SceneDataset(False, str(tmp_path), scan_id=None).rgb_images[0]
    for path in (tmp_path / "image").iterdir():
        image = imageio.imread(path)
        imageio.imwrite(path, np.dstack([image, np.full(image.shape[:2], 255, np.uint8)]))
    assert torch.equal(plain, SceneDataset(False, str(tmp_path), scan_id=None).rgb_images[0])


def test_surface_points_are_used_only_when_asked(scene, tmp_path):
    shutil.copytree(scene, tmp_path / "scene")
    np.save(tmp_path / "scene" / "points.npy", np.random.default_rng(0).normal(size=(100, 3)) * 0.2)
    assert runner(str(tmp_path / "scene"), tmp_path / "off").surface_points is None
    conf = tmp_path / "points.conf"
    conf.write_text(open(CONF).read() + "\ntrain.surface_points_weight = 5.0\n")
    trainer = runner(str(tmp_path / "scene"), tmp_path / "on", conf=str(conf))
    trainer.train_dataset.change_sampling_idx(64)
    values = [trainer.train_step(*trainer.train_dataset.collate_fn([trainer.train_dataset[0]]))[2]["point_loss"] for _ in range(30)]
    assert values[-1] < 0.7 * values[0]


def test_schedule_follows_the_run_length(scene, tmp_path):
    conf = ConfigFactory.parse_file(CONF)
    conf.put("train.schedule_steps", 16)
    conf.put("train.grid_lr_factor", 10.0)
    conf.put("model.embedding_network.embed_type", "HashGrid")
    path = tmp_path / "schedule.conf"
    path.write_text(HOCONConverter.to_hocon(conf))
    r = runner(scene, tmp_path / "scheduled", conf=str(path), nepochs=1)
    networks, tables = r.optimizer.param_groups
    assert len(tables["params"]) == len(r.grids[0].levels)
    assert sum(len(group["params"]) for group in (networks, tables)) == len(list(r.model.parameters()))
    lr, alpha = networks["lr"], r.loss.alpha
    assert tables["lr"] == pytest.approx(10 * lr)
    r.run()
    assert r.steps_done == 16
    assert networks["lr"] == pytest.approx(0.05 * lr) and tables["lr"] == pytest.approx(0.5 * lr)
    assert r.loss.alpha == 32 * alpha


@pytest.mark.parametrize("max_side", [None, 32])
def test_images_cropped_to_different_sizes(scene, tmp_path, max_side):
    """Cropping the right and bottom moves no pixel, so every sampled ray and colour must still exist in the full scene."""
    shutil.copytree(scene, tmp_path / "scene")
    for i, (height, width) in enumerate([(48, 60), (44, 64), (40, 52)]):
        for folder in ("image", "mask"):
            path = sorted((tmp_path / "scene" / folder).iterdir())[i]
            imageio.imwrite(path, imageio.imread(path)[:height, :width])
    full = SceneDataset(False, scene, scan_id=None, max_side=max_side)
    cropped = SceneDataset(False, str(tmp_path / "scene"), scan_id=None, max_side=max_side)
    assert cropped.img_res == full.img_res and len(set(map(tuple, cropped.image_sizes))) == 4
    cropped.change_sampling_idx(500)
    for i in range(3):
        _, sample, truth = cropped[i]
        height, width = cropped.image_sizes[i]
        u, v = sample["uv"].long().T
        assert u.max() < width and v.max() < height
        assert torch.allclose(cropped.intrinsics_all[i], full.intrinsics_all[i], atol=0.02 * full.intrinsics_all[i].max())
        if max_side is None:
            pixels = v * full.img_res[1] + u
            assert torch.equal(truth["rgb"], full.rgb_images[i][pixels])
            assert torch.equal(sample["object_mask"], full.object_masks[i][pixels])


def test_missing_mask_is_reported(tmp_path):
    synthetic.write_scene(str(tmp_path), n_views=3)
    (tmp_path / "mask" / "001.png").unlink()
    with pytest.raises(ValueError, match="one mask per image"):
        SceneDataset(False, str(tmp_path), scan_id=None)


# --- encoders, mesh, metrics

def test_hash_interpolation_is_opt_in():
    conf = ConfigFactory.parse_string(open(CONF).read().replace("embed_type = NerfPos\n        log2", "embed_type = HashGrid\n        log2"))
    grids = lambda: [m for m in IDRNetwork(conf.get_config("model")).modules() if isinstance(m, _HashGridMLP)]
    assert grids() and not any(grid.interpolate for grid in grids())
    conf.put("model.hash_interpolation", True)
    assert all(grid.interpolate for grid in grids())


@pytest.mark.parametrize("embed_type", ["FFB", "StyleModNFFB"])
def test_wavelet_nffb(embed_type):
    conf = ConfigFactory.parse_file(CONF)
    conf.put("model.embedding_network", ConfigFactory.from_dict({
        "embed_type": embed_type, "log2_max_hash_size": 12, "max_points_per_entry": 4, "base_resolution": 8,
        "desired_resolution": 256, "bound": 1.0}))
    conf.put("model.encode_points_for_colour", True)
    conf.put("model.nffb_wavelets", True)
    torch.manual_seed(0)
    model = IDRNetwork(conf.get_config("model"))
    network, bank = model.implicit_network, model.implicit_network.embed_model.embedder_obj
    assert bank.style_modulation == (embed_type == "StyleModNFFB")
    # each level covers the octave above the level before it, and finer bands start weaker
    frequency = bank.waves.norm(dim=-1)
    assert (frequency[1:].min(dim=1).values >= 0.95 * frequency[:-1].max(dim=1).values).all()
    points = torch.rand(500, 3) - 0.5
    size = bank.bands(points).abs().mean(dim=(0, 2))
    assert (size[1:] < size[:-1]).all()
    # starts as a surface around the origin: inside at the centre, outside further away
    directions = torch.nn.functional.normalize(torch.randn(200, 3), dim=1)
    assert network(torch.zeros(1, 3))[0, 0] < 0 and (network(0.95 * directions)[:, 0] > 0).float().mean() > 0.95
    # every level, and the steering between levels, can learn, for shape and for colour
    for encoder in (bank, model.rendering_network.point_encoder.embedder_obj):
        torch.nn.init.normal_(encoder.grid.levels[0].embedding.weight)
        encoder(points).square().sum().backward()
        unused = [name for name, p in encoder.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
        assert not unused


def test_wavelet_normals_are_continuous():
    torch.manual_seed(0)
    bank = WaveletFilterBank(n_levels=3)
    for level in bank.grid.levels:
        torch.nn.init.normal_(level.embedding.weight)
    face = torch.tensor([[0.25, 0.11, -0.32]])  # on a cell face of every level
    step = torch.tensor([[1e-4, 0.0, 0.0]])
    weights = torch.randn(bank.embeddings_dim)
    normals = [torch.autograd.grad((bank(x) @ weights).sum(), x)[0]
               for x in ((face - step).requires_grad_(), (face + step).requires_grad_())]
    assert torch.allclose(*normals, rtol=0.02, atol=0.05)


def test_hash_interpolation_is_continuous_with_gradient():
    grid = _HashGridMLP(3, 2, 512, 8)
    torch.nn.init.normal_(grid.embedding.weight)
    for sign in (1, -1):  # points on both sides of a cell face
        face = sign * torch.tensor([[0.25, 0.31, 0.47]])
        step = torch.tensor([[1e-5, 0.0, 0.0]])
        assert not torch.allclose(grid(face - step), grid(face + step), atol=1e-2)
        grid.interpolate = True
        assert torch.allclose(grid(face - step), grid(face + step), atol=1e-2)
        x = face.clone().requires_grad_(True)
        grid(x + 0.01).sum().backward()
        assert x.grad.abs().sum() > 0
        grid.interpolate = False

@pytest.mark.parametrize("interpolate", [False, True])
def test_joined_hash_levels_match_single_levels(interpolate):
    torch.manual_seed(0)
    grid = MultiResHashGridMLP(True, 3, 6, 2, 12, 8, 256)
    for level in grid.levels:
        level.interpolate = interpolate
        torch.nn.init.normal_(level.embedding.weight)
    points = torch.rand(300, 3) * 3 - 1
    one_by_one = torch.cat([level(points) for level in grid.levels], dim=-1)
    assert torch.allclose(grid.all_levels(points), one_by_one, atol=1e-5)


def test_ray_tracer_finds_a_known_surface():
    tracer = RayTracing(line_step_iters=3).eval()
    camera = torch.tensor([[0.0, 0.0, -2.5]])
    target = torch.rand(1, 400, 3) * 1.2 - 0.6
    rays = torch.nn.functional.normalize(target - camera[:, None], dim=-1)
    points, hit, distance = tracer(lambda x: x.norm(dim=-1) - 0.5, camera, torch.ones(400, dtype=torch.bool), rays)
    along = -(rays[0] @ camera[0])
    gap = (camera[0].norm() ** 2 - along ** 2).sqrt()  # closest the ray comes to the centre
    assert (hit == (gap < 0.5))[(gap - 0.5).abs() > 0.01].all()
    sure = gap < 0.49
    assert torch.allclose(distance[sure], (along - (0.25 - gap ** 2).clamp_min(0).sqrt())[sure], atol=1e-3)


def test_nvidia_only_encoder_names_an_alternative(monkeypatch):
    monkeypatch.setitem(NVIDIA_EMBEDDERS, "HashGridTcnn", ("missing_cuda_package", "X", "hashGridEncoderTcnn", "HashGrid"))
    with pytest.raises(RuntimeError, match="'HashGrid' is the closest"):
        Custom_Embedding_Network(3, [3, 64], "HashGridTcnn", 4, 5, 2, 16, 512, 1.0)


def sdf(points):
    return torch.from_numpy(synthetic.scene_sdf(points.cpu().numpy())).float()


def test_preview_mesh_is_not_mirrored(tmp_path):
    mesh = plots.get_surface_trace(str(tmp_path), 0, sdf, resolution=64, return_mesh=True)
    to_y_up = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])  # rotation applied to previews
    assert np.abs(synthetic.scene_sdf(mesh.vertices @ to_y_up)).max() < 0.03


def test_high_res_mesh_matches_shape():
    mesh = plots.get_surface_high_res_mesh(sdf, resolution=64)
    assert np.abs(synthetic.scene_sdf(mesh.vertices)).max() < 0.03


def test_chamfer_distance():
    a = torch.zeros(1, 3)
    b = torch.tensor([[0.0, 0.0, 2.0]])
    assert chamfer_distance(a, a).item() == 0
    assert chamfer_distance(a, b).item() == pytest.approx(8.0)  # 2^2 each way
