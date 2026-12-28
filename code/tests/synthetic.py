"""Small synthetic scene for tests: no download, no OpenGL.

Ray-traces a deliberately asymmetric object (two spheres) so that a mirrored or
rotated reconstruction is detectable. Follows DATA_CONVENTION.md.
"""
import argparse
import os

import imageio.v2 as imageio
import numpy as np

# centre, radius, colour
SPHERES = [
    (np.array([0.0, 0.0, 0.0]), 0.45, np.array([0.9, 0.3, 0.2])),
    (np.array([0.5, 0.15, 0.0]), 0.2, np.array([0.2, 0.4, 0.9])),
]


def scene_sdf(points):
    return np.min([np.linalg.norm(points - c, axis=-1) - r for c, r, _ in SPHERES], axis=0)


def look_at(cam):
    """World-to-camera rotation, OpenCV axes (x right, y down, z forward)."""
    z = -cam / np.linalg.norm(cam)
    x = np.cross(z, np.array([0.0, 0.0, 1.0]))
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def render(K, R, cam, height, width):
    v, u = np.mgrid[0:height, 0:width].astype(np.float64)
    dirs = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ R
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    depth = np.full((height, width), np.inf)
    image = np.zeros((height, width, 3))
    light = np.array([0.4, 0.3, 0.86])
    for centre, radius, colour in SPHERES:
        oc = cam - centre
        b = dirs @ oc
        disc = b ** 2 - (oc @ oc - radius ** 2)
        t = np.where(disc > 0, -b - np.sqrt(np.maximum(disc, 0)), np.inf)
        hit = t < depth
        normals = (cam + t[hit][:, None] * dirs[hit] - centre) / radius
        image[hit] = colour * (0.4 + 0.6 * np.clip(normals @ light, 0, 1))[:, None]
        depth[hit] = t[hit]
    return image, np.isfinite(depth)


def write_scene(scan_dir, n_views=8, height=48, width=64):
    for sub in ("image", "mask"):
        os.makedirs(os.path.join(scan_dir, sub), exist_ok=True)
    K = np.array([[1.2 * width, 0, width / 2], [0, 1.2 * width, height / 2], [0, 0, 1.0]])
    cameras = {}
    for i in range(n_views):
        angle = 2 * np.pi * i / n_views
        cam = 2.6 * np.array([np.cos(angle), np.sin(angle), 0.35 + 0.25 * (i % 2)])
        R = look_at(cam)
        image, mask = render(K, R, cam, height, width)
        imageio.imwrite(os.path.join(scan_dir, "image", f"{i:03d}.png"), (image * 255).astype(np.uint8))
        imageio.imwrite(os.path.join(scan_dir, "mask", f"{i:03d}.png"), (mask * 255).astype(np.uint8))
        world = np.eye(4)
        world[:3, :3] = K @ R
        world[:3, 3] = -K @ R @ cam
        cameras[f"world_mat_{i}"] = world
        cameras[f"scale_mat_{i}"] = np.eye(4)
    np.savez(os.path.join(scan_dir, "cameras.npz"), **cameras)
    np.savez(os.path.join(scan_dir, "cameras_linear_init.npz"), **cameras)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan_dir")
    parser.add_argument("--views", type=int, default=8)
    parser.add_argument("--height", type=int, default=48)
    parser.add_argument("--width", type=int, default=64)
    a = parser.parse_args()
    write_scene(a.scan_dir, a.views, a.height, a.width)
