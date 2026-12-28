"""Turn a folder of photos into a scene that can be trained: scaled images, camera
positions, object masks and the object's size. Also usable on its own:

    python code/app/prepare.py PHOTOS SCENE
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from PIL import Image

from app.masks import check_model, load_masker

PHOTO_TYPES = (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp")
MIN_PHOTOS = 8
MARGIN = 1.1  # the object fills 1/1.1 of the unit sphere the training looks in


class PreparationError(Exception):
    """Something the user can fix, with a message that says how."""


def list_photos(folder):
    return sorted(name for name in os.listdir(folder) if name.lower().endswith(PHOTO_TYPES) and not name.startswith("."))


def scale_photos(source, target, max_side):
    """Copy the photos at training size. Returns ({copy: photo}, {left out photo:
    reason}, whether all photos have one size)."""
    os.makedirs(target)
    readable, left_out = [], {}
    for index, name in enumerate(list_photos(source)):
        try:
            with Image.open(os.path.join(source, name)) as photo:
                photo.load()
                readable.append((index, name, max(photo.size)))
        except OSError as error:
            left_out[name] = f"could not be read ({error})"
    if len(readable) < MIN_PHOTOS:
        raise PreparationError(f"Only {len(readable)} usable photos. At least {MIN_PHOTOS} are needed, and 30 to 60 work best.")
    # one factor for all, so photos cropped from the same camera keep the same focal length
    scale = min(1.0, max_side / max(side for _, _, side in readable))
    names, sizes = {}, set()
    for index, name, _ in readable:
        with Image.open(os.path.join(source, name)) as photo:
            exif = photo.getexif()
            # Keep the sensor's own orientation: upright and sideways shots from one
            # camera then share a size, and camera solving does not need "up".
            exif.pop(0x0112, None)
            size = tuple(max(1, round(side * scale)) for side in photo.size)
            photo = photo.convert("RGB").resize(size, Image.LANCZOS)
            names[f"{index:06d}.jpg"] = name
            photo.save(os.path.join(target, f"{index:06d}.jpg"), quality=97, subsampling=0, exif=exif)
            sizes.add(size)
    return names, left_out, len(sizes) == 1


def solve_cameras(images, work, one_size):
    """COLMAP: find every photo's position. Returns the undistorted reconstruction and its images."""
    import pycolmap

    database, sparse, flat = (os.path.join(work, name) for name in ("colmap.db", "sparse", "undistorted"))
    os.makedirs(sparse)
    # Photos of one size come from one camera and share its focal length. Otherwise they were
    # cropped or come from several cameras, so each gets its own.
    mode = pycolmap.CameraMode.SINGLE if one_size else pycolmap.CameraMode.PER_IMAGE
    features = pycolmap.FeatureExtractionOptions()
    features.sift.max_num_features = 4096  # the default 8192 makes matching on the CPU about 4 times slower
    pycolmap.extract_features(database, images, camera_mode=mode, extraction_options=features)
    pycolmap.match_exhaustive(database)
    models = pycolmap.incremental_mapping(database, images, sparse)
    if not models:
        raise PreparationError("The camera positions could not be found. Take more photos with at least two thirds overlap, "
                               "keep the object still and in focus, and avoid shiny or completely plain objects and backgrounds.")
    best = max(models, key=lambda index: models[index].num_reg_images())
    options = pycolmap.UndistortCameraOptions()
    options.blank_pixels = 0  # crop instead of adding black borders
    pycolmap.undistort_images(flat, os.path.join(sparse, str(best)), images, undistort_options=options)
    return pycolmap.Reconstruction(os.path.join(flat, "sparse")), os.path.join(flat, "images")


def camera_matrices(reconstruction):
    """{image name: (K, 4x4 world-to-camera)}, with K for pixel centres at whole numbers."""
    cameras = {}
    for image in reconstruction.images.values():
        if not image.has_pose:
            continue
        K = np.array(image.camera.calibration_matrix())
        K[:2, 2] -= 0.5  # COLMAP puts pixel centres at .5
        pose = image.cam_from_world() if callable(image.cam_from_world) else image.cam_from_world
        cameras[image.name] = K, np.vstack([pose.matrix(), [0, 0, 0, 1]])
    return cameras


# Where "up" points in the stored pixels (x right, y down), by EXIF orientation
UP_IN_IMAGE = {3: (0, 1), 6: (-1, 0), 8: (1, 0)}


def photo_up(path):
    with Image.open(path) as photo:
        return UP_IN_IMAGE.get(photo.getexif().get(0x0112), (0, -1))


def upright(cameras, ups):
    """The rotation that turns the scene so that z points up. ups holds each photo's up direction
    in its pixels. Photos are rarely tilted sideways, so their left-right directions are all level."""
    up, right = [], []
    for name, (_, pose) in cameras.items():
        x, y = ups[name]
        up.append(np.array([x, y, 0]) @ pose[:3, :3])
        right.append(np.array([-y, x, 0]) @ pose[:3, :3])
    mean = np.sum(up, axis=0)
    _, spread, axes = np.linalg.svd(np.array(right))
    # photos taken from one side only leave the level plane undefined
    z = axes[2] * np.sign(axes[2] @ mean) if spread[1] > 0.3 * spread[0] else mean
    z = z / np.linalg.norm(z)
    x = np.cross(z, np.eye(3)[np.abs(z).argmin()])
    x = x / np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def seen_in_masks(points, cameras, masks):
    """For each point, the share of cameras facing it whose mask contains it."""
    hits = np.zeros(len(points))
    for name, (K, pose) in cameras.items():
        local = points @ pose[:3, :3].T + pose[:3, 3]
        front = local[:, 2] > 1e-6
        pixels = local[front] @ K.T
        u, v = np.round(pixels[:, :2] / pixels[:, 2:]).astype(np.int64).T
        height, width = masks[name].shape
        inside = (u >= 0) & (v >= 0) & (u < width) & (v < height)
        found = np.zeros(inside.shape, bool)
        found[inside] = masks[name][v[inside], u[inside]]
        hits[np.flatnonzero(front)] += found
    return hits / len(cameras)


def refill_mask(image, mask, pixels):
    """Add the part of the object that a mask lost. pixels are the object's surface points seen
    from this camera, which must all lie inside a complete mask. A complete mask is returned as it is."""
    height, width = mask.shape
    side = max(height, width)
    u, v = pixels.T
    u, v = pixels[(u >= 0) & (v >= 0) & (u < width) & (v < height)].astype(int).T
    near = cv2.dilate(mask.astype(np.uint8), np.ones((2 * (side // 150) + 1,) * 2))
    outside = near[v, u] == 0
    lost = np.zeros((height, width), np.float32)
    lost[v[outside], u[outside]] = 1
    window = side // 16 | 1
    # Good masks had at most 4 stray points together, from matching errors
    if cv2.boxFilter(lost, -1, (window, window), normalize=False).max() < 10:
        return mask

    def disc(r):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

    # At 400 pixels: the area covered by the points is probably object. GrabCut finds its edge.
    scale = min(1, 400 / side)
    size = max(1, round(width * scale)), max(1, round(height * scale))
    known = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_AREA) > 0
    points = np.zeros(size[::-1], np.uint8)
    points[np.minimum((v * scale).astype(int), size[1] - 1), np.minimum((u * scale).astype(int), size[0] - 1)] = 1
    points[cv2.boxFilter(points.astype(np.float32), -1, (25, 25), normalize=False) < 4] = 0  # strays
    covered = cv2.morphologyEx(cv2.dilate(points, disc(3)), cv2.MORPH_CLOSE, disc(14)) > 0
    labels = np.full(known.shape, cv2.GC_BGD, np.uint8)
    labels[cv2.dilate((covered | known).astype(np.uint8), disc(12)) > 0] = cv2.GC_PR_BGD
    labels[covered] = cv2.GC_PR_FGD
    labels[(points > 0) | known] = cv2.GC_FGD
    cv2.grabCut(cv2.resize(image, size, interpolation=cv2.INTER_AREA), labels, None,
                np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    found = np.isin(labels, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    found = cv2.morphologyEx(found, cv2.MORPH_OPEN, disc(2)).astype(np.float32)
    return mask | (cv2.resize(found, (width, height), interpolation=cv2.INTER_LINEAR) > 0.5)


def share_in_masks(tracks, masks):
    """For each 3D point, the share of the pixels it was matched in that lie inside their masks."""
    return np.array([np.mean([masks[name][min(int(v), masks[name].shape[0] - 1), min(int(u), masks[name].shape[1] - 1)]
                              for name, u, v in track]) for track in tracks])


def agree_on_object(images, masks, cameras, points, tracks, passes=2):
    """Make the masks show the same object in every photo, for example with or without its base.
    tracks holds, for each 3D point, the photos and pixels it was matched in. A point belongs to the
    object if at least 60% of those pixels are inside their masks."""
    masks = dict(masks)
    for _ in range(passes):  # refilled masks bring in more points
        on_object = points[share_in_masks(tracks, masks) >= 0.6]
        if len(on_object) == 0:
            break
        for name, (K, pose) in cameras.items():
            local = on_object @ pose[:3, :3].T + pose[:3, 3]
            seen = local[local[:, 2] > 1e-6] @ K.T
            masks[name] = refill_mask(images[name], masks[name], seen[:, :2] / seen[:, 2:])
    return masks


def object_sphere(points, cameras, masks, agreement=0.9):
    """Centre and radius of the object: carve the volume all masks agree on, twice."""
    inliers = points[seen_in_masks(points, cameras, masks) >= agreement]
    if len(inliers) < 20:
        raise PreparationError("The masks and camera positions do not agree on one object. Check the masks: the same object should be cut out in every photo.")
    centre = np.median(inliers, axis=0)
    # start generously; plain areas of the object have no points
    radius = 3 * np.percentile(np.linalg.norm(inliers - centre, axis=1), 95)
    unit = np.stack(np.meshgrid(*[np.linspace(-1, 1, 64)] * 3, indexing="ij"), -1).reshape(-1, 3)
    for _ in range(2):
        volume = centre + radius * unit
        volume = volume[seen_in_masks(volume, cameras, masks) >= agreement]
        if len(volume) == 0:
            break
        low, high = volume.min(0), volume.max(0)
        centre, step = (low + high) / 2, 2 * radius / 63
        radius = np.linalg.norm(volume - centre, axis=1).max() + step
    return centre, radius * MARGIN


def write_scene(scene, images, cameras, masks, centre, radius, points=None):
    for folder in ("image", "mask"):
        os.makedirs(os.path.join(scene, folder), exist_ok=True)
    scale = np.diag([radius, radius, radius, 1.0])
    scale[:3, 3] = centre
    matrices = {}
    for index, name in enumerate(sorted(cameras)):
        K, pose = cameras[name]
        Image.open(os.path.join(images, name)).save(os.path.join(scene, "image", f"{index:06d}.png"))
        Image.fromarray(masks[name].astype(np.uint8) * 255).save(os.path.join(scene, "mask", f"{index:06d}.png"))
        K4 = np.eye(4)
        K4[:3, :3] = K
        matrices[f"world_mat_{index}"] = K4 @ pose
        matrices[f"scale_mat_{index}"] = scale
    if points is not None:
        np.save(os.path.join(scene, "points.npy"), points)
    # last, because the app treats a scene without it as unfinished
    np.savez(os.path.join(scene, "cameras.npz"), **matrices)


def prepare_scene(photos, scene, masker=None, max_side=1600, report=lambda fraction, text: None):
    """Returns a summary: how many photos are used and which were left out, with reasons."""
    if not os.path.isdir(photos):
        raise PreparationError(f"Photo folder not found: {photos}")
    if os.path.exists(scene) and os.listdir(scene):
        raise PreparationError(f"The scene folder is not empty: {scene}")
    if masker is None:
        check_model()  # say so now, but load it only once the cameras are found
    work = os.path.join(scene, "work")
    os.makedirs(work)

    report(0.0, "Scaling photos")
    scaled = os.path.join(work, "photos")
    names, left_out, one_size = scale_photos(photos, scaled, max_side)
    report(0.1, f"Finding camera positions for {len(names)} photos")
    reconstruction, images = solve_cameras(scaled, work, one_size)
    cameras = camera_matrices(reconstruction)
    for copy, name in names.items():
        if copy not in cameras:
            left_out[name] = "its camera position could not be found"
    if len(cameras) < MIN_PHOTOS:
        raise PreparationError(f"Camera positions were found for only {len(cameras)} of {len(names)} photos. "
                               "Take more photos with at least two thirds overlap.")

    masker = masker or load_masker()
    masks, pixels = {}, {}
    for index, name in enumerate(sorted(cameras)):
        report(0.6 + 0.35 * index / len(cameras), f"Cutting out the object: photo {index + 1} of {len(cameras)}")
        pixels[name] = np.asarray(Image.open(os.path.join(images, name)).convert("RGB"))
        masks[name] = masker(pixels[name])
    report(0.95, "Comparing the masks")
    solved = reconstruction.images
    points = np.array([point.xyz for point in reconstruction.points3D.values()])
    turn = upright(cameras, {name: photo_up(os.path.join(photos, names[name])) for name in cameras})
    points = points @ turn.T
    back = np.eye(4)
    back[:3, :3] = turn.T
    cameras = {name: (K, pose @ back) for name, (K, pose) in cameras.items()}
    tracks = [[(solved[e.image_id].name, *solved[e.image_id].points2D[e.point2D_idx].xy) for e in point.track.elements]
              for point in reconstruction.points3D.values()]
    masks = agree_on_object(pixels, masks, cameras, points, tracks)
    report(0.97, "Measuring the object")
    centre, radius = object_sphere(points, cameras, masks)
    # Well measured points on the object: training uses them as known places of the surface
    errors = np.array([point.error for point in reconstruction.points3D.values()])
    reliable = (share_in_masks(tracks, masks) >= 0.6) & (errors < 1.5) & np.array([len(track) >= 3 for track in tracks])
    write_scene(scene, images, cameras, masks, centre, radius, points[reliable] if reliable.sum() >= 50 else None)
    summary = {"photos": os.path.abspath(photos), "used": len(cameras), "left_out": left_out}
    with open(os.path.join(scene, "preparation.json"), "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    shutil.rmtree(work, ignore_errors=True)
    report(1.0, f"Ready: {len(cameras)} photos")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photos")
    parser.add_argument("scene")
    parser.add_argument("--max_side", type=int, default=1600)
    a = parser.parse_args()
    try:
        result = prepare_scene(a.photos, a.scene, max_side=a.max_side,
                               report=lambda fraction, text: print(f"{fraction:4.0%} {text}", flush=True))
    except PreparationError as error:
        sys.exit(str(error))
    for name, reason in result["left_out"].items():
        print(f"Left out {name}: {reason}")
