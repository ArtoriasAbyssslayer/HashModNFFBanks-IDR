import os
import cv2
import torch
import numpy as np

import utils.general as utils
from utils import rend_util

class SceneDataset(torch.utils.data.Dataset):
    """One scene: images, object masks and cameras (see DATA_CONVENTION.md).

    With a scan_id the scene is data/<data_dir>/scan<scan_id>. With scan_id=None, data_dir is
    the scene folder itself and may be anywhere on disk. The resolution is read from the
    images; img_res from the config is only a cross-check. Images whose longer side exceeds
    max_side are scaled down to it, together with their masks and camera intrinsics. Images may
    differ in size, for example when each was cropped around the object.
    """

    def __init__(self,
                 train_cameras,
                 data_dir,
                 img_res=None,
                 scan_id=0,
                 cam_file=None,
                 max_side=None
                 ):

        self.instance_dir = os.path.join(utils.PROJECT_ROOT, 'data', data_dir)
        if scan_id is not None:
            self.instance_dir = os.path.join(self.instance_dir, 'scan{0}'.format(scan_id))
        if not os.path.isdir(self.instance_dir):
            raise FileNotFoundError('Scene folder not found: {0}'.format(self.instance_dir))

        self.sampling_idx = None
        self.train_cameras = train_cameras

        image_dir = '{0}/image'.format(self.instance_dir)
        image_paths = sorted(utils.glob_imgs(image_dir))
        mask_dir = '{0}/mask'.format(self.instance_dir)
        mask_paths = sorted(utils.glob_imgs(mask_dir))

        self.n_images = len(image_paths)
        if self.n_images == 0 or len(mask_paths) != self.n_images:
            raise ValueError('{0} needs one mask per image, found {1} images and {2} masks'.format(
                self.instance_dir, self.n_images, len(mask_paths)))

        self.cam_file = '{0}/cameras.npz'.format(self.instance_dir)
        if cam_file is not None:
            self.cam_file = '{0}/{1}'.format(self.instance_dir, cam_file)

        camera_dict = np.load(self.cam_file)
        scale_mats = [camera_dict['scale_mat_%d' % idx].astype(np.float32) for idx in range(self.n_images)]
        world_mats = [camera_dict['world_mat_%d' % idx].astype(np.float32) for idx in range(self.n_images)]

        self.intrinsics_all = []
        self.pose_all = []
        for scale_mat, world_mat in zip(scale_mats, world_mats):
            P = world_mat @ scale_mat
            P = P[:3, :4]
            intrinsics, pose = rend_util.load_K_Rt_from_P(None, P)
            self.intrinsics_all.append(torch.from_numpy(intrinsics).float())
            self.pose_all.append(torch.from_numpy(pose).float())

        # Optional: points measured on the object's surface, in world coordinates
        self.surface_points = None
        points_file = '{0}/points.npy'.format(self.instance_dir)
        if os.path.exists(points_file):
            to_unit_sphere = np.linalg.inv(camera_dict['scale_mat_0'])
            points = np.load(points_file) @ to_unit_sphere[:3, :3].T + to_unit_sphere[:3, 3]
            self.surface_points = torch.from_numpy(points).float()

        images = [rend_util.load_rgb(path) for path in image_paths]
        masks = [rend_util.load_mask(path) for path in mask_paths]
        sizes = [list(image.shape[1:]) for image in images]
        for path, mask, size in zip(mask_paths, masks, sizes):
            if list(mask.shape) != size:
                raise ValueError('Mask {0} is {1}, but its image is {2}'.format(path, list(mask.shape), size))
        largest = [max(side) for side in zip(*sizes)]
        if img_res is not None and list(img_res) != largest:
            print('Using image size {0} from the files, not {1} from the config'.format(largest, list(img_res)))

        if max_side and max(largest) > max_side:
            for i, size in enumerate(sizes):
                scaled = [max(1, round(side * max_side / max(largest))) for side in size]
                images[i] = cv2.resize(images[i].transpose(1, 2, 0), scaled[::-1],
                                       interpolation=cv2.INTER_AREA).transpose(2, 0, 1)
                masks[i] = cv2.resize(masks[i].astype(np.uint8), scaled[::-1], interpolation=cv2.INTER_NEAREST) > 0
                # Pixel coordinates are pixel centres: x' + 0.5 = scale * (x + 0.5)
                sy, sx = scaled[0] / size[0], scaled[1] / size[1]
                to_scaled = torch.eye(4)
                to_scaled[0, 0], to_scaled[0, 2] = sx, 0.5 * sx - 0.5
                to_scaled[1, 1], to_scaled[1, 2] = sy, 0.5 * sy - 0.5
                self.intrinsics_all[i] = to_scaled @ self.intrinsics_all[i]
                sizes[i] = scaled

        # Smaller images get a white, masked-out border on the right and bottom, which leaves
        # their pixel coordinates and cameras as they are. The border is never sampled.
        self.img_res = [max(side) for side in zip(*sizes)]
        self.image_sizes = sizes
        self.rgb_images, self.object_masks = [], []
        for image, mask, (height, width) in zip(images, masks, sizes):
            if [height, width] != self.img_res:
                border = ((0, self.img_res[0] - height), (0, self.img_res[1] - width))
                image = np.pad(image, ((0, 0), *border), constant_values=1.0)
                mask = np.pad(mask, border, constant_values=False)
            self.rgb_images.append(torch.from_numpy(image.reshape(3, -1).transpose(1, 0)).float())
            self.object_masks.append(torch.from_numpy(mask.reshape(-1)).bool())
        self.total_pixels = self.img_res[0] * self.img_res[1]

    def __len__(self):
        return self.n_images
   
    def __getitem__(self, idx):
        uv = np.mgrid[0:self.img_res[0], 0:self.img_res[1]].astype(np.int32)
        uv = torch.from_numpy(np.flip(uv, axis=0).copy()).float()
        uv = uv.reshape(2, -1).transpose(1, 0)

        sample = {
            "object_mask": self.object_masks[idx],
            "uv": uv,
            "intrinsics": self.intrinsics_all[idx],
        }

        ground_truth = {
            "rgb": self.rgb_images[idx]
        }

        if self.sampling_idx is not None:
            chosen = self.sampling_idx
            height, width = self.image_sizes[idx]
            if [height, width] != self.img_res:  # move samples from the border into the image
                rows, columns = chosen // self.img_res[1], chosen % self.img_res[1]
                chosen = (rows % height) * self.img_res[1] + columns % width
            ground_truth["rgb"] = self.rgb_images[idx][chosen, :]
            sample["object_mask"] = self.object_masks[idx][chosen]
            sample["uv"] = uv[chosen, :]

        if not self.train_cameras:
            sample["pose"] = self.pose_all[idx]

        return idx, sample, ground_truth

    def collate_fn(self, batch_list):
        # get list of dictionaries and returns input, ground_true as dictionary for all batch instances
        batch_list = zip(*batch_list)

        all_parsed = []
        for entry in batch_list:
            if type(entry[0]) is dict:
                # make them all into a new dict
                ret = {}
                for k in entry[0].keys():
                    ret[k] = torch.stack([obj[k] for obj in entry])
                all_parsed.append(ret)
            else:
                all_parsed.append(torch.LongTensor(entry))

        return tuple(all_parsed)

    def change_sampling_idx(self, sampling_size):
        if sampling_size == -1:
            self.sampling_idx = None
        else:
            self.sampling_idx = torch.randperm(self.total_pixels)[:sampling_size]

    def get_scale_mat(self):
        return np.load(self.cam_file)['scale_mat_0']

    def get_gt_pose(self, scaled=False):
        # Load gt pose without normalization to unit sphere
        camera_dict = np.load(self.cam_file)
        world_mats = [camera_dict['world_mat_%d' % idx].astype(np.float32) for idx in range(self.n_images)]
        scale_mats = [camera_dict['scale_mat_%d' % idx].astype(np.float32) for idx in range(self.n_images)]

        pose_all = []
        for scale_mat, world_mat in zip(scale_mats, world_mats):
            P = world_mat
            if scaled:
                P = world_mat @ scale_mat
            P = P[:3, :4]
            _, pose = rend_util.load_K_Rt_from_P(None, P)
            pose_all.append(torch.from_numpy(pose).float())

        return torch.cat([p.float().unsqueeze(0) for p in pose_all], 0)

    def get_pose_init(self):
        # get noisy initializations obtained with the linear method
        cam_file = '{0}/cameras_linear_init.npz'.format(self.instance_dir)
        camera_dict = np.load(cam_file)
        scale_mats = [camera_dict['scale_mat_%d' % idx].astype(np.float32) for idx in range(self.n_images)]
        world_mats = [camera_dict['world_mat_%d' % idx].astype(np.float32) for idx in range(self.n_images)]

        init_pose = []
        for scale_mat, world_mat in zip(scale_mats, world_mats):
            P = world_mat @ scale_mat
            P = P[:3, :4]
            _, pose = rend_util.load_K_Rt_from_P(None, P)
            init_pose.append(pose)
        init_pose = torch.cat([torch.Tensor(pose).float().unsqueeze(0) for pose in init_pose], 0)
        init_quat = rend_util.rot_to_quat(init_pose[:, :3, :3])
        init_quat = torch.cat([init_quat, init_pose[:, :3, 3]], 1)

        return init_quat
