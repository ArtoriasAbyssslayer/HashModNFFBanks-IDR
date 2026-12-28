import torch
import numpy as np
import math

# ------------------------------
# MSE
# ------------------------------
def mse(image_pred, image_ground_truth, valid_mask=None, reduction='mean'):
    value = (image_pred - image_ground_truth) ** 2
    if valid_mask is not None:
        value = value[valid_mask]
    if reduction == 'mean':
        return torch.mean(value)
    return value

# ------------------------------
# PSNR
# ------------------------------
def psnr(image_pred, image_ground_truth, valid_mask=None, reduction='mean'):
    return -10 * torch.log10(mse(image_pred, image_ground_truth, valid_mask, reduction))

# ------------------------------
# Torch PSNR
# ------------------------------
def torch_psnr(rgb_prediction, rgb_ground_truth, valid_mask=None):
    from torchmetrics import PeakSignalNoiseRatio
    psnr_metric = PeakSignalNoiseRatio(data_range=1.0, multichannel=True)
    value = psnr_metric(rgb_prediction, rgb_ground_truth)
    if valid_mask is not None:
        value = value[valid_mask]
    return value

# ------------------------------
# Numpy PSNR
# ------------------------------
def calculate_psnr(img1, img2, mask=None):
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    if mask is not None:
        mse_value = np.mean(((img1 - img2) ** 2)[mask])
    else:
        mse_value = np.mean((img1 - img2) ** 2)
    if mse_value == 0:
        return float('inf')
    return 20 * math.log10(1.0 / math.sqrt(mse_value))

# ------------------------------
# SSIM
# ------------------------------
def ssim_similarity(image_pred, image_ground_truth, reduction='elementwise_mean'):
    from torchmetrics.image import StructuralSimilarityIndexMeasure as SSIMMeasure
    ssim_metric = SSIMMeasure(data_range=1.0, reduction=reduction)
    img1 = torch.from_numpy(image_pred).permute(2, 0, 1).unsqueeze(0).float()
    img2 = torch.from_numpy(image_ground_truth).permute(2, 0, 1).unsqueeze(0).float()
    ssim_value = ssim_metric(img1, img2)
    return ssim_value.item()

# ------------------------------
# LPIPS
# ------------------------------
def calculate_lpips(img1, img2):
    import lpips
    lpips_model = lpips.LPIPS(net='alex')
    img1_tensor = torch.from_numpy(img1).permute(2, 0, 1).unsqueeze(0).float()
    img2_tensor = torch.from_numpy(img2).permute(2, 0, 1).unsqueeze(0).float()
    lpips_distance = lpips_model(img1_tensor, img2_tensor).item()
    return lpips_distance

# ------------------------------
# PLY Reader
# ------------------------------
def read_ply(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()
    data_start = lines.index('end_header\n') + 1
    data = np.loadtxt(lines[data_start:], usecols=(0,1,2))
    return torch.from_numpy(data).float()

# ------------------------------
# Chamfer Distance
# ------------------------------
def chamfer_distance(point_cloud1, point_cloud2, sample_size=10000):
    """
    Symmetric Chamfer distance between [N,3] and [M,3] point clouds: the mean squared
    nearest-neighbour distance in each direction, summed (pytorch3d's default definition).
    Clouds larger than sample_size are randomly subsampled.
    """
    def subsample(points):
        if points.shape[0] <= sample_size:
            return points
        return points[torch.randperm(points.shape[0], device=points.device)[:sample_size]]

    distances = torch.cdist(subsample(point_cloud1), subsample(point_cloud2))
    return distances.min(dim=1)[0].square().mean() + distances.min(dim=0)[0].square().mean()
