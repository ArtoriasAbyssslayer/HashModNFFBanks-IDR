import math
import os
import shutil
from datetime import datetime
from pyhocon import ConfigFactory
import sys
import threading
import torch
from model.embeddings.hashGridEmbedding import MultiResHashGridMLP
import utils.general as utils
import utils.plots as plt

from torch.utils.tensorboard import SummaryWriter
from utils.device import configure, empty_cache, select_hardware, to_device


class IDRTrainRunner():
    """Trains one scene.

    A user interface can pass `on_progress`, called with a dict of plain numbers after every
    step, and call `request_stop()` from another thread to end training after the current
    step with a checkpoint saved.
    """
    def __init__(self,**kwargs):
        self.hardware = select_hardware(kwargs.get('gpu_index', 'auto'))
        self.device = self.hardware.device
        configure(self.hardware)
        print('Hardware: {0}'.format(self.hardware))
        self.on_progress = kwargs.get('on_progress')
        self._stop = threading.Event()
        torch.set_default_dtype(torch.float32)
        
        # Load Training Parameters
        self.conf = ConfigFactory.parse_file(kwargs['conf'])
        self.batch_size = kwargs['batch_size']
        self.nepochs = kwargs['nepochs']
        self.exps_folder_name = kwargs['exps_folder_name']
        self.train_cameras = kwargs['train_cameras']
        self.expname = self.conf.get_string('train.expname') + kwargs['expname']
        # data_dir is a scene folder anywhere on disk and replaces the config's dataset and scan id
        data_dir = kwargs.get('data_dir')
        scan_id = kwargs['scan_id'] if kwargs['scan_id'] != -1 else self.conf.get_int('dataset.scan_id', default=-1)
        if data_dir:
            data_dir = os.path.abspath(data_dir)
            scan_id = os.path.basename(data_dir)

        # Evaluate while training Parameters - Validation Slope
        self.validation_slope_print = kwargs['validation_slope_print']
        self.calc_image_similarity = kwargs['calc_image_similarity']
        self.eval_epochs = 49
        if scan_id != -1:
            self.expname = self.expname + '_{0}'.format(scan_id)

        if kwargs['is_continue'] and kwargs['timestamp'] == 'latest':
            if os.path.exists(os.path.join(utils.PROJECT_ROOT, kwargs['exps_folder_name'],self.expname)):
                timestamps = os.listdir(os.path.join(utils.PROJECT_ROOT, kwargs['exps_folder_name'],self.expname))
                if (len(timestamps)) == 0:
                    is_continue = False
                    timestamp = None
                else:
                    timestamp = sorted(timestamps)[-1]
                    is_continue = True
            else:
                is_continue = False
                timestamp = None
        else:
            timestamp = kwargs['timestamp']
            is_continue = kwargs['is_continue']

        utils.mkdir_ifnotexists(os.path.join(utils.PROJECT_ROOT, self.exps_folder_name))
        self.expdir = os.path.join(utils.PROJECT_ROOT,  self.exps_folder_name, self.expname)
        utils.mkdir_ifnotexists(self.expdir)
        self.timestamp = '{:%Y_%m_%d_%H_%M_%S}'.format(datetime.now())
        utils.mkdir_ifnotexists(os.path.join(self.expdir, self.timestamp))

        self.plots_dir = os.path.join(self.expdir, self.timestamp, 'plots')
        utils.mkdir_ifnotexists(self.plots_dir)

        # create checkpoints dirs
        self.checkpoints_path = os.path.join(self.expdir, self.timestamp, 'checkpoints')
        utils.mkdir_ifnotexists(self.checkpoints_path)
        self.model_params_subdir = "ModelParameters"
        self.optimizer_params_subdir = "OptimizerParameters"
        self.scheduler_params_subdir = "SchedulerParameters"

        utils.mkdir_ifnotexists(os.path.join(self.checkpoints_path, self.model_params_subdir))
        utils.mkdir_ifnotexists(os.path.join(self.checkpoints_path, self.optimizer_params_subdir))
        utils.mkdir_ifnotexists(os.path.join(self.checkpoints_path, self.scheduler_params_subdir))

        if self.train_cameras:
            self.optimizer_cam_params_subdir = "OptimizerCamParameters"
            self.cam_params_subdir = "CamParameters"

            utils.mkdir_ifnotexists(os.path.join(self.checkpoints_path, self.optimizer_cam_params_subdir))
            utils.mkdir_ifnotexists(os.path.join(self.checkpoints_path, self.cam_params_subdir))

        # os.system("""cp -r {0} "{1}" """.format(kwargs['conf'], os.path.join(self.expdir, self.timestamp, 'runconf.conf')))
        source = kwargs['conf']
        destination = os.path.join(self.expdir, self.timestamp, 'runconf.conf')

        if os.path.isdir(source):
            shutil.copytree(source, destination)
        else:
            shutil.copy2(source, destination)

        print('shell command : {0}'.format(' '.join(sys.argv)))

        print('Loading data ...')

        dataset_conf = self.conf.get_config('dataset')
        if kwargs['scan_id'] != -1:
            dataset_conf['scan_id'] = kwargs['scan_id']
        if data_dir:
            dataset_conf['data_dir'] = data_dir
            dataset_conf['scan_id'] = None

        self.train_dataset = utils.get_class(self.conf.get_string('train.dataset_class'))(self.train_cameras,
                                                                                          **dataset_conf)

        print('Finish loading data ...')

        self.train_dataloader = torch.utils.data.DataLoader(self.train_dataset,
                                                            batch_size=self.batch_size,
                                                            shuffle=True,
                                                            collate_fn=self.train_dataset.collate_fn
                                                            )
        self.plot_dataloader = torch.utils.data.DataLoader(self.train_dataset,
                                                           batch_size=self.conf.get_int('plot.plot_nimgs'),
                                                           shuffle=True,
                                                           collate_fn=self.train_dataset.collate_fn
                                                           )

        
        self.model_conf = self.conf.get_config('model')
        self.model = utils.get_class(self.conf.get_string('train.model_class'))(conf=self.conf.get_config('model'))
        self.model.to(self.device)

        self.loss = utils.get_class(self.conf.get_string('train.loss_class'))(**self.conf.get_config('loss'))

        self.lr = self.conf.get_float('train.learning_rate')
        # How much faster the hash grid tables learn than the networks. 1 by default, as in the thesis
        grid_lr_factor = self.conf.get_float('train.grid_lr_factor', default=1.0)
        self.grids = [module for module in self.model.modules() if isinstance(module, MultiResHashGridMLP)]
        self.steps_done = 0
        if grid_lr_factor != 1:
            tables = [level.embedding.weight for grid in self.grids for level in grid.levels]
            others = [p for p in self.model.parameters() if not any(p is table for table in tables)]
            groups = [{'params': others}] + ([{'params': tables, 'lr': self.lr * grid_lr_factor}] if tables else [])
            self.optimizer = torch.optim.Adam(groups, lr=self.lr)
        else:
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.sched_milestones = self.conf.get_list('train.sched_milestones', default=[])
        self.sched_factor = self.conf.get_float('train.sched_factor', default=0.0)
        self.scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer, self.sched_milestones, gamma=self.sched_factor)

        # settings for camera optimization
        if self.train_cameras:
            num_images = len(self.train_dataset)
            self.pose_vecs = torch.nn.Embedding(num_images, 7, sparse=True).to(self.device)
            self.pose_vecs.weight.data.copy_(self.train_dataset.get_pose_init())

            self.optimizer_cam = torch.optim.SparseAdam(self.pose_vecs.parameters(), self.conf.get_float('train.learning_rate_cam'))

        # Off (0) by default, so thesis configs reproduce their results. Otherwise the learning rate falls and the
        # mask loss sharpens over this many steps. The epoch milestones above are never reached in short runs.
        self.schedule_steps = self.conf.get_int('train.schedule_steps', default=0)
        if self.schedule_steps:
            self.base_alpha = self.loss.alpha
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda _: self.lr_scale())

        self.start_epoch = 0
        if is_continue:
            old_checkpnts_dir = os.path.join(self.expdir, timestamp, 'checkpoints')

            saved_model_state = torch.load(
                os.path.join(old_checkpnts_dir, 'ModelParameters', str(kwargs['checkpoint']) + ".pth"), map_location=self.device)
            self.model.load_state_dict(saved_model_state["model_state_dict"])
            self.start_epoch = saved_model_state['epoch']
            self.steps_done = self.start_epoch * len(self.train_dataloader)
            data = torch.load(
                os.path.join(old_checkpnts_dir, 'OptimizerParameters', str(kwargs['checkpoint']) + ".pth"), map_location=self.device)
            self.optimizer.load_state_dict(data["optimizer_state_dict"])

            data = torch.load(
                os.path.join(old_checkpnts_dir, self.scheduler_params_subdir, str(kwargs['checkpoint']) + ".pth"), map_location=self.device)
            self.scheduler.load_state_dict(data["scheduler_state_dict"])

            if self.train_cameras:
                data = torch.load(
                    os.path.join(old_checkpnts_dir, self.optimizer_cam_params_subdir, str(kwargs['checkpoint']) + ".pth"), map_location=self.device)
                self.optimizer_cam.load_state_dict(data["optimizer_cam_state_dict"])

                data = torch.load(
                    os.path.join(old_checkpnts_dir, self.cam_params_subdir, str(kwargs['checkpoint']) + ".pth"), map_location=self.device)
                self.pose_vecs.load_state_dict(data["pose_vecs_state_dict"])

        self.num_pixels = self.conf.get_int('train.num_pixels')
        self.total_pixels = self.train_dataset.total_pixels
        self.img_res = self.train_dataset.img_res
        # Off by default, so thesis configs reproduce their results
        self.surface_points_weight = self.conf.get_float('train.surface_points_weight', default=0.0)
        self.surface_points = None
        if self.surface_points_weight > 0 and self.train_dataset.surface_points is not None:
            self.surface_points = self.train_dataset.surface_points.to(self.device)
        self.n_batches = len(self.train_dataloader)
        self.plot_freq = self.conf.get_int('train.plot_freq')
        self.plot_conf = self.conf.get_config('plot')

        self.alpha_milestones = self.conf.get_list('train.alpha_milestones', default=[])
        self.alpha_factor = self.conf.get_float('train.alpha_factor', default=0.0)
        for acc in self.alpha_milestones:
            if self.start_epoch > acc and not self.schedule_steps:
                self.loss.alpha = self.loss.alpha * self.alpha_factor

    def lr_scale(self):
        """Full learning rate at first, then a smooth fall to a twentieth of it at the end of the schedule."""
        done = min(1.0, self.steps_done / self.schedule_steps)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done))

    def follow_schedule(self):
        self.scheduler.step()
        # doubles up to five times between 30% and 80% of the run, like the thesis milestones in a long run
        doublings = max(0, min(5, int((self.steps_done / self.schedule_steps - 0.2) * 10)))
        self.loss.alpha = self.base_alpha * 2 ** doublings

    def request_stop(self):
        self._stop.set()

    def save_checkpoints(self, epoch):
        torch.save(
            {"epoch": epoch, "model_state_dict": self.model.state_dict()},
            os.path.join(self.checkpoints_path, self.model_params_subdir, str(epoch) + ".pth"))
        torch.save(
            {"epoch": epoch, "model_state_dict": self.model.state_dict()},
            os.path.join(self.checkpoints_path, self.model_params_subdir, "latest.pth"))

        torch.save(
            {"epoch": epoch, "optimizer_state_dict": self.optimizer.state_dict()},
            os.path.join(self.checkpoints_path, self.optimizer_params_subdir, str(epoch) + ".pth"))
        torch.save(
            {"epoch": epoch, "optimizer_state_dict": self.optimizer.state_dict()},
            os.path.join(self.checkpoints_path, self.optimizer_params_subdir, "latest.pth"))

        torch.save(
            {"epoch": epoch, "scheduler_state_dict": self.scheduler.state_dict()},
            os.path.join(self.checkpoints_path, self.scheduler_params_subdir, str(epoch) + ".pth"))
        torch.save(
            {"epoch": epoch, "scheduler_state_dict": self.scheduler.state_dict()},
            os.path.join(self.checkpoints_path, self.scheduler_params_subdir, "latest.pth"))

        if self.train_cameras:
            torch.save(
                {"epoch": epoch, "optimizer_cam_state_dict": self.optimizer_cam.state_dict()},
                os.path.join(self.checkpoints_path, self.optimizer_cam_params_subdir, str(epoch) + ".pth"))
            torch.save(
                {"epoch": epoch, "optimizer_cam_state_dict": self.optimizer_cam.state_dict()},
                os.path.join(self.checkpoints_path, self.optimizer_cam_params_subdir, "latest.pth"))

            torch.save(
                {"epoch": epoch, "pose_vecs_state_dict": self.pose_vecs.state_dict()},
                os.path.join(self.checkpoints_path, self.cam_params_subdir, str(epoch) + ".pth"))
            torch.save(
                {"epoch": epoch, "pose_vecs_state_dict": self.pose_vecs.state_dict()},
                os.path.join(self.checkpoints_path, self.cam_params_subdir, "latest.pth"))

    def prepare_input(self, indices, model_input):
        """Move a batch to the training device and fill in the camera poses."""
        model_input = to_device(model_input, self.device)
        if self.train_cameras:
            model_input['pose'] = self.pose_vecs(indices.to(self.device))
        return model_input

    def plot_view(self, epoch):
        """Render one random training view in full and save it with the current surface."""
        self.clear_gpu_memory()
        self.model.eval()
        if self.train_cameras:
            self.pose_vecs.eval()
        self.train_dataset.change_sampling_idx(-1)
        indices, model_input, ground_truth = next(iter(self.plot_dataloader))
        print("Plotting pose: {0}".format(indices.tolist()))
        model_input = self.prepare_input(indices, model_input)

        res = []
        for s in utils.split_input(model_input, self.total_pixels):
            out = self.model(s)
            res.append({key: out[key].detach()
                        for key in ('points', 'rgb_values', 'network_object_mask', 'object_mask')})
        model_outputs = utils.merge_output(res, self.total_pixels, ground_truth['rgb'].shape[0])

        plt.plot(self.model, indices, model_outputs, model_input['pose'], ground_truth['rgb'],
                 self.plots_dir, epoch, self.img_res, **self.plot_conf)
        self.model.train()
        if self.train_cameras:
            self.pose_vecs.train()

    def train_step(self, indices, model_input, ground_truth):
        model_input = self.prepare_input(indices, model_input)
        ground_truth = to_device(ground_truth, self.device)
        model_outputs = self.model(model_input)
        loss_output = self.loss(model_outputs, ground_truth)
        if self.surface_points is not None:
            # measured points lie on the surface, so the network must be zero there
            chosen = torch.randint(len(self.surface_points), (1024,), device=self.device)
            loss_output['point_loss'] = self.model.implicit_network(self.surface_points[chosen])[:, 0].abs().mean()
            loss_output['loss'] = loss_output['loss'] + self.surface_points_weight * loss_output['point_loss']

        self.optimizer.zero_grad()
        if self.train_cameras:
            self.optimizer_cam.zero_grad()
        loss_output['loss'].backward()
        # Clip gradients to avoid gradient explosion
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        self.steps_done += 1
        if self.schedule_steps:
            self.follow_schedule()
        if self.train_cameras:
            self.optimizer_cam.step()
        return model_outputs, ground_truth, {key: value.item() for key, value in loss_output.items()}

    def run(self):
        print("training...")
        losses = []  # every step, for the validation slope plot
        epoch = self.start_epoch
        self.writer = SummaryWriter(log_dir=os.path.join(self.expdir, self.timestamp, 'logs'))
        try:
            for epoch in range(self.start_epoch, self.nepochs + 1):
                if self._stop.is_set():
                    break
                self.train_epoch(epoch, losses)
        finally:
            self.writer.close()
        if self._stop.is_set():
            self.save_checkpoints(epoch)
            print("Stopped at epoch {0}, checkpoint saved".format(epoch))

    def train_epoch(self, epoch, losses):
        if epoch in self.alpha_milestones and not self.schedule_steps:
            self.loss.alpha = self.loss.alpha * self.alpha_factor
        if epoch % 10 == 0:
            self.save_checkpoints(epoch)
        if epoch % self.plot_freq == 0:
            self.plot_view(epoch)

        self.train_dataset.change_sampling_idx(self.num_pixels)
        for data_index, batch in enumerate(self.train_dataloader):
            model_outputs, ground_truth, values = self.train_step(*batch)
            losses.append(values['loss'])
            lr = self.scheduler.get_last_lr()[0]
            print('{0} [{1}] ({2}/{3}): loss = {4}, rgb_loss = {5}, eikonal_loss = {6}, mask_loss = {7}, alpha = {8}, lr = {9}'
                  .format(self.expname, epoch, data_index, self.n_batches, values['loss'], values['rgb_loss'],
                          values['eikonal_loss'], values['mask_loss'], self.loss.alpha, lr))
            if self.on_progress:
                self.on_progress({'epoch': epoch, 'n_epochs': self.nepochs, 'step': data_index,
                                  'n_steps': self.n_batches, 'lr': lr, **values})
            if self._stop.is_set():
                return

        if (epoch - self.start_epoch) % (self.eval_epochs + 1) == 0:
            if self.validation_slope_print:
                self.validation_loss_slope(losses, epoch)
            if self.calc_image_similarity:
                self.calc_image_similarity_metrics(model_outputs['rgb_values'], ground_truth['rgb'], epoch)
        self.writer.add_scalar('Loss/loss', values['loss'], epoch)
        self.writer.add_scalar('Loss/color_loss', values['rgb_loss'], epoch)
        self.writer.add_scalar('Loss/eikonal_loss', values['eikonal_loss'], epoch)
        self.writer.add_scalar('Loss/mask_loss', values['mask_loss'], epoch)
        self.clear_gpu_memory()
        if not self.schedule_steps:
            self.scheduler.step()

    def clear_gpu_memory(self):
        import gc
        gc.collect()
        empty_cache()
    """
        During Training - Compute the validation slope
    """
    # Make the validation slope as the training is finished        
    def validation_loss_slope(self,loss_list,curr_epoch):
            import numpy as np 
            import matplotlib.pyplot as plt
            embedder_type = self.model_conf['embedding_network.embed_type']
             # Calculate the mean loss for each epoch
            num_epochs = len(loss_list) // (self.plot_dataloader.dataset.n_images//self.batch_size)
            num_losses_per_epoch = len(loss_list) // (num_epochs)
            # arange steps in order to equal the number of epochs in length 
            steps = np.arange(curr_epoch-num_epochs,curr_epoch)
            reshaped_losses = np.reshape(loss_list, (num_epochs, num_losses_per_epoch))
            # Calculate the mean loss for each epoch
            mean_losses = np.mean(reshaped_losses, axis=1)
            plt.figure()
            plt.plot(steps,mean_losses,label=f'IDR with {embedder_type} Embedding Network Loss'.format(embedder_type))
            plt.xlabel('Epochs')
            plt.ylabel('Loss')
            plt.legend()
            plt.savefig(os.path.join(self.plots_dir, f'loss_plot_{embedder_type}_EpochStamp{curr_epoch}.png'.format(embedder_type,curr_epoch)))
            plt.close()
    
    def calc_image_similarity_metrics(self, pred_rgb, gt_rgb, epoch):
        import numpy as np
        import os
        from skimage.metrics import structural_similarity as ssim
        from skimage.metrics import peak_signal_noise_ratio as psnr
        
        pred_rgb = pred_rgb.detach().cpu().numpy()
        gt_rgb = gt_rgb.detach().cpu().numpy()
        
        # Remove batch dimensions and ensure both are [2018, 3]
        pred_img = np.squeeze(pred_rgb)  # Remove batch dim
        gt_img = np.squeeze(gt_rgb)      # Remove batch dim
        
        # Handle shape consistency - ensure both are [2018, 3]
        if pred_img.ndim == 1:  # If pred is [2018]
            if pred_img.shape[0] % 3 == 0:
                pred_img = pred_img.reshape(-1, 3)  # Reshape flattened RGB
            else:
                pred_img = np.stack([pred_img] * 3, axis=-1)  # Replicate to RGB
        
        if gt_img.ndim == 1:
            gt_img = gt_img.reshape(-1, 3)
        
        # Clip values
        pred_img = np.clip(pred_img, 0, 1)
        gt_img = np.clip(gt_img, 0, 1)
        
        # Calculate metrics (both arrays should be [2018, 3])
        ssim_index = ssim(pred_img, gt_img, channel_axis=-1, data_range=1.0)
        psnr_index = psnr(gt_img, pred_img, data_range=1.0)
        
        print(f'Epoch {epoch}: SSIM: {ssim_index:.4f}, PSNR: {psnr_index:.4f}')
        
        # Write to file with proper error handling
        metrics_file = os.path.join(self.plots_dir, 'image_similarity_metrics.txt')
        
        # Create header if file doesn't exist
        if not os.path.exists(metrics_file):
            with open(metrics_file, 'w') as f:
                f.write('Image Similarity Metrics\n')
                f.write('========================\n')
        
        # Append metrics
        with open(metrics_file, 'a') as f:
            f.write(f'Epoch {epoch}: SSIM: {ssim_index:.4f}, PSNR: {psnr_index:.4f}\n')
        
        # Log to tensorboard
        self.writer.add_scalar('ImageSimilarity/SSIM', ssim_index, epoch)
        self.writer.add_scalar('ImageSimilarity/PSNR', psnr_index, epoch)
        
        return ssim_index, psnr_index