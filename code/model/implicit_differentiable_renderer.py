import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from utils import rend_util
from model.embeddings.frequency_enc import get_embedder,SHEncoder
from model.custom_embedder_decoder import Custom_Embedding_Network
from model.embeddings.hashGridEmbedding import _HashGridMLP
from model.ray_tracing import RayTracing
from model.sample_network import SampleNetwork
from model.density_net import LaplaceDensity
class ImplicitNetwork(nn.Module):
    def __init__(
            self,
            feature_vector_size,
            d_in,
            d_out,
            dims,
            geometric_init=True,
            bias=1.0,
            skip_in=(),
            weight_norm=True,
            multires=0,            
            embed_type=None,
            log2_max_hash_size=10,
            max_points_per_entry=2,
            base_resolution=64,
            desired_resolution=None,
            bound:float=1.0,
            nffb_wavelets=False
    ):
        super(ImplicitNetwork,self).__init__()
        dims = [d_in] + dims + [d_out + feature_vector_size]
        self.embed_fn = None
        self.embed_type = embed_type
        self.multires = multires
        # beta:0.1 is for sharpening the SDF values
        # beta:0.9 is for clamping the SDF values
        self.density_net = LaplaceDensity(params_init={'beta': 0.9})
        if embed_type:
            if multires > 0:
                print("embed_type",embed_type)
                self.embed_model = Custom_Embedding_Network(input_dims=d_in,
                                                    network_dims=dims,embed_type=embed_type, 
                                                    multires=multires,log2_max_hash_size=log2_max_hash_size,
                                                    max_points_per_entry=max_points_per_entry,
                                                    base_resolution=base_resolution,
                                                    desired_resolution=desired_resolution,
                                                    bound=bound,
                                                    nffb_wavelets=nffb_wavelets)
                embed_fn, input_ch = self.embed_model.forward, self.embed_model.embeddings_dim
                self.embed_fn = embed_fn
                dims[0] = input_ch    
        elif embed_type == 'NerfPos':
            if multires > 0:
                embed_fn, input_ch = get_embedder(multires)
                self.embed_fn = embed_fn
                dims[0] = input_ch     
        #---- Classic IDR Implicit Geometric Reguralization Network ----#
        self.num_layers = len(dims)
        self.skip_in = skip_in
        for l in range(0, self.num_layers - 1):
            if l + 1 in self.skip_in:
                out_dim = dims[l + 1] - dims[0]
            else:
                out_dim = dims[l + 1]

            lin = nn.Linear(dims[l], out_dim)
            if geometric_init:
                if l == self.num_layers - 2:
                    torch.nn.init.normal_(lin.weight, mean=np.sqrt(np.pi) / np.sqrt(dims[l]), std=0.0001)
                    torch.nn.init.constant_(lin.bias, -bias)
                elif multires > 0 and l == 0:
                    torch.nn.init.constant_(lin.bias, 0.0)
                    torch.nn.init.constant_(lin.weight[:, 3:], 0.0)
                    torch.nn.init.normal_(lin.weight[:, :3], 0.0, np.sqrt(2) / np.sqrt(out_dim))
                elif multires > 0 and l in self.skip_in:
                    torch.nn.init.constant_(lin.bias, 0.0)
                    torch.nn.init.normal_(lin.weight, 0.0, np.sqrt(2) / np.sqrt(out_dim))
                    torch.nn.init.constant_(lin.weight[:, -(dims[0] - 3):], 0.0)
                else:
                    torch.nn.init.constant_(lin.bias, 0.0)
                    torch.nn.init.normal_(lin.weight, 0.0, np.sqrt(2) / np.sqrt(out_dim))

            if weight_norm:
                lin = nn.utils.parametrizations.weight_norm(lin)

            setattr(self, "lin" + str(l), lin)
        print("IGR completed")
        self.softplus = nn.Softplus(beta=100)
        for param in self.parameters():
                param.requires_grad = True

    def forward(self, input, compute_grad=False):
        " IDR Resnet - With Laplace Density Clamped Output"
        if self.embed_fn is not None:
            input = self.embed_fn(input)

        x = input

        for l in range(0, self.num_layers - 1):
            lin = getattr(self, "lin" + str(l))

            if l in self.skip_in:
                x = torch.cat([x, input], 1) / np.sqrt(2)

            x = lin(x)

            if l < self.num_layers - 2:
                x = self.softplus(x)
        """
            Truncate/Clamp SDF values with Laplace Density Distribution and Tanh
            to avoid exploding gradients <=> exploding SDF values  
            + yield ray points of the surface that shouldn't be used.
            - This problem occurs with some embedding networks -> Hash Encoding -
        """
        sdf_raw = x[..., 0]
        density_factor = self.density_net(sdf_raw)
        x[..., 0] = torch.tanh(sdf_raw / (1 + density_factor)) * 2.0  
        return x

    # Compute Gradient of the SDF w.r.t. the input points -> High order derivatives
    def gradient(self, x):
        return self.value_and_gradient(x)[1]

    def value_and_gradient(self, x):
        """The network output and the SDF gradient from a single pass."""
        if not x.requires_grad:
            x.requires_grad_(True)
        output = self.forward(x)
        y = output[:, :1]
        gradients = torch.autograd.grad(
            outputs=y,
            inputs=x,
            grad_outputs=torch.ones_like(y),
            create_graph=True,
            retain_graph=True,
            only_inputs=True)[0]
        return output, gradients.unsqueeze(1)

class RenderingNetwork(nn.Module):
    def __init__(
            self,
            feature_vector_size,
            mode,
            d_in,
            d_out,
            dims,
            weight_norm=True,
            multires_view=0,
            viewdirs_embed_type='NerfPos',
            point_encoder=None,
    ):
        super(RenderingNetwork,self).__init__()
        self.feature_vector_size = feature_vector_size
        self.mode = mode
        dims = [d_in + feature_vector_size] + dims + [d_out]
        self.multires_view = multires_view
        self.d_in = d_in
        self.embedview_fn = None
        if viewdirs_embed_type=='SHEncoder':
            if multires_view > 0:
                if self.mode == 'idr':
                    shen_d_in = 3
                    embed_model = SHEncoder(shen_d_in,degree=multires_view)
                    self.embedview_fn, input_ch = embed_model.forward, embed_model.embeddings_dim
                    dims[0] += (input_ch - shen_d_in)
        elif viewdirs_embed_type == 'NerfPos':
            if multires_view > 0:
                if self.mode == 'idr':
                    embedview_fn, input_ch = get_embedder(multires_view)
                    self.embedview_fn = embedview_fn
                    dims[0] += input_ch 
        # Select Deep Emebedding Network for View Directions
        elif viewdirs_embed_type == 'HashGrid' or\
            viewdirs_embed_type == 'FFB' or\
            viewdirs_embed_type == 'StyleModNFFB' or\
            viewdirs_embed_type == 'FourierFeatures' or\
            viewdirs_embed_type == 'HashGridCUDA' or\
            viewdirs_embed_type == 'FFBTcnn' or\
            viewdirs_embed_type == 'HashGridTcnn' or\
            viewdirs_embed_type == 'PermutohedralEncoder':
            "In this case deep embedding network is used"
            if multires_view > 0:
                if self.mode == 'idr':
                    d_in = 3
                    self.embed_model = Custom_Embedding_Network(input_dims=d_in,
                                                           network_dims=dims,
                                                           embed_type=viewdirs_embed_type,
                                                           multires=multires_view,
                                                           max_points_per_entry=2,
                                                           log2_max_hash_size=multires_view-1,
                                                           base_resolution=16,
                                                           desired_resolution=512,
                                                           bound=1.0)
                    self.embedview_fn, input_ch = self.embed_model.forward, self.embed_model.embeddings_dim
                    dims[0] += (input_ch - d_in)
        else:
            raise ValueError('No Embedding Network config provided for VIEWDIRS')

        # Optional: the colour network sees the encoded point itself, so that fine texture
        # does not have to pass through the network that describes the shape
        self.point_encoder = point_encoder
        if point_encoder is not None:
            dims[0] += point_encoder.embeddings_dim

        self.num_layers = len(dims)

        for l in range(0, self.num_layers - 1):
            out_dim = dims[l + 1]
            lin = nn.Linear(dims[l], out_dim)

            if weight_norm:
                lin = nn.utils.parametrizations.weight_norm(lin)

            setattr(self, "lin" + str(l), lin)
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()
        for param in self.parameters():
            param.requires_grad = True
    def forward(self, points, normals, view_dirs, feature_vectors):
        if self.embedview_fn is not None:
            view_dirs = self.embedview_fn(view_dirs)
        if self.mode == 'idr':
            rendering_input = torch.cat([points, view_dirs, normals, feature_vectors], dim=-1)
        elif self.mode == 'no_view_dir':
            rendering_input = torch.cat([points, normals, feature_vectors], dim=-1)
        elif self.mode == 'no_normal':
            rendering_input = torch.cat([points, view_dirs, feature_vectors], dim=-1)

        if self.point_encoder is not None:
            rendering_input = torch.cat([rendering_input, self.point_encoder(points)], dim=-1)

        x = rendering_input

        for l in range(0, self.num_layers - 1):
            lin = getattr(self, "lin" + str(l))

            x = lin(x)

            if l < self.num_layers - 2:
                x = self.relu(x)

        x = self.tanh(x)
        return x

class IDRNetwork(nn.Module):
    def __init__(self, conf):
        super(IDRNetwork,self).__init__()
        self.feature_vector_size = conf.get_int('feature_vector_size')
        if conf.get_config('embedding_network') is not None:
            implicit_network_kwargs = conf.get_config('implicit_network')
            embedding_network_kwargs = conf.get_config('embedding_network')
            IDRNetInputEmbed_conf = {**implicit_network_kwargs, **embedding_network_kwargs}
            wavelets = conf.get_bool('nffb_wavelets', default=False)
            self.implicit_network = ImplicitNetwork(self.feature_vector_size,**IDRNetInputEmbed_conf, nffb_wavelets=wavelets)
            point_encoder = None
            if conf.get_bool('encode_points_for_colour', default=False):
                point_encoder = Custom_Embedding_Network(
                    input_dims=3, network_dims=[3], multires=implicit_network_kwargs['multires'], **embedding_network_kwargs,
                    nffb_wavelets=wavelets, for_colour=True)
            self.rendering_network = RenderingNetwork(self.feature_vector_size, **conf.get_config('rendering_network'), point_encoder=point_encoder)
        else:
            self.implicit_network = ImplicitNetwork(self.feature_vector_size, **conf.get_config('implicit_network'))
            self.rendering_network = RenderingNetwork(self.feature_vector_size, **conf.get_config('rendering_network'))
        # Off unless the config asks for it, so thesis configs reproduce their results
        for module in self.modules():
            if isinstance(module, _HashGridMLP) and not module.interpolate:
                module.interpolate = conf.get_bool('hash_interpolation', default=False)
        self.ray_tracer = RayTracing(**conf.get_config('ray_tracer'))
        self.sample_network = SampleNetwork()
        self.object_bounding_sphere = conf.get_float('ray_tracer.object_bounding_sphere')

    def forward(self, input):
        
        # Parse model input
        intrinsics = input["intrinsics"]
        uv = input["uv"]
        pose = input["pose"]
        object_mask = input["object_mask"].reshape(-1)

        # Compute ray directions and camera location
        ray_dirs, cam_loc = rend_util.get_camera_params(uv, pose, intrinsics)

        batch_size, num_pixels, _ = ray_dirs.shape

        self.implicit_network.eval()
        # cached(): work out the weight-normalised weights once, not in every one of the tracer's network calls
        with torch.no_grad(), torch.nn.utils.parametrize.cached():
            points, network_object_mask, dists = self.ray_tracer(sdf=lambda x: self.implicit_network(x)[:, 0],
                                                                 cam_loc=cam_loc,
                                                                 object_mask=object_mask,
                                                                 ray_directions=ray_dirs)
        self.implicit_network.train()
        points = (cam_loc.unsqueeze(1) + dists.reshape(batch_size, num_pixels, 1) * ray_dirs).reshape(-1, 3)

        sdf_output = self.implicit_network(points)[:, 0:1]
        ray_dirs = ray_dirs.reshape(-1, 3)

        if self.training:
            surface_mask = network_object_mask & object_mask
            surface_points = points[surface_mask]
            surface_dists = dists[surface_mask].unsqueeze(-1)
            surface_ray_dirs = ray_dirs[surface_mask]
            surface_cam_loc = cam_loc.unsqueeze(1).repeat(1, num_pixels, 1).reshape(-1, 3)[surface_mask]
            surface_output = sdf_output[surface_mask]
            N = surface_points.shape[0]

            # Sample points for the eikonal loss
            eik_bounding_box = self.object_bounding_sphere
            n_eik_points = batch_size * num_pixels // 2
            eikonal_points = torch.empty(n_eik_points, 3).uniform_(-eik_bounding_box, eik_bounding_box).to(points.device)
            eikonal_pixel_points = points.clone()
            eikonal_pixel_points = eikonal_pixel_points.detach()
            eikonal_points = torch.cat([eikonal_points, eikonal_pixel_points], 0)

            points_all = torch.cat([surface_points, eikonal_points], dim=0)

            surface_sdf_values = surface_output.detach()

            g = self.implicit_network.gradient(points_all)
            surface_points_grad = g[:N, 0, :].clone().detach()
            grad_theta = g[N:, 0, :]
            del g
            differentiable_surface_points = self.sample_network(surface_output,
                                                                surface_sdf_values,
                                                                surface_points_grad,
                                                                surface_dists,
                                                                surface_cam_loc,
                                                                surface_ray_dirs)
            del surface_sdf_values, surface_points_grad

        else:
            surface_mask = network_object_mask
            differentiable_surface_points = points[surface_mask]
            grad_theta = None

        view = -ray_dirs[surface_mask]

        rgb_values = torch.ones_like(points)
        if differentiable_surface_points.shape[0] > 0:
            try:
                rgb_vals = self.get_rbg_value(differentiable_surface_points, view)
                if rgb_vals.shape[0] > 0:  # Additional safety check
                    rgb_values[surface_mask] = rgb_vals
            except Exception as e:
                print(f"Warning: RGB computation failed with {differentiable_surface_points.shape[0]} points: {e}")
        output = {
            'points': points,
            'rgb_values': rgb_values,
            'sdf_output': sdf_output,
            'network_object_mask': network_object_mask,
            'object_mask': object_mask,
            'grad_theta': grad_theta
        }
        
        return output


    def get_rbg_value(self, points, view_dirs):
        # Handle empty batch case
        if points.shape[0] == 0:
            return torch.zeros(0, 3, device=points.device, dtype=points.dtype)
        
        output, g = self.implicit_network.value_and_gradient(points)
        normals = g[:, 0, :]

        feature_vectors = output[:, 1:]
        rgb_vals = self.rendering_network(points, normals, view_dirs, feature_vectors)

        return rgb_vals
