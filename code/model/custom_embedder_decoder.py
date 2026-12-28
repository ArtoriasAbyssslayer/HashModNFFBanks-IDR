import torch
import torch.nn as nn
import importlib
from model.embeddings.hashGridEmbedding import MultiResHashGridMLP
from model.embeddings.frequency_enc import *
from model.embeddings.nffb3d import FourierFilterBanks

# Encoders built on CUDA kernels (tinycudann, permutohedral_encoding, our own .cu files).
# They are imported only when a config asks for one, so everything else runs without them.
# name: (module, class, kwargs key, alternative that runs on any hardware)
NVIDIA_EMBEDDERS = {
    'HashGridTcnn': ('model.embeddings.tcnn_src.hashGridEncoderTcnn', 'MultiResHashGridEncoderTcnn', 'hashGridEncoderTcnn', 'HashGrid'),
    'FFBTcnn': ('model.embeddings.tcnn_src.FFB_encoder', 'FFBEncoder', 'FFB_TCNN', 'StyleModNFFB'),
    'HashGridCUDA': ('model.embeddings.hash_encoder.hashgridencoder', 'MultiResolutionHashEncoderCUDA', 'MultiResHashEncoderCUDA', 'HashGrid'),
    'PermutohedralEncoder': ('model.embeddings.permutohedral_encoder.permuto_enc', 'PermutohedralEncoderIDROptimized', 'PermutohedralEncoder', 'HashGrid'),
}
# Spellings used by some of the config files
EMBEDDER_ALIASES = {'HashGridCuda': 'HashGridCUDA', 'PositionalEncoding': 'NerfPos'}


def load_nvidia_embedder(embed_type):
    module, class_name, kwargs_key, alternative = NVIDIA_EMBEDDERS[embed_type]
    try:
        return getattr(importlib.import_module(module), class_name), kwargs_key
    except Exception as error:  # missing package, missing compiler or no NVIDIA GPU
        raise RuntimeError(
            f"embed_type '{embed_type}' needs an NVIDIA GPU and its CUDA extension, which could not be "
            f"loaded here ({type(error).__name__}: {error}). '{alternative}' is the closest encoder that "
            f"runs on AMD, NVIDIA and CPU.") from error


" --- Define Embedding model selection function and Network Object Initialization ---"
class Custom_Embedding_Network(nn.Module):
    """
        This class is responsible for selecting the embedding model and initializing the network object
        * The Fourier Features Embendding Models  are initialized with the same parameters as positional encoding
        * HashGrid parameters are initialized based on Nvidia's implementation of HashGrid Encoding (Neural Graphics Primitives)
        * The neural fourier filter banks models are initialized with the hashgrid parameters and the positional encoding parameters
    """
    def __init__(self,input_dims,network_dims,embed_type, multires,log2_max_hash_size,max_points_per_entry,base_resolution,desired_resolution,bound,nffb_corrected=False):
        super(Custom_Embedding_Network, self).__init__()
        embed_kwargs = {
            'MultiResHashEncoderCUDA':{
                'input_dim': input_dims,
                'num_levels': multires,
                'level_dim': max_points_per_entry,
                'per_level_scale': 2.0,
                'base_resolution': base_resolution,
                'log2_hashmap_size': log2_max_hash_size,
                'desired_resolution': desired_resolution,
            },
            'hash_grid_encoder_pytorch': {
                'include_input': True,
                'in_dim': input_dims,
                'n_levels':multires,
                'max_points_per_level': max_points_per_entry,
                'log2_hashmap_size': log2_max_hash_size,
                'base_resolution': base_resolution,
                'desired_resolution': desired_resolution               
            },
            'FFB_TCNN':{
                'GridEncoderNetConfig':{
                    'include_input': True,
                    'in_dim': input_dims,
                    'embed_type': 'HashGridTcnn',
                    'network_dims': network_dims,
                    'n_levels': multires,
                    'max_points_per_level': max_points_per_entry,
                    'log2_hashmap_size': log2_max_hash_size,
                    'base_resolution': base_resolution,
                    'desired_resolution': desired_resolution,
                    "base_sigma": 8.0,
                    "exp_sigma": 1.26,
                    "grid_embedding_std": 0.0001,
                    'per_level_scale': 2.0,
                },
                'freq_enc_type': 'PositionalEncodingNET',  
                'has_out':False,
                'bound': bound,
                'layers_type': 'SIREN',
                'style_modulation':True
            },
            'FourierFeature':{
                'num_channels': network_dims[0],
                'sigma': 1.0,
                'input_dims': input_dims,
                'include_input': True,
                
            },
            'spherical_harmonics':{
                'input_dims': input_dims,
                'degree': 4
            },
            'positional_encoding':{               
            'include_input': True,
            'input_dims': input_dims,
            'max_freq_log2': log2_max_hash_size,
            'num_freqs': multires,
            'log_sampling': True,
            'periodic_fns': [torch.sin, torch.cos]
            },
            'hashGridEncoderTcnn':{
                'include_input':True,
                'in_dim': input_dims,
                'network_dims': network_dims,
                'embed_type':'HashGridTcnn',
                'n_levels': multires,
                'max_points_per_level': max_points_per_entry,
                'log2_hashmap_size': log2_max_hash_size,
                'base_resolution': base_resolution,
                'desired_resolution': desired_resolution,
                "grid_embedding_std": 0.0001,
                'per_level_scale': 2.0,
                "base_sigma": 8.0,
                "exp_sigma": 1.26
            },
            'fourier_filter_banks':{
                'GridEncoderNetConfig':{
                    'include_input': True,
                    'in_dim': input_dims,
                    'embed_type': 'HashGridTcnn',
                    'network_dims': network_dims,
                    'n_levels': multires,
                    'max_points_per_level': max_points_per_entry,
                    'log2_hashmap_size': log2_max_hash_size,
                    'base_resolution': base_resolution,
                    'desired_resolution': desired_resolution,
                    "base_sigma": 10.0,
                    "exp_sigma": 1.26,
                    "grid_embedding_std": 0.001,
                    'per_level_scale': 2.0,
                },
                #freq_enc_type = [FourierFeatureNET,PositionalEncodingNET]
                #Positional Encoder Match Slower(Feature Vector size small -> Decoding Part on IDR layer) 
                #but Stable because it is more stationary Neural Tangent Kernel (for the way embedding frequencies are concatenated)
                'freq_enc_type': 'PositionalEncodingNET',
                # Parameter For encoding High Frequency Features with extra MLP layers
                'has_out':False,
                'bound': bound,
                #layer_type = [SIREN,ReLU]
                'layers_type': 'SIREN'
            },
            'StyleModulatedNFFB':{
                'GridEncoderNetConfig':{
                    'include_input': True,
                    'in_dim': input_dims,
                    'embed_type': 'HashGridTcnn',
                    'network_dims': network_dims,
                    'n_levels': multires,
                    'max_points_per_level': max_points_per_entry,
                    'log2_hashmap_size': log2_max_hash_size,
                    'base_resolution': base_resolution,
                    'desired_resolution': desired_resolution,
                    "base_sigma": 10.0,
                    "exp_sigma": 1.26,
                    "grid_embedding_std": 0.001,
                    'per_level_scale': 2.0,
                },
                'freq_enc_type': 'PositionalEncodingNET',  
                'has_out':False,
                'bound': bound,
                'layers_type': 'SIREN',
                'style_modulation':True
            },
            'PermutohedralEncoder':{
                'input_dims': input_dims,
                'num_channels': max(8, multires),
                'include_input': True,
                'bound':bound
            },
            
        }
        embed_models = {
            'HashGrid': (MultiResHashGridMLP, 'hash_grid_encoder_pytorch'),
            'FFB': (FourierFilterBanks, 'fourier_filter_banks'),
            'NerfPos': (PositionalEncoding, 'positional_encoding'),
            'FourierFeatures':(FourierFeature,'FourierFeature'),
            'StyleModNFFB':(FourierFilterBanks,'StyleModulatedNFFB'),
        }   
        embed_type = EMBEDDER_ALIASES.get(embed_type, embed_type)
        if embed_type in embed_models:
            EmbedderClass, model_key = embed_models[embed_type]
        elif embed_type in NVIDIA_EMBEDDERS:
            EmbedderClass, model_key = load_nvidia_embedder(embed_type)
        else:
            raise ValueError(f"Unknown embed_type '{embed_type}'. Choose from {sorted([*embed_models, *NVIDIA_EMBEDDERS])}")
        selected_kwargs = embed_kwargs[model_key]
        if EmbedderClass is FourierFilterBanks:
            selected_kwargs['corrected'] = nffb_corrected
        self.embedder_obj = EmbedderClass(**selected_kwargs)
        self.embeddings_dim = self.embedder_obj.embeddings_dim
    # Apply Embedding to the Input
    def forward(self,x,compute_grad=False): 
            return self.embedder_obj.forward(x)


# Utility for geometric initialization of MLP - To be used for pre-training the sdf layers - Imlicit Rendering Network / Renderer / 
# MLP + Positional Encoding
class Decoder(torch.nn.Module):
    def __init__(self, input_dims,internal_dims, output_dims, hidden,embed_fn,skip_in):
        super().__init__()
        self.embed_fn = embed_fn
        net = (torch.nn.Linear(input_dims, internal_dims[1], bias=False), torch.nn.ReLU())
        for i in range(2,hidden-2):
            if i in skip_in:
                output_dims = internal_dims[i+1] - internal_dims[0]
            else:
                output_dims = internal_dims[i+1]
            net = net + (torch.nn.Linear(internal_dims[i], internal_dims[i+1], bias=False), torch.nn.ReLU())
            
        net = net + (torch.nn.Linear(internal_dims[hidden-2], output_dims, bias=False),torch.nn.Tanh())
        self.net = torch.nn.Sequential(*net)

    def forward(self, p):
        if self.embed_fn is not None:
            p = self.embed_fn(p)
        out = self.net(p)
        return out

    def pre_train_sphere(self, iter):
        print ("Initialize SDF to sphere")
        loss_fn = torch.nn.MSELoss()
        optimizer = torch.optim.Adam(list(self.parameters()), lr=1e-4)

        for i in range(iter):
            p = torch.rand((1024,3), device=next(self.parameters()).device) - 0.5
            ref_value  = torch.sqrt((p**2).sum(-1)) - 0.3
            output = self(p)
            loss = loss_fn(output[...,0], ref_value)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print("Pre-trained MLP", loss.item())