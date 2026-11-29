# Create a new file called model_variants.py in the same directory as your groundingdino.py

import types
import torch
import torch.nn.functional as F
import math
from torch import nn
import copy
import math
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops.boxes import nms
from torchvision.ops import roi_align
from transformers import AutoTokenizer, BertModel, BertTokenizer, RobertaModel, RobertaTokenizerFast
from torchvision.transforms import functional as TF
import copy
import math
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops.boxes import nms
from torchvision.ops import roi_align
from transformers import AutoTokenizer, BertModel, BertTokenizer, RobertaModel, RobertaTokenizerFast
from torchvision.transforms import functional as TF

from groundingdino.util import box_ops, get_tokenlizer
from groundingdino.util.misc import (
    NestedTensor,
    accuracy,
    get_world_size,
    interpolate,
    inverse_sigmoid,
    is_dist_avail_and_initialized,
    nested_tensor_from_tensor_list,
)
from groundingdino.util.utils import get_phrases_from_posmap
from groundingdino.util.visualizer import COCOVisualizer
from groundingdino.util.vl_utils import create_positive_map_from_span

from ..registry import MODULE_BUILD_FUNCS
from .backbone import build_backbone
from .bertwarper import (
    BertModelWarper,
    generate_masks_with_special_tokens,
    generate_masks_with_special_tokens_and_transfer_map,
)
from .transformer import build_transformer
from .utils import MLP, ContrastiveEmbed, sigmoid_focal_loss
from .matcher import build_matcher

# Single Scale Fusion Module
class SingleScalePatchFusionModule(nn.Module):
    """
    Fusion module for single scale processing (only scale 2)
    """
    def __init__(self, backbone_channels, hidden_dim):
        super().__init__()
        # Only create one fusion network for the final scale
        self.fusion_network = nn.Sequential(
            nn.Conv2d(backbone_channels[2], backbone_channels[2], 
                     kernel_size=3, padding=1, groups=32),  
            nn.GroupNorm(32, backbone_channels[2]),
            nn.ReLU(inplace=True),
            nn.Conv2d(backbone_channels[2], backbone_channels[2], kernel_size=1)
        )
    
    def forward(self, feature):
        """Process the single scale feature"""
        return self.fusion_network(feature)


# Dual Scale Fusion Module
class DualScalePatchFusionModule(nn.Module):
    """
    Fusion module for dual scale processing (scales 1 and 2)
    """
    def __init__(self, backbone_channels, hidden_dim):
        super().__init__()
        # Create fusion networks for the last two scales
        self.fusion_networks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(backbone_channels[1], backbone_channels[1], 
                         kernel_size=3, padding=1, groups=32),  
                nn.GroupNorm(32, backbone_channels[1]),
                nn.ReLU(inplace=True),
                nn.Conv2d(backbone_channels[1], backbone_channels[1], kernel_size=1)
            ),
            nn.Sequential(
                nn.Conv2d(backbone_channels[2], backbone_channels[2], 
                         kernel_size=3, padding=1, groups=32),
                nn.GroupNorm(32, backbone_channels[2]),
                nn.ReLU(inplace=True),
                nn.Conv2d(backbone_channels[2], backbone_channels[2], kernel_size=1)
            )
        ])
    
    def forward(self, features_list):
        """Process the two scale features"""
        return [self.fusion_networks[i](features_list[i]) for i in range(2)]


# Triple Scale Fusion Module (same as your current PatchFusionModule)
class TripleScalePatchFusionModule(nn.Module):
    """
    Fusion module for triple scale processing (all three backbone scales)
    """
    def __init__(self, backbone_channels, hidden_dim):
        super().__init__()
        # Create fusion networks for all three scales
        self.fusion_networks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(backbone_channels[0], backbone_channels[0], 
                         kernel_size=3, padding=1, groups=32),  
                nn.GroupNorm(32, backbone_channels[0]),
                nn.ReLU(inplace=True),
                nn.Conv2d(backbone_channels[0], backbone_channels[0], kernel_size=1)
            ),
            nn.Sequential(
                nn.Conv2d(backbone_channels[1], backbone_channels[1], 
                         kernel_size=3, padding=1, groups=32),  
                nn.GroupNorm(32, backbone_channels[1]),
                nn.ReLU(inplace=True),
                nn.Conv2d(backbone_channels[1], backbone_channels[1], kernel_size=1)
            ),
            nn.Sequential(
                nn.Conv2d(backbone_channels[2], backbone_channels[2], 
                         kernel_size=3, padding=1, groups=32),
                nn.GroupNorm(32, backbone_channels[2]),
                nn.ReLU(inplace=True),
                nn.Conv2d(backbone_channels[2], backbone_channels[2], kernel_size=1)
            )
        ])
    
    def forward(self, features_list):
        """Process all three scale features"""
        return [self.fusion_networks[i](features_list[i]) for i in range(3)]


# Process patches functions for different scales
def process_patches_single_scale(self, samples):
    """
    Process image patches for a single feature scale (scale 2 - the finest scale)
    """
    B, C, H, W = samples.tensors.shape
    device = samples.tensors.device
    
    # Calculate patches
    patch_coords = self._calculate_patch_grid(H, W)
    num_patches = len(patch_coords)
    
    # We're only using the final scale (scale 2)
    scale_idx = 2
    channels = self.backbone.num_channels[scale_idx]
    
    # Use a small test patch to determine feature map size
    test_size = min(64, H, W)
    test_tensor = samples.tensors[:1, :, :test_size, :test_size]
    test_mask = samples.mask[:1, :test_size, :test_size]
    test_nested = NestedTensor(test_tensor, test_mask)
    
    # Get scale dimensions from test
    with torch.no_grad():
        features, _ = self.backbone(test_nested)
        if isinstance(features, dict):
            features = [features[i] for i in sorted(features.keys())]
        
        # Get the final scale features
        feat, _ = features[scale_idx].decompose()
        
        # Calculate scaling factor and output dimensions
        scale_factor = test_size / feat.shape[2]
        full_h = math.ceil(H / scale_factor)
        full_w = math.ceil(W / scale_factor)
        output_size = (full_h, full_w)
    
    # Clean up test tensors
    del test_tensor, test_mask, test_nested, features, feat
    torch.cuda.empty_cache()
    
    # Choose dtype based on settings
    use_fp16 = (torch.cuda.is_available() and 
                samples.tensors.dtype == torch.float32 and
                not self.disable_half)
    Z_dtype = torch.float16 if use_fp16 else samples.tensors.dtype
    
    # Initialize output tensors for the single scale
    Z = torch.zeros((B, channels, *output_size), device=device, dtype=Z_dtype)
    Z_mask = torch.ones((B, *output_size), dtype=torch.bool, device=device)
    Z_weights = torch.zeros((B, 1, *output_size), device=device, dtype=Z_dtype)
    
    # Process patches in batches
    current_batch_size = self.patch_batch_size
    min_batch_size = self.min_patch_batch_size
    max_retries = 3
    
    patch_idx = 0
    while patch_idx < num_patches:
        try:
            # Calculate end index for current batch
            batch_end = min(patch_idx + current_batch_size, num_patches)
            current_patches = patch_coords[patch_idx:batch_end]
            
            for b in range(B):
                for h_start, h_end, w_start, w_end in current_patches:
                    # Skip very small patches
                    if h_end - h_start < 32 or w_end - w_start < 32:
                        continue
                        
                    # Extract single patch
                    patch_tensor = samples.tensors[b:b+1, :, h_start:h_end, w_start:w_end]
                    patch_mask = samples.mask[b:b+1, h_start:h_end, w_start:w_end]
                    patch_nested = NestedTensor(patch_tensor, patch_mask)
                    
                    # Process through backbone
                    with torch.no_grad():
                        patch_features, _ = self.backbone(patch_nested)
                        
                        if isinstance(patch_features, dict):
                            patch_features = [patch_features[i] for i in sorted(patch_features.keys())]
                        
                        # Extract the final scale features only
                        patch_feat, patch_mask = patch_features[scale_idx].decompose()
                        
                        # Calculate feature map coordinates
                        feat_h_start = int(h_start / scale_factor)
                        feat_w_start = int(w_start / scale_factor)
                        feat_h_end = int(math.ceil(h_end / scale_factor))
                        feat_w_end = int(math.ceil(w_end / scale_factor))
                        
                        # Constrain to valid range
                        feat_h_end = min(feat_h_end, output_size[0])
                        feat_w_end = min(feat_w_end, output_size[1])
                        
                        if feat_h_end <= feat_h_start or feat_w_end <= feat_w_start:
                            continue
                        
                        # Convert to Z's dtype if needed
                        if patch_feat.dtype != Z.dtype:
                            patch_feat = patch_feat.to(Z.dtype)
                        
                        # Resize to match target region
                        feat_h_size = feat_h_end - feat_h_start
                        feat_w_size = feat_w_end - feat_w_start
                        
                        if patch_feat.shape[2] != feat_h_size or patch_feat.shape[3] != feat_w_size:
                            resized = F.interpolate(
                                patch_feat,
                                size=(feat_h_size, feat_w_size),
                                mode='bilinear',
                                align_corners=False
                            )
                        else:
                            resized = patch_feat
                        
                        # Use gaussian weight for better blending
                        y = torch.linspace(-1, 1, feat_h_size, device=device)
                        x = torch.linspace(-1, 1, feat_w_size, device=device)
                        y_weight = torch.exp(-2 * y**2)  # Gaussian weight
                        x_weight = torch.exp(-2 * x**2)
                        weight_map = y_weight.view(-1, 1) * x_weight.view(1, -1)
                        weight_map = weight_map.view(1, 1, feat_h_size, feat_w_size).to(Z_dtype)
                        
                        # Add to Z with blending
                        Z[b:b+1, :, feat_h_start:feat_h_end, feat_w_start:feat_w_end] += resized * weight_map
                        Z_weights[b:b+1, :, feat_h_start:feat_h_end, feat_w_start:feat_w_end] += weight_map
                        
                        # Update mask
                        if patch_mask is not None:
                            mask_resized = F.interpolate(
                                patch_mask.float().unsqueeze(0),
                                size=(feat_h_size, feat_w_size),
                                mode='nearest'
                            ).squeeze(0).squeeze(0).bool()
                            
                            Z_mask[b, feat_h_start:feat_h_end, feat_w_start:feat_w_end] &= mask_resized
                    
                    # Free memory
                    del patch_nested, patch_tensor, patch_mask, patch_features
                    torch.cuda.empty_cache()
            
            # If we reached here without OOM, increase batch size for next iteration
            current_batch_size = min(current_batch_size + 1, self.max_patch_batch_size)
            
            # Update patch index for next batch
            patch_idx = batch_end
            
        except RuntimeError as e:
            # Handle out of memory error
            if 'out of memory' in str(e) and current_batch_size > min_batch_size:
                # Reduce batch size and retry
                torch.cuda.empty_cache()
                current_batch_size = max(current_batch_size // 2, min_batch_size)
                max_retries -= 1
                
                if max_retries <= 0:
                    # If we've retried too many times, raise the error
                    raise RuntimeError("Failed to process patches even with minimum batch size")
            else:
                # For other errors, just raise
                raise
    
    # Normalize Z where weights are positive
    valid_mask = Z_weights > 0
    Z[valid_mask.expand_as(Z)] /= Z_weights.expand_as(Z)[valid_mask.expand_as(Z)]
    
    # Convert back to float32 if needed for network processing
    if Z.dtype != torch.float32:
        Z = Z.to(torch.float32)
    
    # Process through fusion module
    Z_processed = self.fusion_module(Z)
    
    # Project and prepare single output
    src = self.input_proj[scale_idx](Z_processed)
    mask = Z_mask
    
    # Generate position embedding
    pos = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
    
    # Package for single scale
    srcs = [src]
    masks = [mask]
    poss = [pos]
    
    # Handle additional feature levels if needed
    if self.num_feature_levels > 1:
        # Use the processed scale for additional levels
        for l in range(1, self.num_feature_levels):
            if l == 1:
                src = self.input_proj[3](Z_processed)  # Use the 4th input_proj for the 2nd level
            else:
                src = self.input_proj[l+2](srcs[-1])  # Use the subsequent projections
            
            # Create mask
            m = samples.mask
            mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
            
            # Generate position embedding
            pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
            
            # Add to lists
            srcs.append(src)
            masks.append(mask)
            poss.append(pos_l)
    
    # Keep the final features for exemplar extraction
    final_features = Z_processed
    
    # Free memory
    del Z, Z_weights
    torch.cuda.empty_cache()
    
    return srcs, masks, poss, final_features


def process_patches_dual_scale(self, samples):
    """
    Process image patches for two feature scales (scales 1 and 2)
    """
    B, C, H, W = samples.tensors.shape
    device = samples.tensors.device
    
    # Calculate patches
    patch_coords = self._calculate_patch_grid(H, W)
    num_patches = len(patch_coords)
    
    # We're using the last two scales (scales 1 and 2)
    scale_indices = [1, 2]  # Medium and fine scales
    num_scales = len(scale_indices)
    channels = [self.backbone.num_channels[i] for i in scale_indices]
    
    # Use a small test patch to determine feature map sizes
    test_size = min(64, H, W)
    test_tensor = samples.tensors[:1, :, :test_size, :test_size]
    test_mask = samples.mask[:1, :test_size, :test_size]
    test_nested = NestedTensor(test_tensor, test_mask)
    
    # Get all scale dimensions from test
    with torch.no_grad():
        features, _ = self.backbone(test_nested)
        if isinstance(features, dict):
            features = [features[i] for i in sorted(features.keys())]
        
        # Compute output dimensions for each scale
        output_sizes = []
        scale_factors = []
        
        for i, scale_idx in enumerate(scale_indices):
            feat, _ = features[scale_idx].decompose()
            scale_factor = test_size / feat.shape[2]
            full_h = math.ceil(H / scale_factor)
            full_w = math.ceil(W / scale_factor)
            
            output_sizes.append((full_h, full_w))
            scale_factors.append(scale_factor)
    
    # Clean up test tensors
    del test_tensor, test_mask, test_nested, features
    torch.cuda.empty_cache()
    
    # Choose dtype based on settings
    use_fp16 = (torch.cuda.is_available() and 
                samples.tensors.dtype == torch.float32 and
                not self.disable_half)
    Z_dtype = torch.float16 if use_fp16 else samples.tensors.dtype
    
    # Initialize output tensors for each scale
    Z_list = [
        torch.zeros((B, channels[i], *output_sizes[i]), device=device, dtype=Z_dtype)
        for i in range(num_scales)
    ]
    
    Z_masks = [
        torch.ones((B, *output_sizes[i]), dtype=torch.bool, device=device)
        for i in range(num_scales)
    ]
    
    Z_weights = [
        torch.zeros((B, 1, *output_sizes[i]), device=device, dtype=Z_dtype)
        for i in range(num_scales)
    ]
    
    # Process patches in batches
    current_batch_size = self.patch_batch_size
    min_batch_size = self.min_patch_batch_size
    max_retries = 3
    
    patch_idx = 0
    while patch_idx < num_patches:
        try:
            # Calculate end index for current batch
            batch_end = min(patch_idx + current_batch_size, num_patches)
            current_patches = patch_coords[patch_idx:batch_end]
            
            for b in range(B):
                for h_start, h_end, w_start, w_end in current_patches:
                    # Skip very small patches
                    if h_end - h_start < 32 or w_end - w_start < 32:
                        continue
                        
                    # Extract single patch
                    patch_tensor = samples.tensors[b:b+1, :, h_start:h_end, w_start:w_end]
                    patch_mask = samples.mask[b:b+1, h_start:h_end, w_start:w_end]
                    patch_nested = NestedTensor(patch_tensor, patch_mask)
                    
                    # Process through backbone
                    with torch.no_grad():
                        patch_features, _ = self.backbone(patch_nested)
                        
                        if isinstance(patch_features, dict):
                            patch_features = [patch_features[i] for i in sorted(patch_features.keys())]
                        
                        # Process each of the two scales
                        for i, scale_idx in enumerate(scale_indices):
                            patch_feat, patch_mask = patch_features[scale_idx].decompose()
                            
                            # Calculate feature map coordinates
                            feat_h_start = int(h_start / scale_factors[i])
                            feat_w_start = int(w_start / scale_factors[i])
                            feat_h_end = int(math.ceil(h_end / scale_factors[i]))
                            feat_w_end = int(math.ceil(w_end / scale_factors[i]))
                            
                            # Constrain to valid range
                            feat_h_end = min(feat_h_end, output_sizes[i][0])
                            feat_w_end = min(feat_w_end, output_sizes[i][1])
                            
                            if feat_h_end <= feat_h_start or feat_w_end <= feat_w_start:
                                continue
                            
                            # Convert to Z's dtype if needed
                            if patch_feat.dtype != Z_list[i].dtype:
                                patch_feat = patch_feat.to(Z_list[i].dtype)
                            
                            # Resize to match target region
                            feat_h_size = feat_h_end - feat_h_start
                            feat_w_size = feat_w_end - feat_w_start
                            
                            if patch_feat.shape[2] != feat_h_size or patch_feat.shape[3] != feat_w_size:
                                resized = F.interpolate(
                                    patch_feat,
                                    size=(feat_h_size, feat_w_size),
                                    mode='bilinear',
                                    align_corners=False
                                )
                            else:
                                resized = patch_feat
                            
                            # Use gaussian weight for better blending
                            y = torch.linspace(-1, 1, feat_h_size, device=device)
                            x = torch.linspace(-1, 1, feat_w_size, device=device)
                            y_weight = torch.exp(-2 * y**2)  # Gaussian weight
                            x_weight = torch.exp(-2 * x**2)
                            weight_map = y_weight.view(-1, 1) * x_weight.view(1, -1)
                            weight_map = weight_map.view(1, 1, feat_h_size, feat_w_size).to(Z_dtype)
                            
                            # Add to Z with blending
                            Z_list[i][b:b+1, :, feat_h_start:feat_h_end, feat_w_start:feat_w_end] += resized * weight_map
                            Z_weights[i][b:b+1, :, feat_h_start:feat_h_end, feat_w_start:feat_w_end] += weight_map
                            
                            # Update mask
                            if patch_mask is not None:
                                mask_resized = F.interpolate(
                                    patch_mask.float().unsqueeze(0),
                                    size=(feat_h_size, feat_w_size),
                                    mode='nearest'
                                ).squeeze(0).squeeze(0).bool()
                                
                                Z_masks[i][b, feat_h_start:feat_h_end, feat_w_start:feat_w_end] &= mask_resized
                    
                    # Free memory
                    del patch_nested, patch_tensor, patch_mask, patch_features
                    torch.cuda.empty_cache()
            
            # If we reached here without OOM, increase batch size for next iteration
            current_batch_size = min(current_batch_size + 1, self.max_patch_batch_size)
            
            # Update patch index for next batch
            patch_idx = batch_end
            
        except RuntimeError as e:
            # Handle out of memory error
            if 'out of memory' in str(e) and current_batch_size > min_batch_size:
                # Reduce batch size and retry
                torch.cuda.empty_cache()
                current_batch_size = max(current_batch_size // 2, min_batch_size)
                max_retries -= 1
                
                if max_retries <= 0:
                    # If we've retried too many times, raise the error
                    raise RuntimeError("Failed to process patches even with minimum batch size")
            else:
                # For other errors, just raise
                raise
    
    # Normalize Z tensors where weights are positive
    for i in range(num_scales):
        valid_mask = Z_weights[i] > 0
        Z_list[i][valid_mask.expand_as(Z_list[i])] /= Z_weights[i].expand_as(Z_list[i])[valid_mask.expand_as(Z_list[i])]
        
        # Convert back to float32 if needed for network processing
        if Z_list[i].dtype != torch.float32:
            Z_list[i] = Z_list[i].to(torch.float32)
    
    # Process through fusion module
    Z_processed = self.fusion_module(Z_list)
    
    # Project and prepare outputs
    srcs = []
    masks = []
    poss = []
    
    for i, scale_idx in enumerate(scale_indices):
        # Use input_proj from original model
        src = self.input_proj[scale_idx](Z_processed[i])
        mask = Z_masks[i]
        
        # Generate position embedding
        pos = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
        
        # Add to output lists
        srcs.append(src)
        masks.append(mask)
        poss.append(pos)
    
    # Handle additional feature levels if needed
    if self.num_feature_levels > len(scale_indices):
        # Use the last processed scale for the additional levels
        for l in range(len(scale_indices), self.num_feature_levels):
            if l == len(scale_indices):
                # For the third level, use the special input_proj[3]
                src = self.input_proj[3](Z_processed[-1])
            else:
                # For subsequent levels, use standard input projections
                src = self.input_proj[l+1](srcs[-1])
            
            # Create mask
            m = samples.mask
            mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
            
            # Generate position embedding
            pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
            
            # Add to lists
            srcs.append(src)
            masks.append(mask)
            poss.append(pos_l)
    
    # Keep final features for exemplar extraction
    final_features = Z_processed[-1]
    
    # Free memory
    del Z_list, Z_weights, Z_processed
    torch.cuda.empty_cache()
    
    return srcs, masks, poss, final_features


# Your current process_patches function serves as the triple_scale version

# Function to convert model to specific number of scales
def convert_model_to_scales(model, num_scales, from_pretrained=False):
    """
    Convert an existing GroundingDINO model to use 1, 2, or 3 feature scales.
    
    Args:
        model: The GroundingDINO model to convert
        num_scales: Number of scales to use (1, 2, or 3)
        from_pretrained: Whether this is being loaded from a pretrained checkpoint
        
    Returns:
        The modified model
    """
    # Record original num_feature_levels
    orig_levels = model.num_feature_levels
    
    # Set the appropriate num_feature_levels
    if num_scales == 1:
        # For single scale, we still need at least one level
        model.num_feature_levels = max(1, orig_levels)
        model.fusion_module = SingleScalePatchFusionModule(model.backbone.num_channels, model.hidden_dim)
        model.process_patches = types.MethodType(process_patches_single_scale, model)
        print(f"Model converted to use 1 feature scale (scale 2 only)")
    elif num_scales == 2:
        # For dual scale, we need at least two levels
        model.num_feature_levels = max(2, orig_levels)
        model.fusion_module = DualScalePatchFusionModule(model.backbone.num_channels, model.hidden_dim)
        model.process_patches = types.MethodType(process_patches_dual_scale, model)
        print(f"Model converted to use 2 feature scales (scales 1 and 2)")
    elif num_scales == 3:
        # For triple scale, we keep the original process_patches but limit to 3 scales
        model.num_feature_levels = max(3, orig_levels)
        # Your current PatchFusionModule is already equivalent to TripleScalePatchFusionModule
        print(f"Model using 3 feature scales (all backbone scales)")
    else:
        raise ValueError(f"Invalid number of scales: {num_scales}. Must be 1, 2, or 3.")
    
    return model


# Function to add argument to parser
def add_scale_argument(parser):
    """
    Add feature scale argument to an argparse parser
    """
    parser.add_argument('--feature_scales', type=int, default=3, choices=[1, 2, 3],
                       help='Number of feature scales to use (1=lowest memory, 3=best performance)')
    return parser