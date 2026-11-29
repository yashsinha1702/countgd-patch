# ------------------------------------------------------------------------
# Existing imports from GroundingDINO
import copy
from typing import List

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops.boxes import nms
from torchvision.ops import roi_align
from transformers import AutoTokenizer, BertModel, BertTokenizer, RobertaModel, RobertaTokenizerFast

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
from .transformer_loca import TransformerEncoder
from .positional_encoding_loca import PositionalEncodingsFixed
from .utils import MLP, ContrastiveEmbed, sigmoid_focal_loss
import math
from .matcher import build_matcher
import numpy as np
import copy
from typing import List
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops.boxes import nms
from torchvision.ops import roi_align
from transformers import AutoTokenizer, BertModel, BertTokenizer, RobertaModel, RobertaTokenizerFast
from einops import rearrange

# Import all existing utility functions and modules
from groundingdino.util import box_ops, get_tokenlizer
from groundingdino.util.misc import (
    NestedTensor, accuracy, get_world_size, interpolate, inverse_sigmoid,
    is_dist_avail_and_initialized, nested_tensor_from_tensor_list,
)
from groundingdino.util.utils import get_phrases_from_posmap
from groundingdino.util.visualizer import COCOVisualizer
from groundingdino.util.vl_utils import create_positive_map_from_span

from ..registry import MODULE_BUILD_FUNCS
from .backbone import build_backbone
from .bertwarper import (
    BertModelWarper, generate_masks_with_special_tokens,
    generate_masks_with_special_tokens_and_transfer_map,
)
from .transformer import build_transformer
from .utils import MLP, ContrastiveEmbed, sigmoid_focal_loss
from .matcher import build_matcher

import torch
import torch.nn.functional as F
from torch import nn
from einops import rearrange

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import functional as TF

import torch
import torch.nn as nn
import torch.nn.functional as F
from groundingdino.util.misc import NestedTensor



class LightCNN(nn.Module):
    """
    A memory-optimized lightweight CNN for patch feature processing
    """
    def __init__(self, feature_dim):
        super().__init__()
        
        # Use more memory-efficient architecture
        # Reduce intermediate dimensions
        mid_dim = max(feature_dim // 2, 64)  # Smaller intermediate dimension
        
        # Spatial processing with more efficient operations
        self.process = nn.Sequential(
            # First convolution - reduce channels temporarily
            nn.Conv2d(feature_dim, mid_dim, kernel_size=3, padding=1, groups=4),
            nn.BatchNorm2d(mid_dim),
            nn.ReLU(inplace=True),  # inplace ReLU saves memory
            
            # Process at reduced dimensionality
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, padding=1, groups=4),  # Use grouped convolution
            nn.BatchNorm2d(mid_dim),
            nn.ReLU(inplace=True),
            
            # Restore original dimension
            nn.Conv2d(mid_dim, feature_dim, kernel_size=1),
            nn.BatchNorm2d(feature_dim)
        )
        
        # Simplified attention
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(feature_dim, feature_dim, kernel_size=1, groups=4),  # Group convolution
            nn.Sigmoid()
        )
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
    def forward(self, Z):
        # Apply with mixed precision for memory efficiency
        with torch.cuda.amp.autocast(enabled=True):
            # Process with residual connection
            Z_processed = self.process(Z)
            Z = Z + Z_processed
            
            # Apply attention
            attention = self.attention(Z)
            Z = Z * attention
            
            # Global pooling
            features = self.global_pool(Z).squeeze(-1).squeeze(-1)
            
            return features


class ScaleProgressivePatchGDModule(nn.Module):
    """
    Memory-efficient PatchGD that processes one scale at a time with correct dtype handling
    """
    def __init__(self, hidden_dim, backbone_channels=None, patch_size=200, batch_size=2, num_queries=300, 
                 use_mixed_precision=True):  # Add option to disable mixed precision
        super().__init__()
        self.hidden_dim = hidden_dim
        self.patch_size = patch_size
        self.batch_size = batch_size
        self.num_queries = num_queries
        self.use_mixed_precision = use_mixed_precision
        
        # Project backbone features to the hidden dimension
        if isinstance(backbone_channels, list):
            self.channel_projectors = nn.ModuleList()
            for channel in backbone_channels:
                self.channel_projectors.append(nn.Linear(channel, hidden_dim))
        elif backbone_channels is not None:
            self.channel_projectors = nn.ModuleList([nn.Linear(backbone_channels, hidden_dim)])
        else:
            self.channel_projectors = None
            
        # Lightweight CNN for feature aggregation with minimal memory usage
        self.light_cnn = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=8),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )
        
        # Feature map projection for exemplar extraction - one scale at a time
        self.feature_map_proj = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1)
        
    def _analyze_backbone_structure(self, samples, backbone):
        """
        More robust implementation to analyze backbone structure
        with detailed error reporting
        """
        # Use a tiny sample to analyze backbone structure
        B, C, H, W = samples.tensors.shape
        tiny_h = min(64, H)  # Slightly larger to ensure feature extraction works
        tiny_w = min(64, W)
        device = samples.tensors.device
        
        print(f"Analyzing backbone with sample size: {tiny_h}x{tiny_w}")
        
        try:
            # Create a tiny sample for analysis
            tiny_patch = samples.tensors[:1, :, :tiny_h, :tiny_w]
            tiny_mask = samples.mask[:1, :tiny_h, :tiny_w]
            tiny_nested = NestedTensor(tiny_patch, tiny_mask)
            
            print(f"Tiny sample created: tensor shape {tiny_patch.shape}, mask shape {tiny_mask.shape}")
            
            # Process through backbone with debug info
            with torch.no_grad():
                try:
                    print("Running backbone forward pass on tiny sample...")
                    tiny_feats, tiny_poss = backbone(tiny_nested)
                    print("Backbone forward pass successful")
                    
                    # Determine the structure of features
                    if isinstance(tiny_feats, dict):
                        print(f"Backbone returned features as dict with keys: {list(tiny_feats.keys())}")
                        tiny_feats = [tiny_feats[i] for i in sorted(tiny_feats.keys())]
                    else:
                        print(f"Backbone returned features as list with length: {len(tiny_feats)}")
                    
                    print(f"Number of scales: {len(tiny_feats)}")
                    
                    # Print debug info for each scale
                    scales_info = []
                    for level, feat in enumerate(tiny_feats):
                        print(f"Analyzing scale {level}...")
                        
                        # Get feature tensor
                        feat_tensor, feat_mask = feat.decompose()
                        print(f"  Feature tensor shape: {feat_tensor.shape}")
                        print(f"  Feature mask shape: {feat_mask.shape if feat_mask is not None else None}")
                        
                        # Get channels
                        if feat_tensor.dim() == 3:  # [C, H, W]
                            c = feat_tensor.shape[0]
                            feat_h, feat_w = feat_tensor.shape[1], feat_tensor.shape[2]
                            print(f"  Feature dim=3: channels={c}, height={feat_h}, width={feat_w}")
                        else:  # [B, C, H, W]  
                            c = feat_tensor.shape[1]
                            feat_h, feat_w = feat_tensor.shape[2], feat_tensor.shape[3]
                            print(f"  Feature dim=4: batch={feat_tensor.shape[0]}, channels={c}, height={feat_h}, width={feat_w}")
                        
                        # Calculate output size for full image
                        h_ratio = tiny_h / feat_h
                        w_ratio = tiny_w / feat_w
                        full_h = max(1, int(H / h_ratio))
                        full_w = max(1, int(W / w_ratio))
                        
                        print(f"  Scale ratios: h_ratio={h_ratio:.2f}, w_ratio={w_ratio:.2f}")
                        print(f"  Full output size: {full_h}x{full_w}")
                        
                        # Get position embedding info
                        pos_c = None
                        if level < len(tiny_poss) and tiny_poss[level] is not None:
                            pos = tiny_poss[level]
                            if pos.dim() == 3:  # [C, H, W]
                                pos_c = pos.shape[0]
                                print(f"  Position dim=3: channels={pos_c}")
                            else:  # [B, C, H, W]
                                pos_c = pos.shape[1]
                                print(f"  Position dim=4: batch={pos.shape[0]}, channels={pos_c}")
                        
                        scales_info.append((c, (full_h, full_w), pos_c))
                        print(f"  Added scale info: channels={c}, size=({full_h}, {full_w}), pos_channels={pos_c}")
                    print(f"Completed backbone analysis: found {len(scales_info)} scales")
                    return scales_info
                    
                except Exception as e:
                    print(f"Error during backbone forward pass: {str(e)}")
                    import traceback
                    traceback.print_exc()
                    return None
        except Exception as e:
            print(f"Error preparing tiny sample: {str(e)}")
            import traceback
            traceback.print_exc()
            return None
        finally:
            # Clean up
            try:
                if 'tiny_nested' in locals():
                    del tiny_nested
                if 'tiny_patch' in locals():
                    del tiny_patch
                if 'tiny_mask' in locals():
                    del tiny_mask
                if 'tiny_feats' in locals():
                    del tiny_feats
                if 'tiny_poss' in locals():
                    del tiny_poss
                torch.cuda.empty_cache()
                print("Cleanup completed")
            except Exception as e:
                print(f"Error during cleanup: {str(e)}")
                pass

    def forward(self, samples, backbone):
        """
        Memory-efficient implementation that processes one scale at a time
        to avoid storing all feature maps simultaneously
        """
        # Wrap everything in try-except for robust error handling
        try:
            B, C, H, W = samples.tensors.shape
            device = samples.tensors.device
            
            print(f"Processing image of size {H}×{W} with {self.patch_size}×{self.patch_size} patches")
            
            # Calculate grid dimensions
            h_patches = (H + self.patch_size - 1) // self.patch_size
            w_patches = (W + self.patch_size - 1) // self.patch_size
            total_patches = h_patches * w_patches
            
            print(f"Grid: {h_patches}×{w_patches} = {total_patches} patches")
            
            # Initialize global feature grid
            Z = torch.zeros(B, self.hidden_dim, h_patches, w_patches, device=device)
            
            # First analyze the backbone structure to determine number of scales
            scales_info = self._analyze_backbone_structure(samples, backbone)
            if not scales_info:
                return None, None, None
                
            # Process one scale at a time to minimize memory usage
            features = []
            positions = []
            
            for scale_idx, (scale_channels, scale_size, pos_channels) in enumerate(scales_info):
                print(f"Processing scale {scale_idx+1}/{len(scales_info)}")
                
                # Initialize output tensors for this scale
                scale_h, scale_w = scale_size
                scale_tensor = torch.zeros((B, scale_channels, scale_h, scale_w), 
                                        device=device, dtype=torch.float32)  # Use float32 for consistency
                scale_mask = torch.ones((B, scale_h, scale_w), 
                                    dtype=torch.bool, device=device)
                
                if pos_channels:
                    pos_tensor = torch.zeros((B, pos_channels, scale_h, scale_w), 
                                        device=device, dtype=torch.float32)  # Use float32 for consistency
                else:
                    pos_tensor = None
                
                # Process patches for this scale
                self._process_scale_patches(
                    samples, backbone, scale_idx, 
                    Z, scale_tensor, scale_mask, pos_tensor,
                    h_patches, w_patches, H, W, scale_h, scale_w
                )
                
                # Add processed scale to output
                features.append(NestedTensor(scale_tensor, scale_mask))
                positions.append(pos_tensor if pos_tensor is not None else None)
                
                # Clear memory after each scale
                torch.cuda.empty_cache()
            
            # Process Z grid to get global features
            global_features = self.light_cnn(Z).squeeze(-1).squeeze(-1)
            
            return global_features, features, positions
            
        except Exception as e:
            print(f"Error in Scale-Progressive PatchGD: {str(e)}")
            import traceback
            traceback.print_exc()
            return None, None, None
    
    def _analyze_backbone_structure(self, samples, backbone):
        """
        More robust implementation to analyze backbone structure
        with detailed error reporting
        """
        # Use a tiny sample to analyze backbone structure
        B, C, H, W = samples.tensors.shape
        tiny_h = min(64, H)  # Slightly larger to ensure feature extraction works
        tiny_w = min(64, W)
        device = samples.tensors.device
        
        print(f"Analyzing backbone with sample size: {tiny_h}x{tiny_w}")
        
        try:
            # Create a tiny sample for analysis
            tiny_patch = samples.tensors[:1, :, :tiny_h, :tiny_w]
            tiny_mask = samples.mask[:1, :tiny_h, :tiny_w]
            tiny_nested = NestedTensor(tiny_patch, tiny_mask)
            
            print(f"Tiny sample created: tensor shape {tiny_patch.shape}, mask shape {tiny_mask.shape}")
            
            # Process through backbone with debug info
            with torch.no_grad():
                try:
                    print("Running backbone forward pass on tiny sample...")
                    tiny_feats, tiny_poss = backbone(tiny_nested)
                    print("Backbone forward pass successful")
                    
                    # Determine the structure of features
                    if isinstance(tiny_feats, dict):
                        print(f"Backbone returned features as dict with keys: {list(tiny_feats.keys())}")
                        tiny_feats = [tiny_feats[i] for i in sorted(tiny_feats.keys())]
                    else:
                        print(f"Backbone returned features as list with length: {len(tiny_feats)}")
                    
                    print(f"Number of scales: {len(tiny_feats)}")
                    
                    # Print debug info for each scale
                    scales_info = []
                    for level, feat in enumerate(tiny_feats):
                        print(f"Analyzing scale {level}...")
                        
                        # Get feature tensor
                        feat_tensor, feat_mask = feat.decompose()
                        print(f"  Feature tensor shape: {feat_tensor.shape}")
                        print(f"  Feature mask shape: {feat_mask.shape if feat_mask is not None else None}")
                        
                        # Get channels
                        if feat_tensor.dim() == 3:  # [C, H, W]
                            c = feat_tensor.shape[0]
                            feat_h, feat_w = feat_tensor.shape[1], feat_tensor.shape[2]
                            print(f"  Feature dim=3: channels={c}, height={feat_h}, width={feat_w}")
                        else:  # [B, C, H, W]  
                            c = feat_tensor.shape[1]
                            feat_h, feat_w = feat_tensor.shape[2], feat_tensor.shape[3]
                            print(f"  Feature dim=4: batch={feat_tensor.shape[0]}, channels={c}, height={feat_h}, width={feat_w}")
                        
                        # Calculate output size for full image
                        h_ratio = tiny_h / feat_h
                        w_ratio = tiny_w / feat_w
                        full_h = max(1, int(H / h_ratio))
                        full_w = max(1, int(W / w_ratio))
                        
                        print(f"  Scale ratios: h_ratio={h_ratio:.2f}, w_ratio={w_ratio:.2f}")
                        print(f"  Full output size: {full_h}x{full_w}")
                        
                        # Get position embedding info
                        pos_c = None
                        if level < len(tiny_poss) and tiny_poss[level] is not None:
                            pos = tiny_poss[level]
                            if pos.dim() == 3:  # [C, H, W]
                                pos_c = pos.shape[0]
                                print(f"  Position dim=3: channels={pos_c}")
                            else:  # [B, C, H, W]
                                pos_c = pos.shape[1]
                                print(f"  Position dim=4: batch={pos.shape[0]}, channels={pos_c}")
                        
                        scales_info.append((c, (full_h, full_w), pos_c))
                        print(f"  Added scale info: channels={c}, size=({full_h}, {full_w}), pos_channels={pos_c}")
                    
                    print(f"Completed backbone analysis: found {len(scales_info)} scales")
                    return scales_info
                    
                except Exception as e:
                    print(f"Error during backbone forward pass: {str(e)}")
                    import traceback
                    traceback.print_exc()
                    return None
        except Exception as e:
            print(f"Error preparing tiny sample: {str(e)}")
            import traceback
            traceback.print_exc()
            return None
        finally:
            # Clean up
            try:
                if 'tiny_nested' in locals():
                    del tiny_nested
                if 'tiny_patch' in locals():
                    del tiny_patch
                if 'tiny_mask' in locals():
                    del tiny_mask
                if 'tiny_feats' in locals():
                    del tiny_feats
                if 'tiny_poss' in locals():
                    del tiny_poss
                torch.cuda.empty_cache()
                print("Cleanup completed")
            except Exception as e:
                print(f"Error during cleanup: {str(e)}")
                pass
        
    def _process_scale_patches(self, samples, backbone, scale_idx, 
                              Z, scale_tensor, scale_mask, pos_tensor,
                              h_patches, w_patches, H, W, scale_h, scale_w):
        """Process all patches for a single scale with consistent dtype handling"""
        # Generate patch coordinates
        patch_coords = []
        for b in range(samples.tensors.shape[0]):
            for h_idx in range(h_patches):
                for w_idx in range(w_patches):
                    h_start = h_idx * self.patch_size
                    w_start = w_idx * self.patch_size
                    h_end = min(H, (h_idx + 1) * self.patch_size)
                    w_end = min(W, (w_idx + 1) * self.patch_size)
                    
                    # Only add valid patches
                    if h_end > h_start and w_end > w_start:
                        patch_coords.append((b, h_idx, w_idx, h_start, h_end, w_start, w_end))
        
        # Process patches in batches
        for batch_start in range(0, len(patch_coords), self.batch_size):
            # Clear CUDA cache at the beginning of each batch
            torch.cuda.empty_cache()
            
            batch_end = min(batch_start + self.batch_size, len(patch_coords))
            batch_coords = patch_coords[batch_start:batch_end]
            
            # Extract patches
            batch_patches = []
            batch_masks = []
            
            for b, h_idx, w_idx, h_start, h_end, w_start, w_end in batch_coords:
                patch = samples.tensors[b:b+1, :, h_start:h_end, w_start:w_end]
                mask = samples.mask[b:b+1, h_start:h_end, w_start:w_end]
                batch_patches.append(patch)
                batch_masks.append(mask)
            
            # Check if all patches have the same size
            same_size = len(set((p.shape[2], p.shape[3]) for p in batch_patches)) == 1
            
            try:
                # Process patches
                with torch.no_grad():
                    if same_size:
                        # Stack patches for batch processing
                        stacked_patches = torch.cat(batch_patches, dim=0)
                        stacked_masks = torch.cat(batch_masks, dim=0)
                        batch_nested = NestedTensor(stacked_patches, stacked_masks)
                        
                        # Process through backbone
                        batch_feats, batch_poss = backbone(batch_nested)
                        
                        # Extract only the scale we're processing now
                        # Convert dict to list if needed
                        if isinstance(batch_feats, dict):
                            batch_feats = [batch_feats[i] for i in sorted(batch_feats.keys())]
                        
                        # Get only the target scale
                        if scale_idx < len(batch_feats):
                            feat = batch_feats[scale_idx]
                            pos = batch_poss[scale_idx] if scale_idx < len(batch_poss) else None
                            
                            # Add batch results to output tensors
                            for idx, (b, h_idx, w_idx, h_start, h_end, w_start, w_end) in enumerate(batch_coords):
                                if idx < stacked_patches.shape[0]:
                                    self._add_patch_to_scale(
                                        feat, pos, b, h_idx, w_idx, h_start, h_end, w_start, w_end,
                                        H, W, scale_h, scale_w, Z, scale_tensor, scale_mask, pos_tensor,
                                        patch_idx=idx
                                    )
                            
                            # If this is the deepest scale, also update Z grid for global features
                            if scale_idx == len(batch_feats) - 1:
                                last_feat = batch_feats[-1]
                                self._update_global_features(last_feat, batch_coords, Z)
                        
                        # Clean up
                        del batch_nested, stacked_patches, stacked_masks
                        for var_name in ['batch_feats', 'batch_poss', 'feat', 'pos']:
                            if var_name in locals():
                                del locals()[var_name]
                    else:
                        # Process each patch individually
                        for idx, (patch, mask, coords) in enumerate(zip(batch_patches, batch_masks, batch_coords)):
                            b, h_idx, w_idx, h_start, h_end, w_start, w_end = coords
                            
                            # Process single patch
                            patch_nested = NestedTensor(patch, mask)
                            patch_feats, patch_poss = backbone(patch_nested)
                            
                            # Convert dict to list if needed
                            if isinstance(patch_feats, dict):
                                patch_feats = [patch_feats[i] for i in sorted(patch_feats.keys())]
                            
                            # Get only the target scale
                            if scale_idx < len(patch_feats):
                                feat = patch_feats[scale_idx]
                                pos = patch_poss[scale_idx] if scale_idx < len(patch_poss) else None
                                
                                # Add to output tensors
                                self._add_patch_to_scale(
                                    feat, pos, b, h_idx, w_idx, h_start, h_end, w_start, w_end,
                                    H, W, scale_h, scale_w, Z, scale_tensor, scale_mask, pos_tensor
                                )
                                
                                # If this is the deepest scale, also update Z grid
                                if scale_idx == len(patch_feats) - 1:
                                    self._update_global_features(
                                        patch_feats[-1], [(b, h_idx, w_idx, h_start, h_end, w_start, w_end)], Z
                                    )
                            
                            # Clean up
                            del patch_nested, patch_feats, patch_poss
                            torch.cuda.empty_cache()
            except Exception as e:
                print(f"Error processing batch: {str(e)}")
                import traceback
                traceback.print_exc()
            finally:
                # Clean up
                del batch_patches, batch_masks
                torch.cuda.empty_cache()
                
            # Print progress every 10 batches
            if batch_start % 10 == 0:
                print(f"  Processed {batch_start}/{len(patch_coords)} patches")
    
    def _add_patch_to_scale(self, feat, pos, b, h_idx, w_idx, h_start, h_end, w_start, w_end,
                           H, W, scale_h, scale_w, Z, scale_tensor, scale_mask, pos_tensor, patch_idx=0):
        """Add a patch's feature and position to the scale outputs with consistent dtypes"""
        # Extract feature tensor and mask
        feat_tensor, feat_mask = feat.decompose()
        
        # Get patch tensor and mask
        if feat_tensor.dim() == 4 and feat_tensor.shape[0] > 1:
            # Multi-patch batch
            if patch_idx < feat_tensor.shape[0]:
                patch_tensor = feat_tensor[patch_idx:patch_idx+1]
                if feat_mask is not None and feat_mask.dim() == 3 and feat_mask.shape[0] > 1:
                    patch_mask = feat_mask[patch_idx:patch_idx+1]
                else:
                    patch_mask = feat_mask
            else:
                return
        else:
            # Single patch
            patch_tensor = feat_tensor.unsqueeze(0) if feat_tensor.dim() == 3 else feat_tensor
            patch_mask = feat_mask
        
        # Calculate feature map coordinates for this patch
        feat_h_start = int(h_start * scale_h / H)
        feat_w_start = int(w_start * scale_w / W)
        feat_h_end = int(h_end * scale_h / H)
        feat_w_end = int(w_end * scale_w / W)
        
        # Skip invalid regions
        if feat_h_end <= feat_h_start or feat_w_end <= feat_w_start:
            return
        
        # Calculate target size
        feat_h = feat_h_end - feat_h_start
        feat_w = feat_w_end - feat_w_start
        
        # Resize patch tensor if needed
        if patch_tensor.shape[2] != feat_h or patch_tensor.shape[3] != feat_w:
            # Use mixed precision only if enabled and not interfering with model
            context_manager = torch.cuda.amp.autocast(enabled=self.use_mixed_precision) if hasattr(torch.cuda, 'amp') else nullcontext()
            with context_manager:
                patch_tensor = F.interpolate(
                    patch_tensor, 
                    size=(feat_h, feat_w),
                    mode='bilinear',
                    align_corners=False
                )
                
                # Also resize mask if needed
                if patch_mask is not None:
                    if patch_mask.dim() == 2:  # [H, W]
                        patch_mask = patch_mask.unsqueeze(0)  # [1, H, W]
                    
                    patch_mask = F.interpolate(
                        patch_mask.unsqueeze(1).float(),  # [B, 1, H, W]
                        size=(feat_h, feat_w),
                        mode='nearest'
                    ).squeeze(1).bool()  # [B, H, W]
                    
                    if patch_mask.dim() > 2:
                        patch_mask = patch_mask[0]  # Extract first item
        
        # Ensure patch_tensor matches scale_tensor dtype
        if patch_tensor.dtype != scale_tensor.dtype:
            patch_tensor = patch_tensor.to(dtype=scale_tensor.dtype)
            
        # Add to scale tensors
        scale_tensor[b, :, feat_h_start:feat_h_end, feat_w_start:feat_w_end] = patch_tensor[0]
        
        if patch_mask is not None:
            scale_mask[b, feat_h_start:feat_h_end, feat_w_start:feat_w_end] = patch_mask
        
        # Handle position tensor if available
        if pos is not None and pos_tensor is not None:
            # Extract position tensor
            if pos.dim() == 4 and pos.shape[0] > 1:
                if patch_idx < pos.shape[0]:
                    patch_pos = pos[patch_idx:patch_idx+1]
                else:
                    return
            else:
                patch_pos = pos.unsqueeze(0) if pos.dim() == 3 else pos
            
            # Resize if needed
            if patch_pos.shape[2] != feat_h or patch_pos.shape[3] != feat_w:
                # Use mixed precision only if enabled and not interfering with model
                context_manager = torch.cuda.amp.autocast(enabled=self.use_mixed_precision) if hasattr(torch.cuda, 'amp') else nullcontext()
                with context_manager:
                    patch_pos = F.interpolate(
                        patch_pos,
                        size=(feat_h, feat_w),
                        mode='bilinear',
                        align_corners=False
                    )
            
            # Ensure patch_pos matches pos_tensor dtype
            if patch_pos.dtype != pos_tensor.dtype:
                patch_pos = patch_pos.to(dtype=pos_tensor.dtype)
                
            # Add to position tensor
            pos_tensor[b, :, feat_h_start:feat_h_end, feat_w_start:feat_w_end] = patch_pos[0]
    
    def _update_global_features(self, feat, batch_coords, Z):
        """Update global feature grid Z with features from the last scale"""
        # Extract feature tensor
        feat_tensor, _ = feat.decompose()
            
        for idx, (b, h_idx, w_idx, h_start, h_end, w_start, w_end) in enumerate(batch_coords):
            # Extract patch tensor
            if feat_tensor.dim() == 4 and feat_tensor.shape[0] > 1:
                if idx < feat_tensor.shape[0]:
                    patch_tensor = feat_tensor[idx:idx+1]
                else:
                    continue
            else:
                patch_tensor = feat_tensor.unsqueeze(0) if feat_tensor.dim() == 3 else feat_tensor
                
            # Pool to get global feature
            global_feat = F.adaptive_avg_pool2d(patch_tensor, 1).squeeze(-1).squeeze(-1)
                
            # Project if needed
            if hasattr(self, 'channel_projectors') and self.channel_projectors is not None:
                if isinstance(self.channel_projectors, nn.ModuleList) and len(self.channel_projectors) > 0:
                    # Use the last projector for the deepest features
                    global_feat = self.channel_projectors[-1](global_feat)
                
            # Add to Z grid
            Z[b, :, h_idx, w_idx] = global_feat

    def process_exemplars(self, features, exemplars):
        """Process exemplars with memory efficiency and proper box format for roi_align"""
        if not exemplars or len(exemplars) == 0 or exemplars[0].numel() == 0:
            return None
            
        bs = len(exemplars)
        num_exemplars = exemplars[0].shape[0] if exemplars[0].numel() > 0 else 0
        
        if num_exemplars == 0:
            return None
        
        # Process one scale at a time to avoid storing all scales at once
        # Use only the first scale (typically has sufficient detail for exemplars)
        if not features or len(features) == 0:
            return None
            
        try:
            # Get the first feature level
            first_feat = features[0]
            feat_tensor, _ = first_feat.decompose()
            
            # Store original dtype to match later
            orig_dtype = feat_tensor.dtype
            
            # Ensure batch dimension
            if feat_tensor.dim() == 3:  # [C, H, W]
                feat_tensor = feat_tensor.unsqueeze(0)  # [1, C, H, W]
                
            # Apply projection
            projected_feat = self.feature_map_proj(feat_tensor)
            
            # Process exemplars in small batches to save memory
            exemplar_tokens = []
            for b in range(bs):
                batch_exemplars = exemplars[b]
                batch_tokens = []
                
                # Process in mini-batches of 5
                for idx in range(0, batch_exemplars.shape[0], 5):
                    end_idx = min(idx + 5, batch_exemplars.shape[0])
                    mini_batch = batch_exemplars[idx:end_idx]
                    
                    # Add batch dimension and format for roi_align
                    # roi_align expects boxes in format [batch_idx, x1, y1, x2, y2]
                    # where batch_idx is the index of the image in the batch
                    boxes = []
                    for i in range(mini_batch.shape[0]):
                        # Extract the box coordinates
                        x1, y1, x2, y2 = mini_batch[i].tolist()
                        # Add the batch index (0 since we're processing one image at a time)
                        box = [0, x1, y1, x2, y2]
                        boxes.append(box)
                    
                    # Convert to tensor with the right shape [K, 5]
                    roi_boxes = torch.tensor(boxes, device=mini_batch.device, dtype=torch.float32)
                    
                    # Extract tokens using roi_align
                    tokens = roi_align(
                        projected_feat[b:b+1],
                        boxes=roi_boxes,
                        output_size=(1, 1),
                        spatial_scale=1/8,  # Scale factor for ROI coordinates
                        aligned=True
                    ).squeeze(-1).squeeze(-1)
                    
                    batch_tokens.append(tokens)
                
                # Combine batch tokens
                if batch_tokens:
                    batch_tokens = torch.cat(batch_tokens, dim=0)
                    exemplar_tokens.append(batch_tokens)
                else:
                    # Handle case with no valid tokens
                    empty_tokens = torch.zeros(
                        (num_exemplars, projected_feat.shape[1]), 
                        device=projected_feat.device,
                        dtype=projected_feat.dtype
                    )
                    exemplar_tokens.append(empty_tokens)
            
            # Stack across batches and reshape
            result = torch.stack([tokens.reshape(num_exemplars, -1) for tokens in exemplar_tokens])
            
            # Ensure output matches original dtype
            if result.dtype != orig_dtype:
                result = result.to(dtype=orig_dtype)
                
            return result
            
        except Exception as e:
            print(f"Error processing exemplars: {str(e)}")
            import traceback
            traceback.print_exc()
            return None
        finally:
            # Clean up
            if 'projected_feat' in locals():
                del projected_feat
            torch.cuda.empty_cache()
        

class GroundingDINO(nn.Module):
    """
    GroundingDINO model with scale-progressive patch-based processing for memory efficiency
    """
    def __init__(
        self,
        backbone,
        transformer,
        num_queries,
        aux_loss=False,
        iter_update=False,
        query_dim=2,
        num_feature_levels=1,
        nheads=8,
        two_stage_type="no",
        dec_pred_bbox_embed_share=True,
        two_stage_class_embed_share=True,
        two_stage_bbox_embed_share=True,
        num_patterns=0,
        dn_number=100,
        dn_box_noise_scale=0.4,
        dn_label_noise_ratio=0.5,
        dn_labelbook_size=100,
        text_encoder_type="bert-base-uncased",
        sub_sentence_present=True,
        max_text_len=256,
        use_patch_processing=True,  # Flag to enable/disable patch processing
        use_scale_progressive=True,  # Flag to enable/disable scale-progressive approach
        patch_size=200,             # Size of each patch
        patch_batch_size=2,         # Number of patches to process at once
        max_memory_mb=None,         # Maximum memory target in MB (auto-tune if None)
    ):
        super().__init__()
        self.num_queries = num_queries
        self.transformer = transformer
        self.hidden_dim = hidden_dim = transformer.d_model
        self.num_feature_levels = num_feature_levels
        self.nheads = nheads
        self.max_text_len = max_text_len
        self.sub_sentence_present = sub_sentence_present
        
        # Patch processing configuration
        self.use_patch_processing = use_patch_processing
        self.use_scale_progressive = use_scale_progressive
        self.max_memory_mb = max_memory_mb
        
        # Add patch processing module
        if use_scale_progressive:
            self.patch_gd = ScaleProgressivePatchGDModule(
                hidden_dim=hidden_dim,
                backbone_channels=backbone.num_channels,
                patch_size=patch_size,
                batch_size=patch_batch_size,
                num_queries=num_queries
            )
        else:
            self.patch_gd = PatchGDModule(
                hidden_dim=hidden_dim,
                backbone_channels=backbone.num_channels,
                patch_size=patch_size,
                batch_size=patch_batch_size,
                num_queries=num_queries
            )
        
        # Visual exemplar cropping
        self.feature_map_proj = nn.Conv2d(
            (256 + 512 + 1024), hidden_dim, kernel_size=1
        )

        # Query dimension
        self.query_dim = query_dim
        assert query_dim == 4

        # For dn training
        self.num_patterns = num_patterns
        self.dn_number = dn_number
        self.dn_box_noise_scale = dn_box_noise_scale
        self.dn_label_noise_ratio = dn_label_noise_ratio
        self.dn_labelbook_size = dn_labelbook_size

        # BERT setup
        self.tokenizer = get_tokenlizer.get_tokenlizer(text_encoder_type)
        self.bert = get_tokenlizer.get_pretrained_language_model(text_encoder_type)
        self.bert.pooler.dense.weight.requires_grad_(False)
        self.bert.pooler.dense.bias.requires_grad_(False)
        self.bert = BertModelWarper(bert_model=self.bert)

        # Text feature mapping
        self.feat_map = nn.Linear(self.bert.config.hidden_size, hidden_dim, bias=True)
        nn.init.constant_(self.feat_map.bias.data, 0)
        nn.init.xavier_uniform_(self.feat_map.weight.data)

        # Special tokens
        self.specical_tokens = self.tokenizer.convert_tokens_to_ids(["[CLS]", "[SEP]", ".", "?"])

        # Prepare input projection layers
        if num_feature_levels > 1:
            num_backbone_outs = len(backbone.num_channels)
            input_proj_list = []
            for _ in range(num_backbone_outs):
                in_channels = backbone.num_channels[_]
                input_proj_list.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
                        nn.GroupNorm(32, hidden_dim),
                    )
                )
            for _ in range(num_feature_levels - num_backbone_outs):
                input_proj_list.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=2, padding=1),
                        nn.GroupNorm(32, hidden_dim),
                    )
                )
                in_channels = hidden_dim
            self.input_proj = nn.ModuleList(input_proj_list)
        else:
            assert two_stage_type == "no", "two_stage_type should be no if num_feature_levels=1 !!!"
            self.input_proj = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(backbone.num_channels[-1], hidden_dim, kernel_size=1),
                        nn.GroupNorm(32, hidden_dim),
                    )
                ]
            )

        # Model parameters
        self.backbone = backbone
        self.aux_loss = aux_loss
        self.box_pred_damping = None
        self.iter_update = iter_update
        assert iter_update, "Why not iter_update?"

        # Prediction layers
        self.dec_pred_bbox_embed_share = dec_pred_bbox_embed_share
        _class_embed = ContrastiveEmbed()
        _bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        nn.init.constant_(_bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(_bbox_embed.layers[-1].bias.data, 0)

        # Box and class embedding layers
        if dec_pred_bbox_embed_share:
            box_embed_layerlist = [_bbox_embed for i in range(transformer.num_decoder_layers)]
        else:
            box_embed_layerlist = [
                copy.deepcopy(_bbox_embed) for i in range(transformer.num_decoder_layers)
            ]
        class_embed_layerlist = [_class_embed for i in range(transformer.num_decoder_layers)]
        self.bbox_embed = nn.ModuleList(box_embed_layerlist)
        self.class_embed = nn.ModuleList(class_embed_layerlist)
        self.transformer.decoder.bbox_embed = self.bbox_embed
        self.transformer.decoder.class_embed = self.class_embed

        # Two-stage parameters
        self.two_stage_type = two_stage_type
        assert two_stage_type in ["no", "standard"]
        if two_stage_type != "no":
            if two_stage_bbox_embed_share:
                assert dec_pred_bbox_embed_share
                self.transformer.enc_out_bbox_embed = _bbox_embed
            else:
                self.transformer.enc_out_bbox_embed = copy.deepcopy(_bbox_embed)

            if two_stage_class_embed_share:
                assert dec_pred_bbox_embed_share
                self.transformer.enc_out_class_embed = _class_embed
            else:
                self.transformer.enc_out_class_embed = copy.deepcopy(_class_embed)

            self.refpoint_embed = None

        self._reset_parameters()

    def _reset_parameters(self):
        # init input_proj
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)

    def init_ref_points(self, use_num_queries):
        self.refpoint_embed = nn.Embedding(use_num_queries, self.query_dim)

    def add_exemplar_tokens(self, tokenized, text_dict, exemplar_tokens, labels):
        input_ids = tokenized["input_ids"]
        
        device = input_ids.device
        new_input_ids = []
        encoded_text = text_dict["encoded_text"]
        new_encoded_text = []
        text_token_mask = text_dict["text_token_mask"]
        new_text_token_mask = []
        position_ids = text_dict["position_ids"]
        text_self_attention_masks = text_dict["text_self_attention_masks"]
        
        for sample_ind in range(len(labels)):
            label = labels[sample_ind][0]
            exemplars = exemplar_tokens[sample_ind]
            label_count = -1
            assert len(input_ids[sample_ind]) == len(position_ids[sample_ind])
            
            # Find where to insert exemplar tokens
            found_insertion_point = False
            for token_ind in range(len(input_ids[sample_ind])):
                input_id = input_ids[sample_ind][token_ind]
                if (
                    (token_ind < (len(input_ids[sample_ind]) - 1))
                    and (input_id == 1012 or input_id == 101)
                    and (input_ids[sample_ind][token_ind + 1] == 1012)
                ):
                    # Handle no text /modality dropout case.
                    ind_to_insert_exemplar = token_ind + 1
                    found_insertion_point = True
                    break
                if (input_id not in self.specical_tokens) and (
                    token_ind == 0
                    or (input_ids[sample_ind][token_ind - 1] in self.specical_tokens)
                ):
                    label_count += 1
                if label_count == label:
                    # Get the index where to insert the exemplar tokens.
                    ind_to_insert_exemplar = token_ind
                    while (ind_to_insert_exemplar < len(input_ids[sample_ind]) and 
                           input_ids[sample_ind][ind_to_insert_exemplar] not in self.specical_tokens):
                        ind_to_insert_exemplar += 1
                    found_insertion_point = True
                    break
            
            # If we couldn't find a place to insert, use the end of the sequence
            if not found_insertion_point:
                ind_to_insert_exemplar = len(input_ids[sample_ind]) - 1

            # * token indicates exemplar.
            new_input_ids.append(
                torch.cat(
                    [
                        input_ids[sample_ind][:ind_to_insert_exemplar],
                        torch.tensor([1008] * exemplars.shape[0], device=device),
                        input_ids[sample_ind][ind_to_insert_exemplar:],
                    ]
                )
            )
            new_encoded_text.append(
                torch.cat(
                    [
                        encoded_text[sample_ind][:ind_to_insert_exemplar, :],
                        exemplars,
                        encoded_text[sample_ind][ind_to_insert_exemplar:, :],
                    ]
                )
            )
            new_text_token_mask.append(
                torch.cat(
                    [
                        text_token_mask[sample_ind][:ind_to_insert_exemplar],
                        torch.full((exemplars.shape[0],), True, device=device),
                        text_token_mask[sample_ind][ind_to_insert_exemplar:],
                    ]
                )
            )

        tokenized["input_ids"] = torch.stack(new_input_ids)

        (
            text_self_attention_masks,
            position_ids,
            _,
        ) = generate_masks_with_special_tokens_and_transfer_map(
            tokenized, self.specical_tokens, None
        )

        return {
            "encoded_text": torch.stack(new_encoded_text),
            "text_token_mask": torch.stack(new_text_token_mask),
            "position_ids": position_ids,
            "text_self_attention_masks": text_self_attention_masks,
        }
    def _process_exemplars_standard(self, features, exemplars):
        """Standard exemplar processing with proper box format for roi_align"""
        # Combine multi-level features and apply feature projection
        combined = []
        for feat in features:
            if feat is None:
                continue
                
            tensor, _ = feat.decompose()
            if tensor.dim() == 3:
                tensor = tensor.unsqueeze(0)
                
            # Resize to match first feature map size
            if combined and tensor.shape[2:] != combined[0].shape[2:]:
                tensor = F.interpolate(
                    tensor, 
                    size=combined[0].shape[2:], 
                    mode='bilinear',
                    align_corners=False
                )
                
            combined.append(tensor)
        
        if not combined:
            return None
            
        # Concatenate along channel dimension
        combined_features = torch.cat(combined, dim=1)
        
        # Apply projection
        combined_features = self.feature_map_proj(combined_features)
        
        # Extract exemplar tokens
        bs = len(exemplars)
        num_exemplars = exemplars[0].shape[0] if exemplars and len(exemplars) > 0 else 0
        
        if num_exemplars > 0:
            try:
                # Format boxes for roi_align (needs [batch_idx, x1, y1, x2, y2])
                roi_boxes = []
                for b, boxes in enumerate(exemplars):
                    for box in boxes:
                        x1, y1, x2, y2 = box.tolist()
                        roi_boxes.append([b, x1, y1, x2, y2])
                        
                # Convert to tensor
                roi_boxes = torch.tensor(roi_boxes, device=combined_features.device, dtype=torch.float32)
                
                # Extract tokens
                tokens = roi_align(
                    combined_features,
                    boxes=roi_boxes,
                    output_size=(1, 1),
                    spatial_scale=(1 / 8),
                    aligned=True
                ).squeeze(-1).squeeze(-1)
                
                # Reshape tokens to [bs, num_exemplars, hidden_dim]
                tokens_list = []
                start_idx = 0
                for b in range(bs):
                    end_idx = start_idx + exemplars[b].shape[0]
                    tokens_list.append(tokens[start_idx:end_idx])
                    start_idx = end_idx
                    
                # Return stacked tokens
                if all(t.shape[0] == num_exemplars for t in tokens_list):
                    return torch.stack([t.reshape(num_exemplars, -1) for t in tokens_list])
                else:
                    # Handle case with different numbers of exemplars per batch
                    max_exemplars = max(t.shape[0] for t in tokens_list)
                    padded_tokens = []
                    for t in tokens_list:
                        if t.shape[0] < max_exemplars:
                            padding = torch.zeros(
                                (max_exemplars - t.shape[0], t.shape[1]), 
                                device=t.device, 
                                dtype=t.dtype
                            )
                            t = torch.cat([t, padding], dim=0)
                        padded_tokens.append(t)
                    return torch.stack(padded_tokens)
                    
            except Exception as e:
                print(f"Error processing exemplars in standard method: {str(e)}")
                import traceback
                traceback.print_exc()
                return None
        else:
            return None
            
    def _process_cropped_exemplars(self, features, exemplars, samples, orig_img, crop_width, crop_height):
        """Process exemplars for the cropped case with proper box format for roi_align"""
        # Check if exemplars is valid
        num_exemplars = exemplars[0].shape[0] if exemplars and len(exemplars) > 0 else 0
        if num_exemplars == 0:
            return None
            
        # Get dimensions from samples
        (h, w) = samples.decompose()[0][0].shape[1], samples.decompose()[0][0].shape[2]
        (orig_img_h, orig_img_w) = orig_img.shape[1], orig_img.shape[2]
        bs = len(samples.decompose()[0])

        try:
            # Process each exemplar
            exemp_imgs = []
            new_exemplars = []

            for exemp in exemplars[0]:
                # Calculate crop boundaries around exemplar
                center_x = (exemp[0] + exemp[2]) / 2
                center_y = (exemp[1] + exemp[3]) / 2
                start_x = max(int(center_x - crop_width / 2), 0)
                end_x = min(int(center_x + crop_width / 2), orig_img_w)
                start_y = max(int(center_y - crop_height / 2), 0)
                end_y = min(int(center_y + crop_height / 2), orig_img_h)
                
                # Calculate scaling factors
                scale_x = w / (end_x - start_x)
                scale_y = h / (end_y - start_y)
                
                # Resize the cropped region
                exemp_imgs.append(
                    TF.resize(
                        orig_img[:, start_y:end_y, start_x:end_x],
                        (h, w),
                        interpolation=TF.InterpolationMode.BICUBIC,
                    )
                )
                
                # Scale exemplar coordinates to match the resized crop
                new_exemplars.append(
                    [
                        (exemp[0] - start_x) * scale_x,
                        (exemp[1] - start_y) * scale_y,
                        (exemp[2] - start_x) * scale_x,
                        (exemp[3] - start_y) * scale_y,
                    ]
                )

            # Process the exemplar images through the backbone
            exemp_imgs = nested_tensor_from_tensor_list(exemp_imgs)
            features_exemp, _ = self.backbone(exemp_imgs)
            
            # Combine multi-level features and apply feature projection  
            combined_features = []
            for feat in features_exemp:
                if feat is None:
                    continue
                    
                tensor, _ = feat.decompose()
                if tensor.dim() == 3:
                    tensor = tensor.unsqueeze(0)
                    
                # Resize to match first feature map size
                if combined_features and tensor.shape[2:] != combined_features[0].shape[2:]:
                    tensor = F.interpolate(
                        tensor, 
                        size=combined_features[0].shape[2:], 
                        mode='bilinear',
                        align_corners=False
                    )
                    
                combined_features.append(tensor)
                
            if not combined_features:
                return None
                
            # Concatenate along channel dimension
            combined = torch.cat(combined_features, dim=1)
            
            # Apply projection
            combined = self.feature_map_proj(combined)
            
            # Format boxes for roi_align (needs [batch_idx, x1, y1, x2, y2])
            roi_boxes = []
            for i, box in enumerate(new_exemplars):
                roi_boxes.append([0, box[0], box[1], box[2], box[3]])
                
            # Convert to tensor
            roi_boxes = torch.tensor(roi_boxes, device=combined.device, dtype=torch.float32)

            # Extract exemplar tokens with ROI align
            exemplar_tokens = (
                roi_align(
                    combined,
                    boxes=roi_boxes,
                    output_size=(1, 1),
                    spatial_scale=(1 / 8),
                    aligned=True,
                )
                .squeeze(-1)
                .squeeze(-1)
                .reshape(num_exemplars, self.hidden_dim)
            )

            # Stack to match batch size
            return torch.stack([exemplar_tokens] * bs)
            
        except Exception as e:
            print(f"Error processing cropped exemplars: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

    def _process_text(self, captions, device):
        """Process text with minimal memory usage"""
        # Tokenize captions
        tokenized = self.tokenizer(captions, padding="longest", return_tensors="pt").to(device)

        # Generate masks with special tokens
        (
            text_self_attention_masks,
            position_ids,
            cate_to_token_mask_list,
        ) = generate_masks_with_special_tokens_and_transfer_map(
            tokenized, self.specical_tokens, self.tokenizer
        )

        # Truncate if needed
        if text_self_attention_masks.shape[1] > self.max_text_len:
            text_self_attention_masks = text_self_attention_masks[
                :, : self.max_text_len, : self.max_text_len
            ]
            position_ids = position_ids[:, : self.max_text_len]
            tokenized["input_ids"] = tokenized["input_ids"][:, : self.max_text_len]
            tokenized["attention_mask"] = tokenized["attention_mask"][
                :, : self.max_text_len
            ]
            if "token_type_ids" in tokenized:
                tokenized["token_type_ids"] = tokenized["token_type_ids"][
                    :, : self.max_text_len
                ]

        # Extract text embeddings
        if self.sub_sentence_present:
            tokenized_for_encoder = {
                k: v for k, v in tokenized.items() if k != "attention_mask"
            }
            tokenized_for_encoder["attention_mask"] = text_self_attention_masks
            tokenized_for_encoder["position_ids"] = position_ids
        else:
            tokenized_for_encoder = tokenized

        # Process with BERT
        with torch.cuda.amp.autocast(enabled=True):  # Use mixed precision
            bert_output = self.bert(**tokenized_for_encoder)
            encoded_text = self.feat_map(bert_output["last_hidden_state"])

        # Get text token mask
        text_token_mask = tokenized.attention_mask.bool()

        # Apply length limit
        if encoded_text.shape[1] > self.max_text_len:
            encoded_text = encoded_text[:, : self.max_text_len, :]
            text_token_mask = text_token_mask[:, : self.max_text_len]
            position_ids = position_ids[:, : self.max_text_len]
            text_self_attention_masks = text_self_attention_masks[
                :, : self.max_text_len, : self.max_text_len
            ]

        # Create text dictionary
        text_dict = {
            "encoded_text": encoded_text,
            "text_token_mask": text_token_mask,
            "position_ids": position_ids,
            "text_self_attention_masks": text_self_attention_masks,
        }

        return tokenized, text_dict
    
    def _process_exemplars_standard(self, features, exemplars):
        """Standard exemplar processing for backwards compatibility"""
        # Combine multi-level features and apply feature projection
        combined = []
        for feat in features:
            if feat is None:
                continue
                
            tensor, _ = feat.decompose()
            if tensor.dim() == 3:
                tensor = tensor.unsqueeze(0)
                
            # Resize to match first feature map size
            if combined and tensor.shape[2:] != combined[0].shape[2:]:
                tensor = F.interpolate(
                    tensor, 
                    size=combined[0].shape[2:], 
                    mode='bilinear',
                    align_corners=False
                )
                
            combined.append(tensor)
        
        if not combined:
            return None
            
        # Concatenate along channel dimension
        combined_features = torch.cat(combined, dim=1)
        
        # Apply projection
        combined_features = self.feature_map_proj(combined_features)
        
        # Extract exemplar tokens
        bs = len(exemplars)
        num_exemplars = exemplars[0].shape[0] if exemplars and len(exemplars) > 0 else 0
        
        if num_exemplars > 0:
            exemplar_tokens = roi_align(
                combined_features,
                boxes=exemplars,
                output_size=(1, 1),
                spatial_scale=(1 / 8),
                aligned=True
            ).squeeze(-1).squeeze(-1).reshape(bs, num_exemplars, -1)
            
            return exemplar_tokens
        else:
            return None
    
    def _process_cropped_exemplars(self, features, exemplars, samples, orig_img, crop_width, crop_height):
        """Process exemplars for the cropped case with correct dimensionality"""
        # Check if exemplars is valid
        num_exemplars = exemplars[0].shape[0] if exemplars and len(exemplars) > 0 else 0
        if num_exemplars == 0:
            return None
            
        # Get dimensions from samples
        (h, w) = samples.decompose()[0][0].shape[1], samples.decompose()[0][0].shape[2]
        (orig_img_h, orig_img_w) = orig_img.shape[1], orig_img.shape[2]
        bs = len(samples.decompose()[0])

        # Process each exemplar
        exemp_imgs = []
        new_exemplars = []

        for exemp in exemplars[0]:
            # Calculate crop boundaries around exemplar
            center_x = (exemp[0] + exemp[2]) / 2
            center_y = (exemp[1] + exemp[3]) / 2
            start_x = max(int(center_x - crop_width / 2), 0)
            end_x = min(int(center_x + crop_width / 2), orig_img_w)
            start_y = max(int(center_y - crop_height / 2), 0)
            end_y = min(int(center_y + crop_height / 2), orig_img_h)
            
            # Calculate scaling factors
            scale_x = w / (end_x - start_x)
            scale_y = h / (end_y - start_y)
            
            # Resize the cropped region
            exemp_imgs.append(
                TF.resize(
                    orig_img[:, start_y:end_y, start_x:end_x],
                    (h, w),
                    interpolation=TF.InterpolationMode.BICUBIC,
                )
            )
            
            # Scale exemplar coordinates to match the resized crop
            new_exemplars.append(
                [
                    (exemp[0] - start_x) * scale_x,
                    (exemp[1] - start_y) * scale_y,
                    (exemp[2] - start_x) * scale_x,
                    (exemp[3] - start_y) * scale_y,
                ]
            )

        # Process the exemplar images through the backbone
        exemp_imgs = nested_tensor_from_tensor_list(exemp_imgs)
        features_exemp, _ = self.backbone(exemp_imgs)
        
        # Combine multi-level features and apply feature projection  
        combined_features = []
        for feat in features_exemp:
            if feat is None:
                continue
                
            tensor, _ = feat.decompose()
            if tensor.dim() == 3:
                tensor = tensor.unsqueeze(0)
                
            # Resize to match first feature map size
            if combined_features and tensor.shape[2:] != combined_features[0].shape[2:]:
                tensor = F.interpolate(
                    tensor, 
                    size=combined_features[0].shape[2:], 
                    mode='bilinear',
                    align_corners=False
                )
                
            combined_features.append(tensor)
            
        if not combined_features:
            return None
            
        # Concatenate along channel dimension
        combined = torch.cat(combined_features, dim=1)
        
        # Apply projection
        combined = self.feature_map_proj(combined)
        
        # Convert exemplar coordinates to tensor format
        new_exemplars = [
            torch.tensor(exemp).unsqueeze(0).to(samples.tensors.device) for exemp in new_exemplars
        ]

        # Extract exemplar tokens with ROI align
        exemplar_tokens = (
            roi_align(
                combined,
                boxes=new_exemplars,
                output_size=(1, 1),
                spatial_scale=(1 / 8),
                aligned=True,
            )
            .squeeze(-1)
            .squeeze(-1)
            .reshape(num_exemplars, self.hidden_dim)
        )

        # Stack to match batch size
        return torch.stack([exemplar_tokens] * bs)
    
    def _adjust_batch_size_for_memory(self):
        """Dynamically adjust batch size based on available GPU memory"""
        try:
            import torch
            import gc
            
            # Force garbage collection
            gc.collect()
            torch.cuda.empty_cache()
            
            # Get current memory usage
            device = torch.cuda.current_device()
            total_memory = torch.cuda.get_device_properties(device).total_memory
            allocated = torch.cuda.memory_allocated(device)
            reserved = torch.cuda.memory_reserved(device)
            free_memory = total_memory - allocated - reserved
            
            # Convert to MB
            free_memory_mb = free_memory / (1024 * 1024)
            
            # Adjust batch size based on available memory
            # Conservative estimate: need at least 1000MB per patch
            memory_per_patch = 1000  # MB
            
            # Calculate new batch size
            new_batch_size = max(1, int(free_memory_mb / memory_per_patch))
            
            # Cap at reasonable maximum
            new_batch_size = min(new_batch_size, 8)
            
            # Set new batch size
            old_batch_size = self.patch_gd.batch_size
            self.patch_gd.batch_size = new_batch_size
            
            if old_batch_size != new_batch_size:
                print(f"Adjusted patch batch size from {old_batch_size} to {new_batch_size} based on available memory")
            
            return new_batch_size
        except Exception as e:
            print(f"Error adjusting batch size: {str(e)}")
            return self.patch_gd.batch_size  # Return current batch size on error
        
    def _set_aux_loss(self, outputs_class, outputs_coord):
        # this is used for the auxiliary loss
        return [
            {"pred_logits": a, "pred_boxes": b}
            for a, b in zip(outputs_class[:-1], outputs_coord[:-1])
        ]
    
    def forward(
    self,
    samples: NestedTensor,
    exemplars: List,
    labels,
    targets: List = None,
    cropped=False,
    orig_img=None,
    crop_width=0,
    crop_height=0,
    **kw,
    ):
        """
        Memory-efficient forward method with scale-progressive patch processing
        """
        # Clear CUDA cache at the beginning for a clean slate
        torch.cuda.empty_cache()
        
        # Initialize exemplar_tokens to None
        exemplar_tokens = None

        # Process text encodings
        if targets is None:
            captions = kw["captions"]
        else:
            captions = [t["caption"] for t in targets]

        # Process text separately to minimize peak memory usage
        tokenized, text_dict = self._process_text(captions, samples.tensors.device)

        # Check if transformer is using checkpointing
        is_using_checkpointing = False
        if hasattr(self.transformer, 'encoder') and hasattr(self.transformer.encoder, 'layers'):
            for layer in self.transformer.encoder.layers:
                if hasattr(layer, 'forward') and 'checkpoint' in str(layer.forward):
                    is_using_checkpointing = True
                    break
        
        # Determine if we need to force float32 based on checkpointing
        # Note: Checkpointing with mixed precision requires careful handling
        force_float32 = is_using_checkpointing
        
        # Process with patch-based approach based on configuration
        if self.use_patch_processing and not cropped:
            try:
                # Process with appropriate patch-based approach
                if self.use_scale_progressive:
                    # Scale-progressive approach processes one scale at a time
                    global_features, features, poss = self.patch_gd(samples, self.backbone)
                else:
                    # Original patch approach
                    global_features, features, poss = self.patch_gd(samples, self.backbone)
                    
                # Check if patch processing succeeded
                if features is None or poss is None:
                    print("Patch processing failed, falling back to standard processing")
                    # Fall back to standard processing
                    features, poss = self.backbone(samples)
                
                # Process exemplars after backbone processing
                if exemplars and len(exemplars) > 0 and exemplars[0].numel() > 0:
                    # Clear cache before exemplar processing
                    torch.cuda.empty_cache()
                    if self.use_scale_progressive:
                        exemplar_tokens = self.patch_gd.process_exemplars(features, exemplars)
                    else:
                        exemplar_tokens = self._process_exemplars_standard(features, exemplars)
            except Exception as e:
                print(f"Error in patch processing: {str(e)}, falling back to standard processing")
                # Fall back to standard processing
                features, poss = self.backbone(samples)
                
                # Process exemplars after backbone processing
                if exemplars and len(exemplars) > 0 and exemplars[0].numel() > 0:
                    exemplar_tokens = self._process_exemplars_standard(features, exemplars)
        elif cropped:
            # Handle cropped case
            features, poss = self.backbone(samples)
            
            # Process exemplars for cropped case
            if exemplars and len(exemplars) > 0 and exemplars[0].numel() > 0:
                exemplar_tokens = self._process_cropped_exemplars(
                    features, exemplars, samples, orig_img, crop_width, crop_height
                )
        else:
            # Standard processing
            features, poss = self.backbone(samples)
            
            # Process exemplars
            if exemplars and len(exemplars) > 0 and exemplars[0].numel() > 0:
                exemplar_tokens = self._process_exemplars_standard(features, exemplars)

        # Add exemplar tokens to text if available
        if exemplar_tokens is not None:
            text_dict = self.add_exemplar_tokens(
                tokenized, text_dict, exemplar_tokens, labels
            )
        
        # Clear CUDA cache before transformer processing
        torch.cuda.empty_cache()
        
        # Process features through input projections - memory efficient approach
        srcs = []
        masks = []
        for l, feat in enumerate(features):
            src, mask = feat.decompose()
            # Process one at a time to minimize peak memory
            src_proj = self.input_proj[l](src)
            
            # Convert to float32 if needed for checkpoint compatibility
            if force_float32:
                src_proj = src_proj.float()
                
            srcs.append(src_proj)
            masks.append(mask)
            # Clear temporary tensors
            del src
            torch.cuda.empty_cache()
        
        # Handle additional feature levels if needed
        if self.num_feature_levels > len(srcs):
            _len_srcs = len(srcs)
            for l in range(_len_srcs, self.num_feature_levels):
                if l == _len_srcs:
                    src = self.input_proj[l](features[-1].tensors)
                else:
                    src = self.input_proj[l](srcs[-1])
                    
                # Convert to float32 if needed
                if force_float32:
                    src = src.float()
                    
                m = samples.mask
                mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(
                    torch.bool
                )[0]
                pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                srcs.append(src)
                masks.append(mask)
                poss.append(pos_l)
                # Clear intermediates
                torch.cuda.empty_cache()
        
        # Ensure consistent data types for the transformer:
        # Force float32 if checkpointing is used
        if force_float32:
            # Make sure all position encodings have same dtype as src
            for i in range(len(poss)):
                if poss[i] is not None:
                    poss[i] = poss[i].float()
                    
            # Make sure text features also use float32
            for key in text_dict:
                if torch.is_tensor(text_dict[key]):
                    text_dict[key] = text_dict[key].float()

        # Pass to transformer
        input_query_bbox = input_query_label = attn_mask = dn_meta = None
        hs, reference, hs_enc, ref_enc, init_box_proposal = self.transformer(
            srcs, masks, input_query_bbox, poss, input_query_label, attn_mask, text_dict
        )

        # deformable-detr-like anchor update - memory efficient implementation
        outputs_coord_list = []
        for dec_lid, (layer_ref_sig, layer_bbox_embed, layer_hs) in enumerate(
            zip(reference[:-1], self.bbox_embed, hs)
        ):
            with torch.cuda.amp.autocast(enabled=True):
                layer_delta_unsig = layer_bbox_embed(layer_hs)
                layer_outputs_unsig = layer_delta_unsig + inverse_sigmoid(layer_ref_sig)
                layer_outputs_unsig = layer_outputs_unsig.sigmoid()
            outputs_coord_list.append(layer_outputs_unsig)
            torch.cuda.empty_cache()
            
        outputs_coord_list = torch.stack(outputs_coord_list)

        # Generate class outputs with memory efficiency
        outputs_class = []
        for layer_cls_embed, layer_hs in zip(self.class_embed, hs):
            with torch.cuda.amp.autocast(enabled=True):
                cls_output = layer_cls_embed(layer_hs, text_dict)
            outputs_class.append(cls_output)
            torch.cuda.empty_cache()
            
        outputs_class = torch.stack(outputs_class)

        # Prepare final output
        out = {"pred_logits": outputs_class[-1], "pred_boxes": outputs_coord_list[-1]}

        # Used to calculate losses
        bs, len_td = text_dict["text_token_mask"].shape
        out["text_mask"] = torch.zeros(bs, self.max_text_len, dtype=torch.bool, device=samples.tensors.device)
        for b in range(bs):
            for j in range(min(len_td, self.max_text_len)):
                if text_dict["text_token_mask"][b][j] == True:
                    out["text_mask"][b][j] = True

        # for intermediate outputs
        if self.aux_loss:
            out["aux_outputs"] = self._set_aux_loss(outputs_class, outputs_coord_list)
        out["token"] = tokenized
        
        # for encoder output
        if hs_enc is not None:
            # prepare intermediate outputs
            interm_coord = ref_enc[-1]
            interm_class = self.transformer.enc_out_class_embed(hs_enc[-1], text_dict)
            out["interm_outputs"] = {
                "pred_logits": interm_class,
                "pred_boxes": interm_coord,
            }
            out["interm_outputs_for_matching_pre"] = {
                "pred_logits": interm_class,
                "pred_boxes": init_box_proposal,
            }
        
        # Final cleanup
        torch.cuda.empty_cache()

        return out
        
    def _set_aux_loss(self, outputs_class, outputs_coord):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [
            {"pred_logits": a, "pred_boxes": b}
            for a, b in zip(outputs_class[:-1], outputs_coord[:-1])
        ]

class SetCriterion(nn.Module):
    def __init__(self, matcher, weight_dict, focal_alpha,focal_gamma, losses):
        """ Create the criterion.
        Parameters:
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            losses: list of all the losses to be applied. See get_loss for list of available losses.
            focal_alpha: alpha in Focal Loss
        """
        super().__init__()
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.focal_alpha = focal_alpha
        self.focal_gamma= focal_gamma

    @torch.no_grad()
    def loss_cardinality(self, outputs, targets, indices, num_boxes):
        """ Compute the cardinality error, ie the absolute error in the number of predicted non-empty boxes
        This is not really a loss, it is intended for logging purposes only. It doesn't propagate gradients
        """

        pred_logits = outputs['pred_logits']
        device = pred_logits.device
        tgt_lengths = torch.as_tensor([len(v["labels"]) for v in targets], device=device)
        # Count the number of predictions that are NOT "no-object" (which is the last class)
        card_pred = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())
        losses = {'cardinality_error': card_err}
        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
           targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
           The target boxes are expected in format (center_x, center_y, w, h), normalized by the image size.
        """
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        loss_bbox = F.l1_loss(src_boxes[:, :2], target_boxes[:, :2], reduction='none')

        losses = {}
        losses['loss_bbox'] = loss_bbox.sum() / num_boxes

        loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(
            box_ops.box_cxcywh_to_xyxy(src_boxes),
            box_ops.box_cxcywh_to_xyxy(target_boxes)))
        losses['loss_giou'] = loss_giou.sum() / num_boxes

        # calculate the x,y and h,w loss
        with torch.no_grad():
            losses['loss_xy'] = loss_bbox[..., :2].sum() / num_boxes
            losses['loss_hw'] = loss_bbox[..., 2:].sum() / num_boxes


        return losses


    def token_sigmoid_binary_focal_loss(self, outputs, targets, indices, num_boxes):
        pred_logits=outputs['pred_logits']
        new_targets=outputs['one_hot'].to(pred_logits.device)
        text_mask=outputs['text_mask']

        assert (new_targets.dim() == 3)
        assert (pred_logits.dim() == 3)  # batch x from x to
        
        bs, n, _ = pred_logits.shape
        alpha=self.focal_alpha
        gamma=self.focal_gamma
        if text_mask is not None:
            # ODVG: each sample has different mask 
            text_mask = text_mask.repeat(1, pred_logits.size(1)).view(outputs['text_mask'].shape[0],-1,outputs['text_mask'].shape[1])
            pred_logits = torch.masked_select(pred_logits, text_mask)
            new_targets = torch.masked_select(new_targets, text_mask)

        new_targets=new_targets.float()
        p = torch.sigmoid(pred_logits)
        ce_loss = F.binary_cross_entropy_with_logits(pred_logits, new_targets, reduction="none")
        p_t = p * new_targets + (1 - p) * (1 - new_targets)
        loss = ce_loss * ((1 - p_t) ** gamma)

        if alpha >= 0:
            alpha_t = alpha * new_targets + (1 - alpha) * (1 - new_targets)
            loss = alpha_t * loss

        total_num_pos=0
        for batch_indices in indices:
            total_num_pos += len(batch_indices[0])
        num_pos_avg_per_gpu = max(total_num_pos , 1.0)
        loss=loss.sum()/num_pos_avg_per_gpu
        
        losses = {'loss_ce': loss}
        return losses


    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.token_sigmoid_binary_focal_loss,
            'cardinality': self.loss_cardinality,
            'boxes': self.loss_boxes,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets, cat_list, caption, return_indices=False):
        """ This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
            
             return_indices: used for vis. if True, the layer0-5 indices will be returned as well.
        """
        device=next(iter(outputs.values())).device
        one_hot = torch.zeros(outputs['pred_logits'].size(),dtype=torch.int64) # torch.Size([bs, 900, 256])
        token = outputs['token'] 
        
        label_map_list = []
        indices = []
        for j in range(len(cat_list)): # bs
            label_map=[]
            for i in range(len(cat_list[j])):
                label_id=torch.tensor([i])
                per_label = create_positive_map_exemplar(token['input_ids'][j], label_id, [101, 102, 1012, 1029])
                label_map.append(per_label)
            label_map=torch.stack(label_map,dim=0).squeeze(1)
            
            label_map_list.append(label_map)
        for j in range(len(cat_list)): # bs
            for_match = {
                "pred_logits" : outputs['pred_logits'][j].unsqueeze(0),
                "pred_boxes" : outputs['pred_boxes'][j].unsqueeze(0)
            }
            
            inds = self.matcher(for_match, [targets[j]], label_map_list[j])
            indices.extend(inds)
        # indices : A list of size batch_size, containing tuples of (index_i, index_j) where:
        # - index_i is the indices of the selected predictions (in order)
        # - index_j is the indices of the corresponding selected targets (in order)

        # import pdb; pdb.set_trace()
        tgt_ids = [v["labels"].cpu() for v in targets]
        # len(tgt_ids) == bs
        for i in range(len(indices)):
            tgt_ids[i]=tgt_ids[i][indices[i][1]]
            one_hot[i,indices[i][0]] = label_map_list[i][tgt_ids[i]].to(torch.long)
        outputs['one_hot'] = one_hot
        if return_indices:
            indices0_copy = indices
            indices_list = []

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_boxes_list = [len(t["labels"]) for t in targets]
        num_boxes = sum(num_boxes_list)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes))

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            for idx, aux_outputs in enumerate(outputs['aux_outputs']):
                indices = []
                for j in range(len(cat_list)): # bs
                    aux_output_single = {
                        'pred_logits' : aux_outputs['pred_logits'][j].unsqueeze(0),
                        'pred_boxes': aux_outputs['pred_boxes'][j].unsqueeze(0)
                    }
                    inds = self.matcher(aux_output_single, [targets[j]], label_map_list[j])
                    indices.extend(inds)
                one_hot_aux = torch.zeros(outputs['pred_logits'].size(),dtype=torch.int64)
                tgt_ids = [v["labels"].cpu() for v in targets]
                for i in range(len(indices)):
                    tgt_ids[i]=tgt_ids[i][indices[i][1]]
                    one_hot_aux[i,indices[i][0]] = label_map_list[i][tgt_ids[i]].to(torch.long)
                aux_outputs['one_hot'] = one_hot_aux
                aux_outputs['text_mask'] = outputs['text_mask']
                if return_indices:
                    indices_list.append(indices)
                for loss in self.losses:
                    kwargs = {}
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes, **kwargs)                
                    l_dict = {k + f'_{idx}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

        # interm_outputs loss
        if 'interm_outputs' in outputs:
            interm_outputs = outputs['interm_outputs']
            indices = []
            for j in range(len(cat_list)): # bs
                interm_output_single = {
                    'pred_logits' : interm_outputs['pred_logits'][j].unsqueeze(0),
                    'pred_boxes': interm_outputs['pred_boxes'][j].unsqueeze(0)
                }
                inds = self.matcher(interm_output_single, [targets[j]], label_map_list[j])
                indices.extend(inds)
            one_hot_aux = torch.zeros(outputs['pred_logits'].size(),dtype=torch.int64)
            tgt_ids = [v["labels"].cpu() for v in targets]
            for i in range(len(indices)):
                tgt_ids[i]=tgt_ids[i][indices[i][1]]
                one_hot_aux[i,indices[i][0]] = label_map_list[i][tgt_ids[i]].to(torch.long)
            interm_outputs['one_hot'] = one_hot_aux
            interm_outputs['text_mask'] = outputs['text_mask']
            if return_indices:
                indices_list.append(indices)
            for loss in self.losses:
                kwargs = {}
                l_dict = self.get_loss(loss, interm_outputs, targets, indices, num_boxes, **kwargs)
                l_dict = {k + f'_interm': v for k, v in l_dict.items()}
                losses.update(l_dict)

        if return_indices:
            indices_list.append(indices0_copy)
            return losses, indices_list


        return losses


class PostProcess(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""
    def __init__(self, num_select=100,text_encoder_type='text_encoder_type', nms_iou_threshold=-1,use_coco_eval=False,args=None) -> None:
        super().__init__()
        self.num_select = num_select
        self.tokenizer = get_tokenlizer.get_tokenlizer(text_encoder_type)
        if args.use_coco_eval:
            from pycocotools.coco import COCO
            coco = COCO(args.coco_val_path)
            category_dict = coco.loadCats(coco.getCatIds())
            cat_list = [item['name'] for item in category_dict]
        else:
            cat_list=args.label_list
        caption = " . ".join(cat_list) + ' .'
        tokenized = self.tokenizer(caption, padding="longest", return_tensors="pt")
        label_list = torch.arange(len(cat_list))
        pos_map=create_positive_map(tokenized,label_list,cat_list,caption)
        # build a mapping from label_id to pos_map
        if args.use_coco_eval:
            id_map = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8, 8: 9, 9: 10, 10: 11, 11: 13, 12: 14, 13: 15, 14: 16, 15: 17, 16: 18, 17: 19, 18: 20, 19: 21, 20: 22, 21: 23, 22: 24, 23: 25, 24: 27, 25: 28, 26: 31, 27: 32, 28: 33, 29: 34, 30: 35, 31: 36, 32: 37, 33: 38, 34: 39, 35: 40, 36: 41, 37: 42, 38: 43, 39: 44, 40: 46,
                    41: 47, 42: 48, 43: 49, 44: 50, 45: 51, 46: 52, 47: 53, 48: 54, 49: 55, 50: 56, 51: 57, 52: 58, 53: 59, 54: 60, 55: 61, 56: 62, 57: 63, 58: 64, 59: 65, 60: 67, 61: 70, 62: 72, 63: 73, 64: 74, 65: 75, 66: 76, 67: 77, 68: 78, 69: 79, 70: 80, 71: 81, 72: 82, 73: 84, 74: 85, 75: 86, 76: 87, 77: 88, 78: 89, 79: 90}
            new_pos_map = torch.zeros((91, 256))
            for k, v in id_map.items():
                new_pos_map[v] = pos_map[k]
            pos_map=new_pos_map


        self.nms_iou_threshold=nms_iou_threshold
        self.positive_map = pos_map

    @torch.no_grad()
    def forward(self, outputs, target_sizes, not_to_xyxy=False, test=False):
        """ Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size x 2] containing the size of each images of the batch
                          For evaluation, this must be the original image size (before any data augmentation)
                          For visualization, this should be the image size after data augment, but before padding
        """
        num_select = self.num_select
        out_logits, out_bbox = outputs['pred_logits'], outputs['pred_boxes']


        prob_to_token = out_logits.sigmoid()
        pos_maps = self.positive_map.to(prob_to_token.device)
        for label_ind in range(len(pos_maps)):
            if pos_maps[label_ind].sum() != 0:
                pos_maps[label_ind]=pos_maps[label_ind]/pos_maps[label_ind].sum()

        prob_to_label = prob_to_token @ pos_maps.T

        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

        prob = prob_to_label
        topk_values, topk_indexes = torch.topk(prob.view(prob.shape[0], -1), num_select, dim=1)
        scores = topk_values
        topk_boxes = torch.div(topk_indexes, prob.shape[2], rounding_mode='trunc')
        labels = topk_indexes % prob.shape[2]
        if not_to_xyxy:
            boxes = out_bbox
        else:
            boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)

        # if test:
        #     assert not not_to_xyxy
        #     boxes[:,:,2:] = boxes[:,:,2:] - boxes[:,:,:2]
        boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1,1,4))
        
        # and from relative [0, 1] to absolute [0, height] coordinates
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]

        if self.nms_iou_threshold > 0:
            item_indices = [nms(b, s, iou_threshold=self.nms_iou_threshold) for b,s in zip(boxes, scores)]

            results = [{'scores': s[i], 'labels': l[i], 'boxes': b[i]} for s, l, b, i in zip(scores, labels, boxes, item_indices)]
        else:
            results = [{'scores': s, 'labels': l, 'boxes': b} for s, l, b in zip(scores, labels, boxes)]
        results = [{'scores': s, 'labels': l, 'boxes': b} for s, l, b in zip(scores, labels, boxes)]
        return results


@MODULE_BUILD_FUNCS.registe_with_name(module_name="groundingdino")
def build_groundingdino(args):
    device = torch.device(args.device)
    backbone = build_backbone(args)
    transformer = build_transformer(args)

    dn_labelbook_size = args.dn_labelbook_size
    dec_pred_bbox_embed_share = args.dec_pred_bbox_embed_share
    sub_sentence_present = args.sub_sentence_present

    model = GroundingDINO(
        backbone,
        transformer,
        num_queries=args.num_queries,
        aux_loss=args.aux_loss,
        iter_update=True,
        query_dim=4,
        num_feature_levels=args.num_feature_levels,
        nheads=args.nheads,
        dec_pred_bbox_embed_share=dec_pred_bbox_embed_share,
        two_stage_type=args.two_stage_type,
        two_stage_bbox_embed_share=args.two_stage_bbox_embed_share,
        two_stage_class_embed_share=args.two_stage_class_embed_share,
        num_patterns=args.num_patterns,
        dn_number=0,
        dn_box_noise_scale=args.dn_box_noise_scale,
        dn_label_noise_ratio=args.dn_label_noise_ratio,
        dn_labelbook_size=dn_labelbook_size,
        text_encoder_type=args.text_encoder_type,
        sub_sentence_present=sub_sentence_present,
        max_text_len=args.max_text_len,
    )



    matcher = build_matcher(args)

    # prepare weight dict
    weight_dict = {'loss_ce': args.cls_loss_coef, 'loss_bbox': args.bbox_loss_coef}
    weight_dict['loss_giou'] = args.giou_loss_coef
    clean_weight_dict_wo_dn = copy.deepcopy(weight_dict)

    

    clean_weight_dict = copy.deepcopy(weight_dict)

    # TODO this is a hack
    if args.aux_loss:
        aux_weight_dict = {}
        for i in range(args.dec_layers - 1):
            aux_weight_dict.update({k + f'_{i}': v for k, v in clean_weight_dict.items()})
        weight_dict.update(aux_weight_dict)

    if args.two_stage_type != 'no':
        interm_weight_dict = {}
        try:
            no_interm_box_loss = args.no_interm_box_loss
        except:
            no_interm_box_loss = False
        _coeff_weight_dict = {
            'loss_ce': 1.0,
            'loss_bbox': 1.0 if not no_interm_box_loss else 0.0,
            'loss_giou': 1.0 if not no_interm_box_loss else 0.0,
        }
        try:
            interm_loss_coef = args.interm_loss_coef
        except:
            interm_loss_coef = 1.0
        interm_weight_dict.update({k + f'_interm': v * interm_loss_coef * _coeff_weight_dict[k] for k, v in clean_weight_dict_wo_dn.items()})
        weight_dict.update(interm_weight_dict)

    # losses = ['labels', 'boxes', 'cardinality']
    losses = ['labels', 'boxes']

    criterion = SetCriterion(matcher=matcher, weight_dict=weight_dict,
                             focal_alpha=args.focal_alpha, focal_gamma=args.focal_gamma,losses=losses
                             )
    criterion.to(device)
    postprocessors = {'bbox': PostProcess(num_select=args.num_select  , text_encoder_type=args.text_encoder_type,nms_iou_threshold=args.nms_iou_threshold,args=args)}

    return model, criterion, postprocessors

def create_positive_map(tokenized, tokens_positive,cat_list,caption):
    """construct a map such that positive_map[i,j] = True iff box i is associated to token j"""
    positive_map = torch.zeros((len(tokens_positive), 256), dtype=torch.float)

    for j,label in enumerate(tokens_positive):

        start_ind = caption.find(cat_list[label])
        end_ind = start_ind + len(cat_list[label]) - 1
        beg_pos = tokenized.char_to_token(start_ind)
        try:
            end_pos = tokenized.char_to_token(end_ind)
        except:
            end_pos = None
        if end_pos is None:
            try:
                end_pos = tokenized.char_to_token(end_ind - 1)
                if end_pos is None:
                    end_pos = tokenized.char_to_token(end_ind - 2)
            except:
                end_pos = None
        # except Exception as e:
        #     print("beg:", beg, "end:", end)
        #     print("token_positive:", tokens_positive)
        #     # print("beg_pos:", beg_pos, "end_pos:", end_pos)
        #     raise e
        # if beg_pos is None:
        #     try:
        #         beg_pos = tokenized.char_to_token(beg + 1)
        #         if beg_pos is None:
        #             beg_pos = tokenized.char_to_token(beg + 2)
        #     except:
        #         beg_pos = None
        # if end_pos is None:
        #     try:
        #         end_pos = tokenized.char_to_token(end - 2)
        #         if end_pos is None:
        #             end_pos = tokenized.char_to_token(end - 3)
        #     except:
        #         end_pos = None
        if beg_pos is None or end_pos is None:
            continue
        if beg_pos < 0 or end_pos < 0:
            continue
        if beg_pos > end_pos:
            continue
        # assert beg_pos is not None and end_pos is not None
        positive_map[j,beg_pos: end_pos + 1].fill_(1)
    return positive_map 


def create_positive_map_exemplar(input_ids, label, special_tokens):
    tokens_positive = torch.zeros(256, dtype=torch.float)
    count = -1
    for token_ind in range(len(input_ids)):
        input_id = input_ids[token_ind]
        if (input_id not in special_tokens) and (token_ind == 0 or (input_ids[token_ind - 1] in special_tokens)):
            count += 1
        if count == label:
            ind_to_insert_ones = token_ind
            
            while input_ids[ind_to_insert_ones] not in special_tokens:
                tokens_positive[ind_to_insert_ones] = 1
                ind_to_insert_ones += 1
            break
    return tokens_positive