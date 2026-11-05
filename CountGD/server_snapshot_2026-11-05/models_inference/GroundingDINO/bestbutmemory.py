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
    A lightweight CNN for patch feature processing
    with an expand-contract architecture for better global feature extraction
    """
    def __init__(self, feature_dim):
        super().__init__()
        
        # Dimensions for expansion-contraction
        expanded_dim = feature_dim * 2
        
        # Spatial processing with expand-contract pattern
        self.expand_contract = nn.Sequential(
            # Expand path
            nn.Conv2d(feature_dim, expanded_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(expanded_dim),
            nn.ReLU(inplace=True),
            
            # Process at higher dimensionality
            nn.Conv2d(expanded_dim, expanded_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(expanded_dim),
            nn.ReLU(inplace=True),
            
            # Contract path
            nn.Conv2d(expanded_dim, feature_dim, kernel_size=1),
            nn.BatchNorm2d(feature_dim)
        )
        
        # Non-local attention for global context
        self.global_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(feature_dim, feature_dim // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_dim // 4, feature_dim, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Final pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
    def forward(self, Z):
        # Apply expand-contract path with residual connection
        Z_processed = self.expand_contract(Z)
        Z = Z + Z_processed
        
        # Apply global attention
        attention = self.global_attention(Z)
        Z = Z * attention
        
        # Global pooling to get feature vector
        features = self.global_pool(Z).squeeze(-1).squeeze(-1)
        
        return features


class PatchGDModule(nn.Module):
    """
    Memory-efficient PatchGD Module that processes images in batches of 3 patches
    """
    def __init__(self, hidden_dim, backbone_channels=None, patch_size=200, batch_size=3, num_queries=300):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.patch_size = patch_size  # Patch size (e.g., 200x200)
        self.batch_size = batch_size  # Number of patches to process together (default=3)
        self.num_queries = num_queries
        
        # Project backbone features to the hidden dimension
        if isinstance(backbone_channels, list):
            deep_channel = backbone_channels[-1]
            self.feat_proj = nn.Linear(deep_channel, hidden_dim)
        elif backbone_channels is not None:
            self.feat_proj = nn.Linear(backbone_channels, hidden_dim)
        else:
            self.feat_proj = nn.Identity()
            
        # Lightweight CNN for feature aggregation
        self.light_cnn = LightCNN(hidden_dim)
        
        # Feature map projection for exemplar extraction
        self.feature_map_proj = nn.Conv2d(256 + 512 + 1024, hidden_dim, kernel_size=1)
        
    def forward(self, samples, backbone):
        """
        Process image in batches of 3 patches with minimal memory usage
        """
        try:
            B, C, H, W = samples.tensors.shape
            device = samples.tensors.device
            
            # Print setup information
            print(f"Processing image of size {H}×{W} with {self.patch_size}×{self.patch_size} patches in batches of {self.batch_size}")
            
            # Calculate grid dimensions
            h_patches = (H + self.patch_size - 1) // self.patch_size
            w_patches = (W + self.patch_size - 1) // self.patch_size
            total_patches = h_patches * w_patches
            print(f"Image divided into {h_patches}×{w_patches} = {total_patches} patches")
            
            # First, run a tiny patch through the backbone to understand structure
            # Use a very small patch to minimize memory
            tiny_h = min(32, H)
            tiny_w = min(32, W)
            tiny_patch = samples.tensors[:1, :, :tiny_h, :tiny_w]
            tiny_mask = samples.mask[:1, :tiny_h, :tiny_w]
            tiny_nested = NestedTensor(tiny_patch, tiny_mask)
            
            # Initialize variables outside try block
            num_levels = 0
            backbone_structure = None
            channel_dims = []
            position_dims = []
            output_shapes = []
            
            # Analyze backbone structure with tiny patch
            try:
                with torch.no_grad():
                    tiny_feats, tiny_poss = backbone(tiny_nested)
                    
                    # Handle different backbone types
                    if isinstance(tiny_feats, dict):
                        num_levels = len(tiny_feats)
                        backbone_structure = "dict"
                        tiny_feats = [tiny_feats[i] for i in sorted(tiny_feats.keys())]
                    else:
                        num_levels = len(tiny_feats)
                        backbone_structure = "list"
                    
                    # Extract feature dimensions for each level
                    for level, feat in enumerate(tiny_feats):
                        feat_tensor, _ = feat.decompose()
                        if feat_tensor.dim() == 3:  # [C, H, W]
                            channel_dims.append(feat_tensor.shape[0])
                        else:  # [B, C, H, W]
                            channel_dims.append(feat_tensor.shape[1])
                        
                        # Record position dimensions too
                        if tiny_poss[level] is not None:
                            pos = tiny_poss[level]
                            if pos.dim() == 3:  # [C, H, W]
                                position_dims.append(pos.shape[0])
                            else:  # [B, C, H, W]
                                position_dims.append(pos.shape[1])
                        else:
                            position_dims.append(channel_dims[-1])
                        
                        # Calculate output shapes for full image
                        c = channel_dims[-1]
                        shrink_factor = tiny_h / feat_tensor.shape[-2]  # How much backbone shrinks input
                        output_h = max(1, int(H / shrink_factor))
                        output_w = max(1, int(W / shrink_factor))
                        output_shapes.append((c, output_h, output_w))
            
            except Exception as e:
                print(f"Error analyzing backbone: {str(e)}")
                return None, None, None
            
            finally:
                # Aggressive cleanup
                del tiny_feats, tiny_poss, tiny_nested, tiny_patch, tiny_mask
                torch.cuda.empty_cache()
            
            # Initialize output data structures
            Z = torch.zeros(B, self.hidden_dim, h_patches, w_patches, device=device)
            
            # Create output feature maps and positions
            features = []
            positions = []
            
            for level in range(num_levels):
                if level < len(output_shapes):
                    c, h, w = output_shapes[level]
                    output_tensor = torch.zeros((B, c, h, w), device=device)
                    output_mask = torch.ones((B, h, w), dtype=torch.bool, device=device)
                    features.append(NestedTensor(output_tensor, output_mask))
                    
                    if level < len(position_dims):
                        pos_c = position_dims[level]
                        pos_tensor = torch.zeros((B, pos_c, h, w), device=device)
                        positions.append(pos_tensor)
                    else:
                        positions.append(None)
                else:
                    features.append(None)
                    positions.append(None)
            
            # Group patches by size to ensure same-sized patches are batched together
            patch_groups = {}
            
            # Generate all patch coordinates
            for b in range(B):
                for h_idx in range(h_patches):
                    for w_idx in range(w_patches):
                        # Calculate patch coordinates
                        h_start = h_idx * self.patch_size
                        w_start = w_idx * self.patch_size
                        h_end = min(H, (h_idx + 1) * self.patch_size)
                        w_end = min(W, (w_idx + 1) * self.patch_size)
                        
                        # Skip invalid patches
                        if h_end <= h_start or w_end <= w_start:
                            continue
                        
                        # Group by size
                        patch_height = h_end - h_start
                        patch_width = w_end - w_start
                        size_key = f"{patch_height}x{patch_width}"
                        
                        if size_key not in patch_groups:
                            patch_groups[size_key] = []
                            
                        patch_groups[size_key].append((b, h_idx, w_idx, h_start, h_end, w_start, w_end))
            
            # Process each size group separately to ensure batch consistency
            for size_key, coords in patch_groups.items():
                height, width = map(int, size_key.split('x'))
                print(f"Processing {len(coords)} patches of size {height}x{width}")
                
                # Process in batches of self.batch_size (default=3)
                for batch_start in range(0, len(coords), self.batch_size):
                    batch_end = min(batch_start + self.batch_size, len(coords))
                    batch_coords = coords[batch_start:batch_end]
                    
                    # Collect batch of patches
                    batch_patches = []
                    batch_masks = []
                    
                    for b, h_idx, w_idx, h_start, h_end, w_start, w_end in batch_coords:
                        # Extract patch
                        patch = samples.tensors[b:b+1, :, h_start:h_end, w_start:w_end]
                        mask = samples.mask[b:b+1, h_start:h_end, w_start:w_end]
                        
                        # Add to batch
                        batch_patches.append(patch)
                        batch_masks.append(mask)
                    
                    # Stack batch
                    stacked_patches = torch.cat(batch_patches, dim=0)
                    stacked_masks = torch.cat(batch_masks, dim=0)
                    
                    # Create NestedTensor for batch
                    batch_nested = NestedTensor(stacked_patches, stacked_masks)
                    
                    try:
                        # Process batch through backbone
                        with torch.no_grad():
                            batch_feats, batch_poss = backbone(batch_nested)
                            
                            # Convert to list if needed
                            if isinstance(batch_feats, dict):
                                batch_feats = [batch_feats[i] for i in sorted(batch_feats.keys())]
                            
                            # Process each patch in the batch
                            for patch_idx, (b, h_idx, w_idx, h_start, h_end, w_start, w_end) in enumerate(batch_coords):
                                # Extract global feature for grid Z
                                if len(batch_feats) > 0:
                                    last_feat = batch_feats[-1]
                                    last_tensor, _ = last_feat.decompose()
                                    
                                    # Handle batch dimension correctly
                                    if last_tensor.dim() == 4:  # [B, C, H, W]
                                        last_patch_tensor = last_tensor[patch_idx:patch_idx+1]
                                    else:  # [C, H, W]
                                        # Shouldn't happen with batched input, but handle just in case
                                        last_patch_tensor = last_tensor.unsqueeze(0)
                                    
                                    # Get global feature with pooling
                                    global_feat = F.adaptive_avg_pool2d(last_patch_tensor, 1).squeeze(-1).squeeze(-1)
                                    
                                    # Project if needed
                                    if hasattr(global_feat, 'shape') and len(global_feat.shape) > 0 and global_feat.shape[-1] != self.hidden_dim:
                                        global_feat = self.feat_proj(global_feat)
                                    
                                    # Store in Z grid
                                    Z[b, :, h_idx, w_idx] = global_feat
                                
                                # Process features for each level
                                for level, feat in enumerate(batch_feats):
                                    if level >= num_levels or level >= len(features) or features[level] is None:
                                        continue
                                    
                                    # Get feature tensor and mask
                                    feat_tensor, feat_mask = feat.decompose()
                                    
                                    # Ensure batch dimension
                                    if feat_tensor.dim() == 3:  # [C, H, W]
                                        feat_tensor = feat_tensor.unsqueeze(0)
                                    
                                    # Extract this patch's features
                                    if feat_tensor.dim() == 4 and feat_tensor.shape[0] > 1:
                                        patch_feat_tensor = feat_tensor[patch_idx:patch_idx+1]
                                    else:
                                        # Shouldn't happen with batched input, but handle just in case
                                        patch_feat_tensor = feat_tensor
                                    
                                    # Extract this patch's mask
                                    if feat_mask is not None:
                                        if feat_mask.dim() == 3 and feat_mask.shape[0] > 1:  # Batch of masks
                                            patch_feat_mask = feat_mask[patch_idx:patch_idx+1]
                                        else:
                                            patch_feat_mask = feat_mask
                                        
                                        # Ensure mask has correct dimensions
                                        if patch_feat_mask.dim() == 3 and patch_feat_mask.shape[0] == 1:
                                            patch_feat_mask = patch_feat_mask.squeeze(0)
                                    else:
                                        patch_feat_mask = None
                                    
                                    # Get expected output shape for this level
                                    if level < len(output_shapes):
                                        exp_c, exp_h, exp_w = output_shapes[level]
                                        
                                        # Calculate feature map coordinates
                                        feat_h_start = int(h_start * exp_h / H)
                                        feat_w_start = int(w_start * exp_w / W)
                                        feat_h_end = int(h_end * exp_h / H)
                                        feat_w_end = int(w_end * exp_w / W)
                                        
                                        # Skip invalid regions
                                        if feat_h_end <= feat_h_start or feat_w_end <= feat_w_start:
                                            continue
                                        
                                        # Ensure correct channel dimension
                                        if patch_feat_tensor.shape[1] != exp_c and level < len(channel_dims):
                                            new_feat = torch.zeros(
                                                (1, exp_c, patch_feat_tensor.shape[2], patch_feat_tensor.shape[3]),
                                                device=patch_feat_tensor.device
                                            )
                                            min_c = min(patch_feat_tensor.shape[1], exp_c)
                                            new_feat[0, :min_c] = patch_feat_tensor[0, :min_c]
                                            patch_feat_tensor = new_feat
                                        
                                        # Ensure feature has the right size for the output region
                                        feat_h = feat_h_end - feat_h_start
                                        feat_w = feat_w_end - feat_w_start
                                        
                                        if patch_feat_tensor.shape[2] != feat_h or patch_feat_tensor.shape[3] != feat_w:
                                            patch_feat_tensor = F.interpolate(
                                                patch_feat_tensor,
                                                size=(feat_h, feat_w),
                                                mode='bilinear',
                                                align_corners=True
                                            )
                                        
                                        # Also resize mask if it exists
                                        if patch_feat_mask is not None:
                                            if patch_feat_mask.dim() == 2:  # [H, W]
                                                patch_feat_mask = patch_feat_mask.unsqueeze(0)  # [1, H, W]
                                            
                                            if patch_feat_mask.shape[1:] != (feat_h, feat_w):
                                                patch_feat_mask = F.interpolate(
                                                    patch_feat_mask.unsqueeze(1).float(),  # [B, 1, H, W]
                                                    size=(feat_h, feat_w),
                                                    mode='nearest'
                                                ).squeeze(1).bool()  # [B, H, W]
                                            
                                            if patch_feat_mask.dim() > 2:
                                                patch_feat_mask = patch_feat_mask[0]  # Extract first item
                                        
                                        # Get output tensors
                                        output_tensor, output_mask = features[level].decompose()
                                        
                                        # Copy features to output
                                        output_tensor[b, :, feat_h_start:feat_h_end, feat_w_start:feat_w_end] = patch_feat_tensor[0]
                                        
                                        # Update mask
                                        if patch_feat_mask is not None:
                                            output_mask[b, feat_h_start:feat_h_end, feat_w_start:feat_w_end] = patch_feat_mask
                                        
                                        # Update feature
                                        features[level] = NestedTensor(output_tensor, output_mask)
                                        
                                        # Process position embedding if available
                                        if level < len(batch_poss) and batch_poss[level] is not None and positions[level] is not None:
                                            pos = batch_poss[level]
                                            
                                            # Extract this patch's position
                                            if isinstance(pos, torch.Tensor):
                                                if pos.dim() == 4 and pos.shape[0] > 1:  # [B, C, H, W]
                                                    patch_pos = pos[patch_idx:patch_idx+1]
                                                else:  # [C, H, W] or [1, C, H, W]
                                                    patch_pos = pos
                                            else:
                                                continue
                                            
                                            # Ensure batch dimension
                                            if patch_pos.dim() == 3:  # [C, H, W]
                                                patch_pos = patch_pos.unsqueeze(0)  # [1, C, H, W]
                                            
                                            # Ensure correct channel dimension
                                            if level < len(position_dims) and patch_pos.shape[1] != position_dims[level]:
                                                new_pos = torch.zeros(
                                                    (1, position_dims[level], patch_pos.shape[2], patch_pos.shape[3]),
                                                    device=patch_pos.device
                                                )
                                                min_c = min(patch_pos.shape[1], position_dims[level])
                                                new_pos[0, :min_c] = patch_pos[0, :min_c]
                                                patch_pos = new_pos
                                            
                                            # Resize if needed
                                            if patch_pos.shape[2] != feat_h or patch_pos.shape[3] != feat_w:
                                                patch_pos = F.interpolate(
                                                    patch_pos,
                                                    size=(feat_h, feat_w),
                                                    mode='bilinear',
                                                    align_corners=True
                                                )
                                            
                                            # Copy to output
                                            positions[level][b, :, feat_h_start:feat_h_end, feat_w_start:feat_w_end] = patch_pos[0]
                    
                    except Exception as e:
                        print(f"Error processing batch: {str(e)}")
                        import traceback
                        traceback.print_exc()
                    
                    finally:
                        # Aggressive memory cleanup
                        del stacked_patches, stacked_masks, batch_nested, batch_patches, batch_masks
                        if 'batch_feats' in locals():
                            del batch_feats
                        if 'batch_poss' in locals():
                            del batch_poss
                        if 'patch_feat_tensor' in locals():
                            del patch_feat_tensor
                        if 'patch_feat_mask' in locals():
                            del patch_feat_mask
                        if 'patch_pos' in locals():
                            del patch_pos
                        torch.cuda.empty_cache()
            
            # Process global grid to get global features
            global_features = self.light_cnn(Z)
            
            # Final debug info
            if features and features[-1] is not None:
                final_feature, _ = features[-1].decompose()
                _, _, final_h, final_w = final_feature.shape
                total_locations = final_h * final_w
                print(f"Final feature map size: {final_h}×{final_w} ({total_locations} locations)")
            
            return global_features, features, positions
        
        except Exception as e:
            print(f"Error in PatchGD processing: {str(e)}")
            import traceback
            traceback.print_exc()
            return None, None, None
    
    def combine_features(self, features):
        """Combines multi-level features for exemplar extraction"""
        if not features or len(features) == 0:
            return None
            
        try:
            # Get dimensions from first feature level
            tensors, _ = features[0].decompose()
            
            # Ensure batch dimension
            if tensors.dim() == 3:  # [C, H, W]
                tensors = tensors.unsqueeze(0)  # [1, C, H, W]
                
            bs, c, h, w = tensors.shape
            
            # Combine and align all feature levels
            feature_list = []
            for feat in features:
                if feat is None:
                    continue
                    
                feat_tensor, _ = feat.decompose()
                # Ensure batch dimension
                if feat_tensor.dim() == 3:  # [C, H, W]
                    feat_tensor = feat_tensor.unsqueeze(0)  # [1, C, H, W]
                    
                # Interpolate to match first level size
                if feat_tensor.shape[2] != h or feat_tensor.shape[3] != w:
                    feat_tensor = F.interpolate(
                        feat_tensor, size=(h, w), mode='bilinear', align_corners=True
                    )
                
                feature_list.append(feat_tensor)
            
            # Concatenate along channel dimension
            combined = torch.cat(feature_list, dim=1)
            
            # Apply projection to get correct dimension
            return self.feature_map_proj(combined)
            
        except Exception as e:
            print(f"Error combining features: {str(e)}")
            return None
    

class GroundingDINO(nn.Module):
    """
    GroundingDINO model with optional patch-based processing for memory efficiency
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
        min_patch_size=32,
        max_grid_size=4
    ):
        super().__init__()
        self.num_queries = num_queries
        self.transformer = transformer
        self.hidden_dim = hidden_dim = transformer.d_model
        self.num_feature_levels = num_feature_levels
        self.nheads = nheads
        self.max_text_len = max_text_len
        self.sub_sentence_present = sub_sentence_present
        self.use_patch_processing = use_patch_processing  # Store the flag
        
        # Add patch processing module
        self.patch_gd = PatchGDModule(
        hidden_dim=hidden_dim, 
        backbone_channels=backbone.num_channels,
        patch_size=200,  # Fixed 200x200 patches
        batch_size=3,    # Process 3 patches at a time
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

    def process_exemplars(self, features, exemplars):
        """Extract exemplar tokens from features with correct dimensionality"""
        # First, make sure exemplars is valid
        bs = len(exemplars) if exemplars else 0
        num_exemplars = exemplars[0].shape[0] if exemplars and len(exemplars) > 0 and exemplars[0].numel() > 0 else 0
        
        if num_exemplars == 0:
            return None
        
        # Combine multi-level features and apply feature projection
        combined_features = self.patch_gd.combine_features(features)
        if combined_features is None:
            return None
            
        # Extract exemplar tokens using the correctly projected features
        if num_exemplars > 0:
            exemplar_tokens = roi_align(
                combined_features,
                boxes=exemplars,
                output_size=(1, 1),
                spatial_scale=(1 / 8),  # Scale factor for ROI coordinates
                aligned=True
            ).squeeze(-1).squeeze(-1).reshape(bs, num_exemplars, -1)
            
            return exemplar_tokens
        else:
            return None
        
    def process_cropped_exemplars(self, features, exemplars, samples, orig_img, crop_width, crop_height):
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
                vis_F.resize(
                    orig_img[:, start_y:end_y, start_x:end_x],
                    (h, w),
                    interpolation=InterpolationMode.BICUBIC,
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
        combined_features = self.patch_gd.combine_features(features_exemp)
        if combined_features is None:
            return None
            
        # Convert exemplar coordinates to tensor format
        new_exemplars = [
            torch.tensor(exemp).unsqueeze(0).to(samples.device) for exemp in new_exemplars
        ]

        # Extract exemplar tokens with ROI align
        exemplar_tokens = (
            roi_align(
                combined_features,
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
        """The forward expects a NestedTensor, which consists of:
        - samples.tensor: batched images, of shape [batch_size x 3 x H x W]
        - samples.mask: a binary mask of shape [batch_size x H x W], containing 1 on padded pixels
        """
        # Initialize exemplar_tokens to None to avoid 'referenced before assignment' error
        exemplar_tokens = None

        if targets is None:
            captions = kw["captions"]
        else:
            captions = [t["caption"] for t in targets]

        # encoder texts
        tokenized = self.tokenizer(captions, padding="longest", return_tensors="pt").to(
            samples.device
        )

        one_hot_token = tokenized

        (
            text_self_attention_masks,
            position_ids,
            cate_to_token_mask_list,
        ) = generate_masks_with_special_tokens_and_transfer_map(
            tokenized, self.specical_tokens, self.tokenizer
        )

        if text_self_attention_masks.shape[1] > self.max_text_len:
            text_self_attention_masks = text_self_attention_masks[
                :, : self.max_text_len, : self.max_text_len
            ]
            position_ids = position_ids[:, : self.max_text_len]
            tokenized["input_ids"] = tokenized["input_ids"][:, : self.max_text_len]
            tokenized["attention_mask"] = tokenized["attention_mask"][
                :, : self.max_text_len
            ]
            tokenized["token_type_ids"] = tokenized["token_type_ids"][
                :, : self.max_text_len
            ]

        # extract text embeddings
        if self.sub_sentence_present:
            tokenized_for_encoder = {
                k: v for k, v in tokenized.items() if k != "attention_mask"
            }
            tokenized_for_encoder["attention_mask"] = text_self_attention_masks
            tokenized_for_encoder["position_ids"] = position_ids
        else:
            tokenized_for_encoder = tokenized

        bert_output = self.bert(**tokenized_for_encoder)  # bs, 195, 768

        encoded_text = self.feat_map(
            bert_output["last_hidden_state"]
        )  # bs, 195, d_model
        text_token_mask = tokenized.attention_mask.bool()  # bs, 195

        if encoded_text.shape[1] > self.max_text_len:
            encoded_text = encoded_text[:, : self.max_text_len, :]
            text_token_mask = text_token_mask[:, : self.max_text_len]
            position_ids = position_ids[:, : self.max_text_len]
            text_self_attention_masks = text_self_attention_masks[
                :, : self.max_text_len, : self.max_text_len
            ]

        text_dict = {
            "encoded_text": encoded_text,  # bs, 195, d_model
            "text_token_mask": text_token_mask,  # bs, 195
            "position_ids": position_ids,  # bs, 195
            "text_self_attention_masks": text_self_attention_masks,  # bs, 195,195
        }

        if isinstance(samples, (list, torch.Tensor)):
            samples = nested_tensor_from_tensor_list(samples)

        # Process with patch-based approach or standard approach
        if self.use_patch_processing and not cropped:
            try:
                # Process with patch-based approach
                global_features, features, poss = self.patch_gd(samples, self.backbone)
                
                # Check if patch processing succeeded
                if features is None or poss is None:
                    print("Patch processing failed, falling back to standard processing")
                    # Fall back to standard processing
                    features, poss = self.backbone(samples)
                    
                    # Process exemplars after backbone processing
                    if exemplars and len(exemplars) > 0 and exemplars[0].numel() > 0:
                        exemplar_tokens = self.process_exemplars(features, exemplars)
                else:
                    # Process exemplars with patched features
                    if exemplars and len(exemplars) > 0 and exemplars[0].numel() > 0:
                        exemplar_tokens = self.process_exemplars(features, exemplars)
            except Exception as e:
                print(f"Error in patch processing: {str(e)}, falling back to standard processing")
                # Fall back to standard processing
                features, poss = self.backbone(samples)
                
                # Process exemplars after backbone processing
                if exemplars and len(exemplars) > 0 and exemplars[0].numel() > 0:
                    exemplar_tokens = self.process_exemplars(features, exemplars)
        elif cropped:
            # Handle cropped case
            features, poss = self.backbone(samples)
            
            # Process exemplars for cropped case
            if exemplars and len(exemplars) > 0 and exemplars[0].numel() > 0:
                exemplar_tokens = self.process_cropped_exemplars(
                    features, exemplars, samples, orig_img, crop_width, crop_height
                )
        else:
            # Standard processing
            features, poss = self.backbone(samples)
            
            # Process exemplars
            if exemplars and len(exemplars) > 0 and exemplars[0].numel() > 0:
                exemplar_tokens = self.process_exemplars(features, exemplars)

        # Add exemplar tokens to text if available
        if exemplar_tokens is not None:
            text_dict = self.add_exemplar_tokens(
                tokenized, text_dict, exemplar_tokens, labels
            )
            
        # Process features through input projections
        srcs = []
        masks = []
        for l, feat in enumerate(features):
            src, mask = feat.decompose()
            srcs.append(self.input_proj[l](src))
            masks.append(mask)
            assert mask is not None
            
        # Handle additional feature levels if needed
        if self.num_feature_levels > len(srcs):
            _len_srcs = len(srcs)
            for l in range(_len_srcs, self.num_feature_levels):
                if l == _len_srcs:
                    src = self.input_proj[l](features[-1].tensors)
                else:
                    src = self.input_proj[l](srcs[-1])
                m = samples.mask
                mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(
                    torch.bool
                )[0]
                pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                srcs.append(src)
                masks.append(mask)
                poss.append(pos_l)

        # Pass to transformer
        input_query_bbox = input_query_label = attn_mask = dn_meta = None
        hs, reference, hs_enc, ref_enc, init_box_proposal = self.transformer(
            srcs, masks, input_query_bbox, poss, input_query_label, attn_mask, text_dict
        )

        # deformable-detr-like anchor update
        outputs_coord_list = []
        for dec_lid, (layer_ref_sig, layer_bbox_embed, layer_hs) in enumerate(
            zip(reference[:-1], self.bbox_embed, hs)
        ):
            layer_delta_unsig = layer_bbox_embed(layer_hs)
            layer_outputs_unsig = layer_delta_unsig + inverse_sigmoid(layer_ref_sig)
            layer_outputs_unsig = layer_outputs_unsig.sigmoid()
            outputs_coord_list.append(layer_outputs_unsig)
        outputs_coord_list = torch.stack(outputs_coord_list)

        outputs_class = torch.stack(
            [
                layer_cls_embed(layer_hs, text_dict)
                for layer_cls_embed, layer_hs in zip(self.class_embed, hs)
            ]
        )

        out = {"pred_logits": outputs_class[-1], "pred_boxes": outputs_coord_list[-1]}

        # Used to calculate losses
        bs, len_td = text_dict["text_token_mask"].shape
        out["text_mask"] = torch.zeros(bs, self.max_text_len, dtype=torch.bool, device=samples.device)
        for b in range(bs):
            for j in range(min(len_td, self.max_text_len)):
                if text_dict["text_token_mask"][b][j] == True:
                    out["text_mask"][b][j] = True

        # for intermediate outputs
        if self.aux_loss:
            out["aux_outputs"] = self._set_aux_loss(outputs_class, outputs_coord_list)
        out["token"] = one_hot_token
        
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