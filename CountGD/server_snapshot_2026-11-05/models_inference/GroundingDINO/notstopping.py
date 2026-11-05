import copy
import math
from typing import List, Dict, Tuple, Optional
from .memory_profiling import get_profiler
import torch
import gc
import math
import torch.nn.functional as F
from torch import nn
from torchvision.ops import roi_align

# Initialize profiler with optional log file
profiler = get_profiler(detailed=False, log_file="patchgd_memory_profile.csv")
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


class LightCNN(nn.Module):
    """
    Light CNN network for processing patch features
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(32, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1)
        )
        
    def forward(self, x):
        return self.conv(x)


class GroundingDINO(nn.Module):
    """
    GroundingDINO model with memory-efficient patch processing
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
        patch_size=400,  # Changed from 384 to 200
        patch_batch_size=3,  # Changed from 2 to 3
        patch_overlap=0.0,  # Changed from 0.2 to 0.0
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
        self.patch_size = patch_size
        self.patch_batch_size = patch_batch_size
        self.patch_overlap = patch_overlap
        
        # Feature scale processing networks - exactly 3 scales for CountGD/GroundingDINO
        self.scale_processors = nn.ModuleList([
            LightCNN(backbone.num_channels[0], backbone.num_channels[0]),
            LightCNN(backbone.num_channels[1], backbone.num_channels[1]),
            LightCNN(backbone.num_channels[2], backbone.num_channels[2])
        ])
        
        # Exemplar projection layer to ensure dimensions match the hidden dim
        self.exemplar_proj = nn.Linear(backbone.num_channels[2], hidden_dim)
        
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

        # Input projection layers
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
                        nn.Conv2d(
                            in_channels, hidden_dim, kernel_size=3, stride=2, padding=1
                        ),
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
        """Add exemplar tokens to text inputs"""
        input_ids = tokenized["input_ids"]
        
        device = input_ids.device
        new_input_ids = []
        encoded_text = text_dict["encoded_text"]
        new_encoded_text = []
        text_token_mask = text_dict["text_token_mask"]
        new_text_token_mask = []
        position_ids = text_dict["position_ids"]
        text_self_attention_masks = text_dict["text_self_attention_masks"]
        
        # Check dimensions and project if needed
        if exemplar_tokens.shape[-1] != encoded_text.shape[-1]:
            exemplar_tokens = self.exemplar_proj(exemplar_tokens)
        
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

    def _calculate_patch_grid(self, H, W):
        """Calculate patches with overlap"""
        # Calculate stride based on patch size and overlap
        stride = int(self.patch_size * (1 - self.patch_overlap))
        patch_coords = []
        
        # Print debug info to understand patch calculation
        print(f"Image size: {H}x{W}, Patch size: {self.patch_size}, Stride: {stride}")
        
        # Calculate patches in grid pattern
        for h_start in range(0, H, stride):
            for w_start in range(0, W, stride):
                h_end = min(H, h_start + self.patch_size)
                w_end = min(W, w_start + self.patch_size)
                
                # Skip patches smaller than 64x64
                if h_end - h_start < 64 or w_end - w_start < 64:
                    continue
                
                patch_coords.append((h_start, h_end, w_start, w_end))
                
        print(f"Created {len(patch_coords)} patches")
        return patch_coords

    def _process_single_scale(self, images, scale_idx):
        """Process a single scale through patches sequentially with memory profiling"""
        B, C, H, W = images.tensors.shape
        device = images.tensors.device
        
        profiler.checkpoint(f"Scale {scale_idx} - process_single_scale start")
        
        # Calculate patches for this scale
        profiler.checkpoint(f"Scale {scale_idx} - before patch calculation")
        patch_coords = self._calculate_patch_grid(H, W)
        profiler.checkpoint(f"Scale {scale_idx} - after patch calculation")
        
        print(f"Processing scale {scale_idx} with {len(patch_coords)} patches")
        
        # Determine expected channel dimensions for this scale
        channels = self.backbone.num_channels[scale_idx]
        
        # Use a small test patch to determine feature map size
        profiler.checkpoint(f"Scale {scale_idx} - before test patch")
        test_size = min(128, H, W)  # Use smaller test size to save memory
        center_h, center_w = H // 2, W // 2
        half_size = test_size // 2
        h_start = max(0, center_h - half_size)
        w_start = max(0, center_w - half_size)
        h_end = min(H, h_start + test_size)
        w_end = min(W, w_start + test_size)
        
        test_tensor = images.tensors[:1, :, h_start:h_end, w_start:w_end]
        test_mask = images.mask[:1, h_start:h_end, w_start:w_end]
        test_nested = NestedTensor(test_tensor, test_mask)
        
        with torch.no_grad():
            # Process test patch through backbone to get feature shape
            features, _ = self.backbone(test_nested)
            
            # Get feature dimensions for this scale
            if isinstance(features, dict):
                features = [features[i] for i in sorted(features.keys())]
            
            feat, _ = features[scale_idx].decompose()
            test_h, test_w = feat.shape[2], feat.shape[3]
            
            # Calculate scaling factors and full feature map size
            h_scale = (h_end - h_start) / test_h
            w_scale = (w_end - w_start) / test_w
            full_h = math.ceil(H / h_scale)
            full_w = math.ceil(W / w_scale)
            
            print(f"Scale {scale_idx} feature dimensions: {channels}x{full_h}x{full_w}")
        
        profiler.checkpoint(f"Scale {scale_idx} - after test patch")
        
        # Check if feature map will be large
        feature_size_mb = B * channels * full_h * full_w * 4 / (1024 * 1024)  # Size in MB for float32
        print(f"Estimated feature map size: {feature_size_mb:.2f} MB")
        
        # For very large feature maps, use striped processing
        use_striped_processing = feature_size_mb > 1000  # If over 1GB
        
        if use_striped_processing:
            profiler.checkpoint(f"Scale {scale_idx} - before striped processing")
            print(f"Using striped processing for large feature map")
            with profiler.profile_section(f"Scale {scale_idx} - striped processing"):
                result = self._process_striped(images, scale_idx, h_scale, w_scale, full_h, full_w, channels, patch_coords)
            profiler.checkpoint(f"Scale {scale_idx} - after striped processing")
            return result
        
        # Initialize Z - the full representation that maintains spatial info about patches
        # Use float16 for Z to save memory if possible
        use_fp16 = images.tensors.dtype == torch.float32 and feature_size_mb > 100
        Z_dtype = torch.float16 if use_fp16 else images.tensors.dtype
        
        profiler.checkpoint(f"Scale {scale_idx} - before Z tensor creation")
        print(f"Using dtype {Z_dtype} for feature map")
        
        Z = torch.zeros((B, channels, full_h, full_w), device=device, dtype=Z_dtype)
        Z_mask = torch.ones((B, full_h, full_w), dtype=torch.bool, device=device)
        Z_weights = torch.zeros((B, 1, full_h, full_w), device=device, dtype=Z_dtype)
        
        profiler.checkpoint(f"Scale {scale_idx} - after Z tensor creation")
        
        # Free test memory
        del test_tensor, test_mask, test_nested, features, feat
        import gc
        torch.cuda.empty_cache()
        
        # Process patches in batches of patch_batch_size to balance memory and speed
        profiler.checkpoint(f"Scale {scale_idx} - before patch batch loop")
        
        for batch_idx in range(0, len(patch_coords), self.patch_batch_size):
            batch_end = min(batch_idx + self.patch_batch_size, len(patch_coords))
            current_patches = patch_coords[batch_idx:batch_end]
            
            profiler.checkpoint(f"Scale {scale_idx} - batch {batch_idx//self.patch_batch_size + 1} start")
            print(f"Processing patch batch {batch_idx//self.patch_batch_size + 1}/{math.ceil(len(patch_coords)/self.patch_batch_size)}")
            
            for b in range(B):
                for h_start, h_end, w_start, w_end in current_patches:
                    # Extract single patch
                    patch_tensor = images.tensors[b:b+1, :, h_start:h_end, w_start:w_end]
                    patch_mask = images.mask[b:b+1, h_start:h_end, w_start:w_end]
                    patch_nested = NestedTensor(patch_tensor, patch_mask)
                    
                    # Process through backbone for this scale
                    with torch.no_grad():
                        # Get features from backbone
                        patch_features, _ = self.backbone(patch_nested)
                        
                        # Handle different feature return types
                        if isinstance(patch_features, dict):
                            patch_features = [patch_features[i] for i in sorted(patch_features.keys())]
                        
                        # Extract features for this scale
                        patch_feat, patch_mask = patch_features[scale_idx].decompose()
                        
                        # Calculate feature map coordinates
                        feat_h_start = int(h_start / h_scale)
                        feat_w_start = int(w_start / w_scale)
                        feat_h_end = min(full_h, math.ceil(h_end / h_scale))
                        feat_w_end = min(full_w, math.ceil(w_end / w_scale))
                        
                        if feat_h_end <= feat_h_start or feat_w_end <= feat_w_start:
                            # Skip if invalid region
                            del patch_nested, patch_tensor, patch_mask, patch_features, patch_feat
                            
                            torch.cuda.empty_cache()
                            continue
                        
                        # Convert to Z's dtype if needed
                        if patch_feat.dtype != Z.dtype:
                            patch_feat = patch_feat.to(Z.dtype)
                        
                        # Resize to match target region in Z
                        resized = F.interpolate(
                            patch_feat,
                            size=(feat_h_end - feat_h_start, feat_w_end - feat_w_start),
                            mode='bilinear',
                            align_corners=False
                        )
                        
                        # Create blending weights
                        y = torch.linspace(0, 1, feat_h_end - feat_h_start, device=device)
                        x = torch.linspace(0, 1, feat_w_end - feat_w_start, device=device)
                        y_weight = torch.min(y, 1-y) * 2  # Triangular weight
                        x_weight = torch.min(x, 1-x) * 2
                        weight_map = y_weight.view(-1, 1) * x_weight.view(1, -1)
                        weight_map = weight_map.view(1, 1, feat_h_end - feat_h_start, feat_w_end - feat_w_start).to(Z.dtype)
                        
                        # Add to Z with blending
                        Z[b:b+1, :, feat_h_start:feat_h_end, feat_w_start:feat_w_end] += resized * weight_map
                        Z_weights[b:b+1, :, feat_h_start:feat_h_end, feat_w_start:feat_w_end] += weight_map
                        
                        # Update mask if available
                        if patch_mask is not None:
                            # Resize mask if needed
                            curr_mask = F.interpolate(
                                patch_mask.float().unsqueeze(0),
                                size=(feat_h_end - feat_h_start, feat_w_end - feat_w_start),
                                mode='nearest'
                            ).squeeze(0).squeeze(0).bool()
                            
                            # Update mask with patch mask (AND operation)
                            Z_mask[b, feat_h_start:feat_h_end, feat_w_start:feat_w_end] &= curr_mask
                    
                    # Free memory immediately after processing each patch
                    del patch_nested, patch_tensor, patch_mask, patch_features, patch_feat
                    
                    torch.cuda.empty_cache()
            
            profiler.checkpoint(f"Scale {scale_idx} - batch {batch_idx//self.patch_batch_size + 1} end")
            
            # Free intermediate memory after each batch
            
            torch.cuda.empty_cache()
        
        profiler.checkpoint(f"Scale {scale_idx} - after patch batch loop")
        
        # Normalize Z by weights
        profiler.checkpoint(f"Scale {scale_idx} - before Z normalization")
        valid_mask = Z_weights > 0
        Z[valid_mask.expand_as(Z)] /= Z_weights.expand_as(Z)[valid_mask.expand_as(Z)]
        profiler.checkpoint(f"Scale {scale_idx} - after Z normalization")
        
        # Convert back to float32 if needed
        if Z.dtype != torch.float32:
            Z = Z.to(torch.float32)
        
        # Process Z through theta network (LightCNN)
        profiler.checkpoint(f"Scale {scale_idx} - before LightCNN")
        Z_processed = self.scale_processors[scale_idx](Z)
        profiler.checkpoint(f"Scale {scale_idx} - after LightCNN")
        
        # Project through input projection to get src
        profiler.checkpoint(f"Scale {scale_idx} - before input projection")
        src = self.input_proj[scale_idx](Z_processed)
        profiler.checkpoint(f"Scale {scale_idx} - after input projection")
        
        # Create nested tensor
        out_nested = NestedTensor(src, Z_mask)
        
        # Generate position embeddings
        profiler.checkpoint(f"Scale {scale_idx} - before position embedding")
        pos = self.backbone[1](out_nested).to(src.dtype)
        profiler.checkpoint(f"Scale {scale_idx} - after position embedding")
        
        # Clean up Z and Z_weights to save memory
        profiler.checkpoint(f"Scale {scale_idx} - before cleanup")
        del Z_weights, Z_processed
        
        torch.cuda.empty_cache()
        profiler.checkpoint(f"Scale {scale_idx} - after cleanup")
        
        # Return processed features
        # For scale 2, return both src and Z for possible level 3+ projections
        profiler.checkpoint(f"Scale {scale_idx} - process_single_scale end")
        profiler.tensor_sizes(threshold_mb=100)  # Show tensors > 100MB
        
        if scale_idx == 2:
            return src, Z_mask, pos, Z
        else:
            # For other scales, return only the src
            del Z
            
            torch.cuda.empty_cache()
            return src, Z_mask, pos, None
    
    def _process_striped(self, images, scale_idx, h_scale, w_scale, full_h, full_w, channels, patch_coords):
        """Process very large feature maps in horizontal stripes with memory profiling"""
        B, C, H, W = images.tensors.shape
        device = images.tensors.device
        import gc
        
        profiler.checkpoint(f"Scale {scale_idx} - striped processing start")
        
        # Determine number of stripes (default to 4 horizontal stripes)
        num_stripes = 4
        stripe_height = math.ceil(full_h / num_stripes)
        
        print(f"Processing in {num_stripes} horizontal stripes of height {stripe_height}")
        
        # Create final outputs
        profiler.checkpoint(f"Scale {scale_idx} - before creating output tensors")
        final_src = torch.zeros((B, self.hidden_dim, full_h, full_w), device=device)
        final_mask = torch.ones((B, full_h, full_w), dtype=torch.bool, device=device)
        
        # Store the raw features for scale 2
        if scale_idx == 2:
            raw_features = torch.zeros((B, channels, full_h, full_w), device=device)
        else:
            raw_features = None
        
        profiler.checkpoint(f"Scale {scale_idx} - after creating output tensors")
        
        # Process each stripe
        for stripe in range(num_stripes):
            profiler.checkpoint(f"Scale {scale_idx} - stripe {stripe+1} start")
            
            stripe_start = stripe * stripe_height
            stripe_end = min((stripe + 1) * stripe_height, full_h)
            
            if stripe_end <= stripe_start:
                continue
                    
            print(f"Processing stripe {stripe+1}/{num_stripes}, rows {stripe_start}-{stripe_end}")
            
            # Find patches that contribute to this stripe
            stripe_h_start = stripe_start * h_scale
            stripe_h_end = stripe_end * h_scale
            
            stripe_patches = []
            for h_start, h_end, w_start, w_end in patch_coords:
                # Convert to feature map coordinates
                feat_h_start = int(h_start / h_scale)
                feat_h_end = min(full_h, math.ceil(h_end / h_scale))
                
                # Check if patch overlaps with this stripe
                if feat_h_end > stripe_start and feat_h_start < stripe_end:
                    stripe_patches.append((h_start, h_end, w_start, w_end))
            
            profiler.checkpoint(f"Scale {scale_idx} - stripe {stripe+1} patch filtering")
            
            if not stripe_patches:
                continue
                    
            # Process this stripe with only relevant patches
            # Initialize temp Z for just this stripe
            profiler.checkpoint(f"Scale {scale_idx} - stripe {stripe+1} before Z tensor creation")
            stripe_Z = torch.zeros((B, channels, stripe_end - stripe_start, full_w), device=device)
            stripe_mask = torch.ones((B, stripe_end - stripe_start, full_w), dtype=torch.bool, device=device)
            stripe_weights = torch.zeros((B, 1, stripe_end - stripe_start, full_w), device=device)
            profiler.checkpoint(f"Scale {scale_idx} - stripe {stripe+1} after Z tensor creation")
            
            # Process patches for this stripe
            with profiler.profile_section(f"Scale {scale_idx} - stripe {stripe+1} patch processing"):
                for b in range(B):
                    for h_start, h_end, w_start, w_end in stripe_patches:
                        # Extract single patch
                        patch_tensor = images.tensors[b:b+1, :, h_start:h_end, w_start:w_end]
                        patch_mask = images.mask[b:b+1, h_start:h_end, w_start:w_end]
                        patch_nested = NestedTensor(patch_tensor, patch_mask)
                        
                        with torch.no_grad():
                            # Get features
                            patch_features, _ = self.backbone(patch_nested)
                            
                            if isinstance(patch_features, dict):
                                patch_features = [patch_features[i] for i in sorted(patch_features.keys())]
                            
                            patch_feat, patch_mask = patch_features[scale_idx].decompose()
                            
                            # Calculate feature map coordinates within the stripe
                            feat_h_start = int(h_start / h_scale)
                            feat_w_start = int(w_start / w_scale)
                            feat_h_end = min(full_h, math.ceil(h_end / h_scale))
                            feat_w_end = min(full_w, math.ceil(w_end / w_scale))
                            
                            # Adjust to stripe coordinates
                            rel_h_start = max(0, feat_h_start - stripe_start)
                            rel_h_end = min(stripe_end - stripe_start, feat_h_end - stripe_start)
                            
                            if rel_h_end <= rel_h_start or feat_w_end <= feat_w_start:
                                del patch_nested, patch_tensor, patch_mask, patch_features, patch_feat
                                
                                torch.cuda.empty_cache()
                                continue
                            
                            # Resize to match target region
                            resized = F.interpolate(
                                patch_feat,
                                size=(feat_h_end - feat_h_start, feat_w_end - feat_w_start),
                                mode='bilinear',
                                align_corners=False
                            )
                            
                            # Create blending weights
                            y = torch.linspace(0, 1, feat_h_end - feat_h_start, device=device)
                            x = torch.linspace(0, 1, feat_w_end - feat_w_start, device=device)
                            y_weight = torch.min(y, 1-y) * 2
                            x_weight = torch.min(x, 1-x) * 2
                            weight_map = y_weight.view(-1, 1) * x_weight.view(1, -1)
                            weight_map = weight_map.view(1, 1, feat_h_end - feat_h_start, feat_w_end - feat_w_start)
                            
                            # Extract just the part that overlaps with this stripe
                            stripe_h_overlap = rel_h_end - rel_h_start
                            orig_h_start = max(0, stripe_start - feat_h_start)
                            
                            stripe_resized = resized[:, :, orig_h_start:orig_h_start + stripe_h_overlap, :]
                            stripe_weight_map = weight_map[:, :, orig_h_start:orig_h_start + stripe_h_overlap, :]
                            
                            # Add to stripe Z
                            stripe_Z[b:b+1, :, rel_h_start:rel_h_end, feat_w_start:feat_w_end] += stripe_resized
                            stripe_weights[b:b+1, :, rel_h_start:rel_h_end, feat_w_start:feat_w_end] += stripe_weight_map
                            
                            # Update mask
                            if patch_mask is not None:
                                curr_mask = F.interpolate(
                                    patch_mask.float().unsqueeze(0),
                                    size=(feat_h_end - feat_h_start, feat_w_end - feat_w_start),
                                    mode='nearest'
                                ).squeeze(0).squeeze(0).bool()
                                
                                stripe_curr_mask = curr_mask[orig_h_start:orig_h_start + stripe_h_overlap, :]
                                stripe_mask[b, rel_h_start:rel_h_end, feat_w_start:feat_w_end] &= stripe_curr_mask
                        
                        # Clean up
                        del patch_nested, patch_tensor, patch_mask, patch_features, patch_feat
                        
                        torch.cuda.empty_cache()
            
            profiler.checkpoint(f"Scale {scale_idx} - stripe {stripe+1} after patch processing")
            
            # Normalize stripe
            profiler.checkpoint(f"Scale {scale_idx} - stripe {stripe+1} before normalization")
            valid_mask = stripe_weights > 0
            stripe_Z[valid_mask.expand_as(stripe_Z)] /= stripe_weights.expand_as(stripe_Z)[valid_mask.expand_as(stripe_Z)]
            profiler.checkpoint(f"Scale {scale_idx} - stripe {stripe+1} after normalization")
            
            # For scale 2, store the raw Z features
            if scale_idx == 2:
                raw_features[:, :, stripe_start:stripe_end, :] = stripe_Z
            
            # Process through LightCNN
            profiler.checkpoint(f"Scale {scale_idx} - stripe {stripe+1} before LightCNN")
            stripe_processed = self.scale_processors[scale_idx](stripe_Z)
            profiler.checkpoint(f"Scale {scale_idx} - stripe {stripe+1} after LightCNN")
            
            # Project through input proj
            profiler.checkpoint(f"Scale {scale_idx} - stripe {stripe+1} before input projection")
            stripe_src = self.input_proj[scale_idx](stripe_processed)
            profiler.checkpoint(f"Scale {scale_idx} - stripe {stripe+1} after input projection")
            
            # Copy to final output
            final_src[:, :, stripe_start:stripe_end, :] = stripe_src
            final_mask[:, stripe_start:stripe_end, :] = stripe_mask
            
            # Clean up stripe data
            profiler.checkpoint(f"Scale {scale_idx} - stripe {stripe+1} before cleanup")
            del stripe_Z, stripe_weights, stripe_processed, stripe_src, stripe_mask
            
            torch.cuda.empty_cache()
            profiler.checkpoint(f"Scale {scale_idx} - stripe {stripe+1} after cleanup")
        
        profiler.checkpoint(f"Scale {scale_idx} - all stripes processed")
        
        # Create nested tensor
        out_nested = NestedTensor(final_src, final_mask)
        
        # Generate position embeddings
        profiler.checkpoint(f"Scale {scale_idx} - before position embeddings")
        pos = self.backbone[1](out_nested).to(final_src.dtype)
        profiler.checkpoint(f"Scale {scale_idx} - after position embeddings")
        
        # Return the final combined result
        profiler.checkpoint(f"Scale {scale_idx} - striped processing end")
        profiler.tensor_sizes(threshold_mb=100)  # Show tensors > 100MB
        
        # For the final scale (2), return both the processed features and raw features
        return final_src, final_mask, pos, raw_features
        
    def process_patches(self, samples):
        """
        Process image through patches for all 3 scales sequentially with memory profiling
        """
        B, C, H, W = samples.tensors.shape
        profiler.checkpoint(f"process_patches start - Image size: {B}x{C}x{H}x{W}")
        
        # Initialize output lists
        srcs = []
        masks = []
        pos = []
        final_features = None
        
        # Process one scale at a time, fully completing each before moving to the next
        for scale_idx in range(3):
            profiler.checkpoint(f"Before scale {scale_idx} processing")
            
            # Force garbage collection before processing each scale
            
            torch.cuda.empty_cache()
            
            # Print memory usage before processing scale
            print(f"Memory before scale {scale_idx}: {torch.cuda.memory_allocated()/1024**2:.2f} MB allocated, {torch.cuda.memory_reserved()/1024**2:.2f} MB reserved")
            
            # Process single scale
            with profiler.profile_section(f"Scale {scale_idx} processing"):
                src, mask, p, feat = self._process_single_scale(samples, scale_idx)
            
            profiler.checkpoint(f"After scale {scale_idx} processing")
            
            # Check sizes of outputs
            print(f"Scale {scale_idx} outputs - src: {src.shape}, mask: {mask.shape}, pos: {p.shape}")
            if feat is not None:
                print(f"Feature shape for scale {scale_idx}: {feat.shape}")
            
            # Store results
            srcs.append(src)
            masks.append(mask)
            pos.append(p)
            
            # Keep only the final scale features for exemplar extraction
            if scale_idx == 2 and feat is not None:  # Last scale (scale 2)
                final_features = feat
                print(f"Stored features from scale {scale_idx} for exemplar extraction, shape: {feat.shape}")
            
            # Aggressive memory cleanup after each scale
            profiler.checkpoint(f"Before cleanup after scale {scale_idx}")
            
            torch.cuda.empty_cache()
            profiler.checkpoint(f"After cleanup after scale {scale_idx}")
            
            print(f"Memory after scale {scale_idx}: {torch.cuda.memory_allocated()/1024**2:.2f} MB allocated, {torch.cuda.memory_reserved()/1024**2:.2f} MB reserved")
        
        profiler.checkpoint("After all scales processing")
        
        # Handle additional feature levels if needed
        if self.num_feature_levels > 3 and final_features is not None:
            profiler.checkpoint("Before additional feature levels")
            print("Processing additional feature levels")
            # Create level 3 using the raw features from scale 2
            # NOT the projected features, which have different channel count
            # Split processing if feature map is large
            if final_features.shape[2] * final_features.shape[3] > 10000:
                with profiler.profile_section("Level 3 split processing"):
                    print("Using split processing for level 3")
                    B, C, H, W = final_features.shape
                    chunk_size = H // 2  # Split in half vertically
                    
                    # Process top half
                    profiler.checkpoint("Before level 3 top half")
                    top_half = self.input_proj[3](final_features[:, :, :chunk_size, :])
                    profiler.checkpoint("After level 3 top half")
                    
                    # Process bottom half
                    profiler.checkpoint("Before level 3 bottom half")
                    bottom_half = self.input_proj[3](final_features[:, :, chunk_size:, :])
                    profiler.checkpoint("After level 3 bottom half")
                    
                    # Combine
                    src = torch.cat([top_half, bottom_half], dim=2)
                    
                    # Clean up
                    del top_half, bottom_half
                    torch.cuda.empty_cache()
            else:
                with profiler.profile_section("Level 3 processing"):
                    src = self.input_proj[3](final_features)
            
            profiler.checkpoint("After level 3 processing")
            
            # Create mask for level 3
            m = samples.mask
            mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
            
            # Generate position embeddings for level 3
            with profiler.profile_section("Level 3 position embeddings"):
                pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
            
            # Add to lists
            srcs.append(src)
            masks.append(mask)
            pos.append(pos_l)
            
            # Create any further levels if needed (4+)
            for l in range(4, self.num_feature_levels):
                profiler.checkpoint(f"Before level {l} processing")
                with profiler.profile_section(f"Level {l} processing"):
                    print(f"Processing level {l}")
                    src = self.input_proj[l](srcs[-1])
                    
                    # Create mask
                    mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
                    
                    # Generate position embedding
                    pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                    
                    # Add to lists
                    srcs.append(src)
                    masks.append(mask)
                    pos.append(pos_l)
                
                profiler.checkpoint(f"After level {l} processing")
                
                # Clean up
                
                torch.cuda.empty_cache()
        elif self.num_feature_levels > 3:
            profiler.checkpoint("Before additional feature levels (fallback)")
            print("Warning: Cannot process additional feature levels because final_features is None")
            # Handle the case where we need more levels but don't have final_features
            # Just duplicate the last level feature map if needed
            for l in range(3, self.num_feature_levels):
                with profiler.profile_section(f"Level {l} fallback processing"):
                    print(f"Creating placeholder level {l} by duplicating previous level")
                    prev_src = srcs[-1]
                    # Apply input projection to the previous level (with stride to downsample)
                    src = self.input_proj[l](prev_src)
                    m = samples.mask
                    mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
                    pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                    srcs.append(src)
                    masks.append(mask)
                    pos.append(pos_l)
                
                profiler.checkpoint(f"After level {l} fallback processing")
                
                torch.cuda.empty_cache()
        
        profiler.checkpoint("After all feature levels")
        
        # Convert final_features to the right format for exemplar extraction
        # For exemplar extraction, we need the raw features from scale 2
        # If final_features is still None, use the src from the last scale as a fallback
        if final_features is None and len(srcs) > 0:
            print("Warning: final_features is None, using last src for exemplar extraction")
            final_features = srcs[-1]
        
        profiler.checkpoint("End of process_patches")
        profiler.tensor_sizes(threshold_mb=100)  # Show tensors > 100MB
        
        return srcs, masks, pos, final_features

    def extract_exemplars(self, final_features, exemplars):
        """Extract exemplar features using ROI align with memory profiling"""
        profiler.checkpoint("extract_exemplars start")
        
        if not exemplars or len(exemplars[0]) == 0:
            profiler.checkpoint("extract_exemplars end - no exemplars")
            return None
        
        # Use the final features directly for ROI align
        if final_features is None:
            profiler.checkpoint("extract_exemplars end - no features")
            return None
        
        print(f"Extracting exemplars - final_features shape: {final_features.shape}")
        
        # Extract tokens with ROI align
        bs = len(exemplars)
        num_exemplars = exemplars[0].shape[0]
        
        # Format boxes for ROI align
        profiler.checkpoint("extract_exemplars - before formatting boxes")
        roi_boxes = []
        for b in range(bs):
            for i in range(exemplars[b].shape[0]):
                x1, y1, x2, y2 = exemplars[b][i].tolist()
                roi_boxes.append([b, x1, y1, x2, y2])
        
        # Convert to tensor
        roi_boxes = torch.tensor(roi_boxes, device=final_features.device, dtype=torch.float32)
        profiler.checkpoint("extract_exemplars - after formatting boxes")
        
        # Extract exemplar tokens with ROI align from the final features
        profiler.checkpoint("extract_exemplars - before ROI align")
        with profiler.profile_section("ROI align"):
            exemplar_tokens = (
                roi_align(
                    final_features,
                    boxes=roi_boxes,
                    output_size=(1, 1),
                    spatial_scale=(1 / 8),  # Scale factor for features
                    aligned=True,
                )
                .squeeze(-1)
                .squeeze(-1)
                .reshape(bs, num_exemplars, -1)
            )
        profiler.checkpoint("extract_exemplars - after ROI align")
        
        # Check output shape
        print(f"Exemplar tokens shape: {exemplar_tokens.shape}")
        
        profiler.checkpoint("extract_exemplars end")
        return exemplar_tokens

    def forward(self, samples, exemplars, labels, targets=None, cropped=False, orig_img=None, crop_width=0, crop_height=0, **kw):
        """Forward pass with patch processing and memory profiling"""
        profiler.checkpoint("Start of forward")
        profiler.log_model_memory(self, "GroundingDINO")
        
        if targets is None:
            captions = kw["captions"]
        else:
            captions = [t["caption"] for t in targets]

        # Process text encodings
        profiler.checkpoint("Before text processing")
        
        tokenized = self.tokenizer(captions, padding="longest", return_tensors="pt").to(samples.device)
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

        profiler.checkpoint("Before BERT processing")
        
        with profiler.profile_section("BERT processing"):
            bert_output = self.bert(**tokenized_for_encoder)  # bs, 195, 768
            encoded_text = self.feat_map(bert_output["last_hidden_state"])  # bs, 195, d_model
        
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
        profiler.checkpoint("After text processing")

        if isinstance(samples, (list, torch.Tensor)):
            samples = nested_tensor_from_tensor_list(samples)
        
        # Start patch processing
        profiler.checkpoint("Before patch processing")
        
        # Process image features through patch processing
        if not cropped:
            # Process all scales with patches
            with profiler.profile_section("Process patches"):
                srcs, masks, poss, final_features = self.process_patches(samples)
            
            profiler.checkpoint("Before exemplar extraction")
            
            # Extract exemplar tokens if needed
            exemplar_tokens = None
            if exemplars and len(exemplars[0]) > 0:
                with profiler.profile_section("Exemplar extraction"):
                    exemplar_tokens = self.extract_exemplars(final_features, exemplars)
            
            # Clean up final_features after use
            profiler.checkpoint("Before cleanup after exemplar extraction")
            del final_features
            torch.cuda.empty_cache()
            profiler.checkpoint("After cleanup after exemplar extraction")
        else:
            # Handle cropped case (unchanged from original)
            print("Original method being used")
            profiler.checkpoint("Before backbone (cropped)")
            
            with profiler.profile_section("Backbone forward pass"):
                features, poss = self.backbone(samples)
            
            profiler.checkpoint("After backbone (cropped)")
            
            # Convert dict to list if needed
            if isinstance(features, dict):
                features = [features[i] for i in sorted(features.keys())]
            
            # Process exemplars with cropped approach
            num_exemplars = exemplars[0].shape[0] if exemplars and len(exemplars) > 0 else 0
            
            if num_exemplars > 0:
                profiler.checkpoint("Before exemplar processing (cropped)")
                with profiler.profile_section("Exemplar processing (cropped)"):
                    # Process cropped exemplars
                    (h, w) = samples.decompose()[0][0].shape[1], samples.decompose()[0][0].shape[2]
                    (orig_img_h, orig_img_w) = orig_img.shape[1], orig_img.shape[2]
                    bs = len(samples.decompose()[0])
        
                    exemp_imgs = []
                    new_exemplars = []
        
                    for exemp in exemplars[0]:
                        center_x = (exemp[0] + exemp[2]) / 2
                        center_y = (exemp[1] + exemp[3]) / 2
                        start_x = max(int(center_x - crop_width / 2), 0)
                        end_x = min(int(center_x + crop_width / 2), orig_img_w)
                        start_y = max(int(center_y - crop_height / 2), 0)
                        end_y = min(int(center_y + crop_height / 2), orig_img_h)
                        
                        scale_x = w / (end_x - start_x)
                        scale_y = h / (end_y - start_y)
                        
                        exemp_imgs.append(
                            TF.resize(
                                orig_img[:, start_y:end_y, start_x:end_x],
                                (h, w),
                                interpolation=TF.InterpolationMode.BICUBIC,
                            )
                        )
                        
                        new_exemplars.append(
                            [
                                (exemp[0] - start_x) * scale_x,
                                (exemp[1] - start_y) * scale_y,
                                (exemp[2] - start_x) * scale_x,
                                (exemp[3] - start_y) * scale_y,
                            ]
                        )
        
                    exemp_imgs = nested_tensor_from_tensor_list(exemp_imgs)
                    
                    profiler.checkpoint("Before exemplar backbone")
                    features_exemp, _ = self.backbone(exemp_imgs)
                    profiler.checkpoint("After exemplar backbone")
                    
                    # Convert dict to list if needed
                    if isinstance(features_exemp, dict):
                        features_exemp = [features_exemp[i] for i in sorted(features_exemp.keys())]
                    
                    # Extract exemplar tokens with ROI align from the last scale only
                    feat, _ = features_exemp[-1].decompose()
                    
                    # Format boxes for roi_align
                    roi_boxes = []
                    for i, box in enumerate(new_exemplars):
                        roi_boxes.append([0, box[0], box[1], box[2], box[3]])
                        
                    # Convert to tensor
                    roi_boxes = torch.tensor(roi_boxes, device=feat.device, dtype=torch.float32)
        
                    profiler.checkpoint("Before ROI align")
                    # Extract exemplar tokens with ROI align
                    exemplar_tokens = (
                        roi_align(
                            feat,
                            boxes=roi_boxes,
                            output_size=(1, 1),
                            spatial_scale=(1 / 8),
                            aligned=True,
                        )
                        .squeeze(-1)
                        .squeeze(-1)
                        .reshape(num_exemplars, -1)
                    )
                    profiler.checkpoint("After ROI align")
                    
                    # Project to hidden dim
                    if exemplar_tokens.shape[-1] != self.hidden_dim:
                        exemplar_tokens = self.exemplar_proj(exemplar_tokens)
        
                    # Stack to match batch size
                    exemplar_tokens = torch.stack([exemplar_tokens] * bs)
                    
                    # Clean up
                    profiler.checkpoint("Before cleanup after exemplar extraction (cropped)")
                    del exemp_imgs, features_exemp, feat
                    torch.cuda.empty_cache()
                    profiler.checkpoint("After cleanup after exemplar extraction (cropped)")
                
            else:
                exemplar_tokens = None
            
            profiler.checkpoint("Before input projections")
            # Process features through input projections
            with profiler.profile_section("Input projections"):
                srcs = []
                masks = []
                
                for l, feat in enumerate(features):
                    src, mask = feat.decompose()
                    srcs.append(self.input_proj[l](src))
                    masks.append(mask)
                    assert mask is not None
                
                # Handle additional feature levels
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
            
            profiler.checkpoint("After input projections")
            
            # Clean up
            profiler.checkpoint("Before cleanup after feature extraction")
            del features
            torch.cuda.empty_cache()
            profiler.checkpoint("After cleanup after feature extraction")

        # Add exemplars to text if available
        if exemplar_tokens is not None:
            profiler.checkpoint("Before adding exemplars to text")
            with profiler.profile_section("Adding exemplars to text"):
                text_dict = self.add_exemplar_tokens(
                    tokenized, text_dict, exemplar_tokens, labels
                )
            
            # Clean up
            profiler.checkpoint("Before cleanup after adding exemplars")
            del exemplar_tokens
            torch.cuda.empty_cache()
            profiler.checkpoint("After cleanup after adding exemplars")
        
        # Profile large tensors before transformer
        profiler.checkpoint("Before transformer")
        profiler.tensor_sizes(threshold_mb=100)  # Show tensors > 100MB

        # Process through transformer
        input_query_bbox = input_query_label = attn_mask = dn_meta = None
        
        with profiler.profile_section("Transformer"):
            hs, reference, hs_enc, ref_enc, init_box_proposal = self.transformer(
                srcs, masks, input_query_bbox, poss, input_query_label, attn_mask, text_dict
            )
        
        profiler.checkpoint("After transformer")
        
        # Clean up srcs, masks, poss after using them
        profiler.checkpoint("Before cleaning transformer inputs")
        del srcs, masks, poss
        torch.cuda.empty_cache()
        profiler.checkpoint("After cleaning transformer inputs")

        # Deformable-detr-like anchor update
        profiler.checkpoint("Before decoder output processing")
        with profiler.profile_section("Decoder output processing"):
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

        profiler.checkpoint("After decoder output processing")

        # Create output dictionary
        out = {"pred_logits": outputs_class[-1], "pred_boxes": outputs_coord_list[-1]}

        # Used to calculate losses
        bs, len_td = text_dict["text_token_mask"].shape
        out["text_mask"] = torch.zeros(bs, self.max_text_len, dtype=torch.bool).to(
            samples.device
        )
        for b in range(bs):
            for j in range(min(len_td, self.max_text_len)):
                if text_dict["text_token_mask"][b][j] == True:
                    out["text_mask"][b][j] = True

        # For intermediate outputs
        if self.aux_loss:
            out["aux_outputs"] = self._set_aux_loss(outputs_class, outputs_coord_list)
        out["token"] = one_hot_token
        
        # For encoder output
        if hs_enc is not None:
            # Prepare intermediate outputs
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

        profiler.checkpoint("End of forward")
        profiler.print_summary()
        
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

def profile_forward(model, samples, exemplars=None, labels=None, targets=None, **kwargs):
    """Wrapper function to profile a single forward pass"""
    # Create output directory for logs
    import os
    os.makedirs("memory_profiles", exist_ok=True)
    
    # Get timestamp for log files
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_prefix = f"memory_profiles/patchgd_{timestamp}"
    
    # Initialize profiler with log file
    global profiler
    profiler = get_profiler(detailed=False, log_file=f"{log_prefix}.csv")
    profiler.reset_stats()
    
    # Print basic run info
    print(f"\n{'='*80}")
    print(f"Starting memory profiling run at {timestamp}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA device: {torch.cuda.get_device_name()}")
    print(f"Input samples shape: {samples.tensors.shape}")
    if exemplars is not None:
        print(f"Number of exemplars: {len(exemplars[0]) if exemplars else 0}")
    print(f"{'='*80}\n")
    
    # Do a memory cleanup before running
    
    torch.cuda.empty_cache()
    profiler.checkpoint("Initial state")
    
    # Log initial CUDA memory 
    print(f"Initial GPU memory: {torch.cuda.memory_allocated()/1024**2:.2f}MB allocated, {torch.cuda.memory_reserved()/1024**2:.2f}MB reserved")
    
    # Capture model static memory usage
    profiler.log_model_memory(model)
    
    # Run the forward pass with profiling
    try:
        with profiler.profile_section("Complete forward pass"):
            output = model.forward(samples, exemplars, labels, targets, **kwargs)
        
        profiler.checkpoint("After forward pass")
        
        # Log peak memory usage
        peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
        print(f"\nForward pass completed. Peak memory usage: {peak_mb:.2f}MB")
        
        # Print and save summary
        profiler.print_summary()
        
        print(f"\nProfiling logs saved to {log_prefix}.*")
        
        return output
    
    except Exception as e:
        profiler.checkpoint(f"ERROR: {str(e)}")
        print(f"Error during profiling: {e}")
        profiler.print_summary()
        raise e