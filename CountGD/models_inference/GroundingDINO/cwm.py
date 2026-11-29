import copy
import math
import gc
import os

import torch

import time
from typing import List, Dict, Tuple, Optional
from contextlib import contextmanager
import tabulate
import numpy as np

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

from memory_pool_manager import (
    CUDAMemoryPoolManager, 
    MemoryManagedGroundingDINO,
)
# ============= Memory Profiler Class =============
class MemoryProfiler:
    def __init__(self, detailed=False, log_file=None):
        self.detailed = detailed
        self.reset_stats()
        self.checkpoints = []
        self.log_file = log_file
        
        # Create log file if specified
        if log_file is not None:
            with open(log_file, 'w') as f:
                f.write(f"Memory Profiling Started: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"PyTorch version: {torch.__version__}\n")
                if torch.cuda.is_available():
                    f.write(f"CUDA version: {torch.version.cuda}\n")
                    f.write(f"GPU: {torch.cuda.get_device_name(0)}\n\n")
                f.write("Checkpoint,Time,Allocated (MB),Reserved (MB),Peak (MB)\n")
        
    def reset_stats(self):
        """Reset peak memory stats"""
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.reset_accumulated_memory_stats()
            gc.collect()
            torch.cuda.empty_cache()
        
    def checkpoint(self, name):
        """Record a memory checkpoint with a name"""
        if not torch.cuda.is_available():
            return
            
        allocated = torch.cuda.memory_allocated() / (1024 ** 2)
        reserved = torch.cuda.memory_reserved() / (1024 ** 2)
        peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
        current_time = time.time()
        
        self.checkpoints.append({
            'name': name,
            'allocated': allocated,
            'reserved': reserved,
            'peak': peak,
            'time': current_time
        })
        
        # Print to console
        print(f"[MEM] {name}: {allocated:.2f}MB allocated, {reserved:.2f}MB reserved, {peak:.2f}MB peak")
        
        # Log to file if enabled
        if self.log_file is not None:
            with open(self.log_file, 'a') as f:
                f.write(f"{name},{time.strftime('%H:%M:%S', time.localtime(current_time))},{allocated:.2f},{reserved:.2f},{peak:.2f}\n")
        
        # Detailed memory dump if requested
        if self.detailed:
            detailed_info = self._get_detailed_memory_stats()
            print(detailed_info)
            if self.log_file is not None:
                with open(f"{self.log_file}_detailed.txt", 'a') as f:
                    f.write(f"\n==== {name} ====\n")
                    f.write(detailed_info)
    
    def _get_detailed_memory_stats(self):
        """Get detailed memory statistics"""
        if torch.cuda.is_available():
            return torch.cuda.memory_summary(abbreviated=True)
        return "CUDA not available"
    
    def print_summary(self):
        """Print summary of all checkpoints"""
        if not self.checkpoints:
            print("No checkpoints recorded")
            return
            
        # Calculate time deltas
        for i in range(1, len(self.checkpoints)):
            self.checkpoints[i]['time_delta'] = self.checkpoints[i]['time'] - self.checkpoints[i-1]['time']
            
        # Calculate memory deltas
        for i in range(1, len(self.checkpoints)):
            self.checkpoints[i]['allocated_delta'] = self.checkpoints[i]['allocated'] - self.checkpoints[i-1]['allocated']
            self.checkpoints[i]['reserved_delta'] = self.checkpoints[i]['reserved'] - self.checkpoints[i-1]['reserved']
            
        # Format for printing
        headers = ["Checkpoint", "Allocated (MB)", "Reserved (MB)", "Δ Alloc", "Δ Reserved", "Time (s)"]
        rows = []
        for i, cp in enumerate(self.checkpoints):
            time_delta = f"{cp.get('time_delta', 0):.2f}" if i > 0 else "-"
            allocated_delta = f"{cp.get('allocated_delta', 0):+.2f}" if i > 0 else "-"
            reserved_delta = f"{cp.get('reserved_delta', 0):+.2f}" if i > 0 else "-"
            rows.append([
                cp['name'],
                f"{cp['allocated']:.2f}",
                f"{cp['reserved']:.2f}",
                allocated_delta,
                reserved_delta,
                time_delta
            ])
        
        summary_table = tabulate.tabulate(rows, headers=headers, tablefmt="grid")
        print("\n" + summary_table)
        
        # Save summary to file
        if self.log_file is not None:
            with open(f"{self.log_file}_summary.txt", 'w') as f:
                f.write(summary_table + "\n\n")

    @contextmanager
    def profile_section(self, section_name):
        """Context manager to profile a section of code"""
        self.checkpoint(f"{section_name}_start")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start_time = time.time()
        
        try:
            yield
        finally:
            end_time = time.time()
            duration = end_time - start_time
            if torch.cuda.is_available():
                peak_during_section = torch.cuda.max_memory_allocated() / (1024 ** 2)
            else:
                peak_during_section = 0
                
            self.checkpoint(f"{section_name}_end")
            print(f"[PROF] Section [{section_name}] completed in {duration:.2f}s with peak memory: {peak_during_section:.2f}MB")


# Singleton profiler instance
_GLOBAL_PROFILER = None

def get_profiler(detailed=False, log_file=None):
    """Get or create a global profiler instance"""
    global _GLOBAL_PROFILER
    if _GLOBAL_PROFILER is None:
        _GLOBAL_PROFILER = MemoryProfiler(detailed=detailed, log_file=log_file)
    return _GLOBAL_PROFILER


# ============= Memory Optimization Utilities =============
# def setup_cuda_memory_optimization():
#     """Setup CUDA memory optimization settings"""
#     if torch.cuda.is_available():
#         # Set memory fraction
#         torch.cuda.set_per_process_memory_fraction(0.90)
        
#         # Configure allocator for minimal fragmentation
#         os.environ['PYTORCH_CUDA_ALLOC_CONF'] = (
#             'max_split_size_mb:64,'
#             'garbage_collection_threshold:0.5,'
#             'expandable_segments:True,'
#             'roundup_power2_divisions:16'
#         )
        
#         # Initial cleanup
#         torch.cuda.empty_cache()
#         torch.cuda.synchronize()
        
#         print("[MEM] CUDA memory optimization configured:")
#         print(f"  - Memory fraction: 90%")
#         print(f"  - Max split size: 64MB")
#         print(f"  - GC threshold: 50%")
#         print(f"  - Expandable segments: Enabled")

# def aggressive_memory_cleanup():
#     """Aggressively free CUDA memory"""
#     if torch.cuda.is_available():
#         torch.cuda.synchronize()
#         gc.collect()
#         torch.cuda.empty_cache()

@contextmanager
def memory_efficient_mode(profile_name=None):
    """Context manager for memory-efficient operations with optional profiling"""
    profiler = get_profiler()
    
    if profile_name and profiler:
        profiler.checkpoint(f"{profile_name}_pre_cleanup")
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    
    if profile_name and profiler:
        profiler.checkpoint(f"{profile_name}_post_cleanup")
    
    try:
        yield
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
        
        if profile_name and profiler:
            profiler.checkpoint(f"{profile_name}_final")

# Initialize memory optimization on module load
#setup_cuda_memory_optimization()


# ============= PatchGD Implementation =============
class PatchFusionModule(nn.Module):
    """
    Module that combines features from multiple patches and scales efficiently
    """
    def __init__(self, backbone_channels, hidden_dim):
        super().__init__()
        self.backbone_channels = backbone_channels
        self.hidden_dim = hidden_dim
        
        # Create fusion networks for each scale
        self.fusion_networks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(backbone_channels[i], backbone_channels[i], 
                         kernel_size=3, padding=1, groups=32),  
                nn.GroupNorm(32, backbone_channels[i]),
                nn.ReLU(inplace=True),
                nn.Conv2d(backbone_channels[i], backbone_channels[i], kernel_size=1)
            ) for i in range(len(backbone_channels))
        ])
    
    def forward(self, features_list):
        """Process and fuse features from all scales"""
        return [fusion(feat) for fusion, feat in zip(self.fusion_networks, features_list)]


class GroundingDINO(nn.Module):
    """
    GroundingDINO model with memory-efficient patch processing and profiling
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
        patch_size=400,
        patch_batch_size=3,
        patch_overlap=0.0,
        disable_half=False,
        enable_profiling=True,  # Enable memory profiling
        profiling_log_file="patchgd_memory_profile.csv",  # Log file for profiling
    ):
        super().__init__()
        
        # Initialize profiler
        self.enable_profiling = enable_profiling
        if enable_profiling:
            self.profiler = get_profiler(detailed=False, log_file=profiling_log_file)
            self.profiler.checkpoint("model_init_start")
        else:
            self.profiler = None
        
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
        self.disable_half = disable_half
        self.min_patch_batch_size = 1
        self.max_patch_batch_size = patch_batch_size * 2
        
        # Add fusion module for combined scale processing
        self.fusion_module = PatchFusionModule(backbone.num_channels[:3], hidden_dim)
        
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
        
        if self.profiler:
            self.profiler.checkpoint("model_init_complete")
        
        try:
            from memory_pool_manager import CUDAMemoryPoolManager
            self.pool_manager = CUDAMemoryPoolManager()
            print("[GroundingDINO] Memory pool manager attached")
        except:
            self.pool_manager = None

    def _reset_parameters(self):
        # init input_proj
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)

    def init_ref_points(self, use_num_queries):
        self.refpoint_embed = nn.Embedding(use_num_queries, self.query_dim)

    def _calculate_patch_grid(self, H, W):
        """Calculate patches with overlap"""
        # Calculate stride based on patch size and overlap
        stride = int(self.patch_size * (1 - self.patch_overlap))
        patch_coords = []
        
        # Calculate patches in grid pattern
        for h_start in range(0, H, stride):
            for w_start in range(0, W, stride):
                h_end = min(H, h_start + self.patch_size)
                w_end = min(W, w_start + self.patch_size)
                
                patch_coords.append((h_start, h_end, w_start, w_end))
                
        return patch_coords

    def process_patches(self, samples):
        """
        Process image patches with streaming approach to minimize memory usage
        Memory-optimized version with aggressive cleanup and profiling
        """
        if self.profiler:
            self.profiler.checkpoint("process_patches_start")
            
        with memory_efficient_mode("process_patches"):
            B, C, H, W = samples.tensors.shape
            device = samples.tensors.device
            
            patch_coords = self._calculate_patch_grid(H, W)
            num_patches = len(patch_coords)
            
            if self.profiler:
                self.profiler.checkpoint(f"patch_grid_calculated_{num_patches}_patches")
            
            num_scales = 3 
            channels = self.backbone.num_channels[:num_scales]
            
            # Test patch to determine output sizes
            test_size = min(64, H, W)
            test_tensor = samples.tensors[:1, :, :test_size, :test_size]
            test_mask = samples.mask[:1, :test_size, :test_size]
            test_nested = NestedTensor(test_tensor, test_mask)
            
            with torch.no_grad():
                features, _ = self.backbone(test_nested)
                if isinstance(features, dict):
                    features = [features[i] for i in sorted(features.keys())]
                
                output_sizes = []
                scale_factors = []
                
                for scale_idx in range(num_scales):
                    feat, _ = features[scale_idx].decompose()
                    scale_factor = test_size / feat.shape[2] 
                    full_h = math.ceil(H / scale_factor)
                    full_w = math.ceil(W / scale_factor)
                    
                    output_sizes.append((full_h, full_w))
                    scale_factors.append(scale_factor)
            
            # Aggressive cleanup after test
            del test_tensor, test_mask, test_nested, features
            #aggressive_memory_cleanup()
            
            if self.profiler:
                self.profiler.checkpoint("test_patch_complete")
            
            # Determine dtype for processing
            use_fp16 = (torch.cuda.is_available() and 
                        samples.tensors.dtype == torch.float32 and
                        not self.disable_half)
            Z_dtype =  samples.tensors.dtype
            
            # Pre-allocate output tensors
            Z_list = [
                torch.zeros((B, channels[i], *output_sizes[i]), device=device, dtype=Z_dtype)
                for i in range(num_scales)
            ]
            
            Z_masks = [
                torch.ones((B, *output_sizes[i]), dtype=torch.bool, device=device)
                for i in range(num_scales)
            ]
            
            if self.profiler:
                self.profiler.checkpoint("output_tensors_allocated")
            
            current_batch_size = self.patch_batch_size
            min_batch_size = self.min_patch_batch_size
            max_retries = 3
            
            patch_idx = 0
            while patch_idx < num_patches:
                try:
                    batch_end = min(patch_idx + current_batch_size, num_patches)
                    current_patches = patch_coords[patch_idx:batch_end]
                    
                    if self.profiler and patch_idx % 10 == 0:
                        self.profiler.checkpoint(f"processing_patches_{patch_idx}_{batch_end}")
                    
                    for b in range(B):
                        for h_start, h_end, w_start, w_end in current_patches:
                            if h_end - h_start < 32 or w_end - w_start < 32:
                                continue
                            
                            # Process patch with immediate cleanup
                            patch_tensor = samples.tensors[b:b+1, :, h_start:h_end, w_start:w_end]
                            patch_mask = samples.mask[b:b+1, h_start:h_end, w_start:w_end]
                            patch_nested = NestedTensor(patch_tensor, patch_mask)
                            
                            with torch.no_grad():
                                patch_features, _ = self.backbone(patch_nested)
                                
                                if isinstance(patch_features, dict):
                                    patch_features = [patch_features[i] for i in sorted(patch_features.keys())]
                                
                                # Process each scale's features
                                for scale_idx in range(num_scales):
                                    patch_feat, patch_mask_feat = patch_features[scale_idx].decompose()
                                    
                                    # Calculate feature map coordinates
                                    feat_h_start = int(h_start / scale_factors[scale_idx])
                                    feat_w_start = int(w_start / scale_factors[scale_idx])
                                    feat_h_end = int(math.ceil(h_end / scale_factors[scale_idx]))
                                    feat_w_end = int(math.ceil(w_end / scale_factors[scale_idx]))
                                    
                                    # Constrain to valid range
                                    feat_h_end = min(feat_h_end, output_sizes[scale_idx][0])
                                    feat_w_end = min(feat_w_end, output_sizes[scale_idx][1])
                                    
                                    if feat_h_end <= feat_h_start or feat_w_end <= feat_w_start:
                                        continue
                                    
                                    # Convert to Z's dtype if needed
                                    if patch_feat.dtype != Z_list[scale_idx].dtype:
                                        patch_feat = patch_feat.to(Z_list[scale_idx].dtype)
                                    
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
                                    
                                    # Direct assignment
                                    Z_list[scale_idx][b:b+1, :, feat_h_start:feat_h_end, feat_w_start:feat_w_end] = resized
                                    
                                    # Update mask
                                    if patch_mask_feat is not None:
                                        mask_resized = F.interpolate(
                                            patch_mask_feat.float().unsqueeze(0),
                                            size=(feat_h_size, feat_w_size),
                                            mode='nearest'
                                        ).squeeze(0).squeeze(0).bool()
                                        
                                        Z_masks[scale_idx][b, feat_h_start:feat_h_end, feat_w_start:feat_w_end] &= mask_resized
                                        del mask_resized
                                    
                                    # Clean up scale-specific tensors
                                    del patch_feat, resized
                            
                            # Clean up patch tensors immediately
                            del patch_nested, patch_tensor, patch_mask, patch_features
                        
                        # Periodic cleanup with profiling
                        if b % 2 == 0 and torch.cuda.is_available():
                            torch.cuda.synchronize()
                            torch.cuda.empty_cache()
                            if self.profiler and b % 4 == 0:
                                self.profiler.checkpoint(f"batch_{b}_cleanup")
                    
                    current_batch_size = min(current_batch_size + 1, self.max_patch_batch_size)
                    patch_idx = batch_end
                    
                except RuntimeError as e:
                    if 'out of memory' in str(e) and current_batch_size > min_batch_size:
                        if self.profiler:
                            self.profiler.checkpoint(f"OOM_retry_batch_size_{current_batch_size}")
                        #aggressive_memory_cleanup()
                        current_batch_size = max(current_batch_size // 2, min_batch_size)
                        max_retries -= 1
                        
                        if max_retries <= 0:
                            raise RuntimeError("Failed to process patches even with minimum batch size")
                    else:
                        raise
            
            if self.profiler:
                self.profiler.checkpoint("all_patches_processed")
            
            # # Convert back to float32 for processing
            # for scale_idx in range(num_scales):
            #     if Z_list[scale_idx].dtype != torch.float32:
            #         Z_list[scale_idx] = Z_list[scale_idx].to(torch.float32)
            
            # Process through fusion module
            Z_processed = self.fusion_module(Z_list)
            
            if self.profiler:
                self.profiler.checkpoint("fusion_complete")
            
            # Project and prepare outputs
            srcs = []
            masks = []
            pos = []
            
            for scale_idx in range(num_scales):
                # Use input_proj from original model
                src = self.input_proj[scale_idx](Z_processed[scale_idx])
                mask = Z_masks[scale_idx]
                
                # Generate position embedding
                pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                
                # Add to output lists
                srcs.append(src)
                masks.append(mask)
                pos.append(pos_l)
            
            # Handle additional feature levels
            if self.num_feature_levels > num_scales:
                for l in range(num_scales, self.num_feature_levels):
                    if l == num_scales:
                        src = self.input_proj[l](Z_processed[-1])
                    else:
                        src = self.input_proj[l](srcs[-1])
                    
                    # Create mask
                    m = samples.mask
                    mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
                    
                    # Generate position embedding
                    pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                    
                    # Add to lists
                    srcs.append(src)
                    masks.append(mask)
                    pos.append(pos_l)
            
            # Keep final features for exemplar extraction
            final_features = Z_processed[-1]
            
            # Clean up intermediate tensors
            del Z_list, Z_processed
            #aggressive_memory_cleanup()
            
            if self.profiler:
                self.profiler.checkpoint("process_patches_complete")
            
            return srcs, masks, pos, final_features

    def extract_exemplars(self, final_features, exemplars):
        """Memory-optimized version of extract_exemplars with correct dimension handling and profiling"""
        if not exemplars or len(exemplars[0]) == 0:
            return None
        
        if final_features is None:
            return None
        
        if self.profiler:
            self.profiler.checkpoint("extract_exemplars_start")
        
        with memory_efficient_mode("extract_exemplars"):
            # Extract exemplar features in batches to reduce memory usage
            bs = len(exemplars)
            
            # Process one batch at a time
            all_exemplar_tokens = []
            
            for b in range(bs):
                if b >= len(exemplars) or exemplars[b].shape[0] == 0:
                    # Handle empty exemplar case
                    all_exemplar_tokens.append(torch.zeros((0, self.hidden_dim), 
                                                    device=final_features.device))
                    continue
                        
                num_exemplars = exemplars[b].shape[0]
                
                # Format boxes for this batch
                roi_boxes = []
                for i in range(num_exemplars):
                    x1, y1, x2, y2 = exemplars[b][i].tolist()
                    roi_boxes.append([b, x1, y1, x2, y2])
                
                # Convert to tensor
                roi_boxes = torch.tensor(roi_boxes, device=final_features.device, dtype=torch.float32)
                
                # Extract with ROI align
                raw_tokens = (
                    roi_align(
                        final_features,
                        boxes=roi_boxes,
                        output_size=(1, 1),
                        spatial_scale=(1 / 8),
                        aligned=True,
                    )
                    .squeeze(-1)
                    .squeeze(-1)
                )
                
                # Project to hidden_dim immediately after extraction
                projected_tokens = self.exemplar_proj(raw_tokens)
                all_exemplar_tokens.append(projected_tokens)
                
                # Clean up
                del roi_boxes, raw_tokens
            
            # Process empty batches
            for b in range(bs):
                if b >= len(all_exemplar_tokens):
                    all_exemplar_tokens.append(torch.zeros((0, self.hidden_dim), 
                                                    device=final_features.device))
            
            # Combine into expected format
            exemplar_tokens = []
            for b in range(bs):
                if len(all_exemplar_tokens[b]) == 0:
                    exemplar_tokens.append(torch.zeros((0, self.hidden_dim), 
                                                device=final_features.device))
                else:
                    exemplar_tokens.append(all_exemplar_tokens[b])
            
            # Stack if all batches have the same number of exemplars
            if all(tokens.shape[0] == exemplar_tokens[0].shape[0] for tokens in exemplar_tokens):
                exemplar_tokens = torch.stack(exemplar_tokens)
            
            if self.profiler:
                self.profiler.checkpoint("extract_exemplars_complete")
            
            return exemplar_tokens

    def add_exemplar_tokens(self, tokenized, text_dict, exemplar_tokens, labels):
        """Add exemplar tokens to text inputs - UNCHANGED"""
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
    def forward(self, samples, exemplars, labels, targets=None, **kwargs):
        # Wrap existing forward with memory management
        if self.pool_manager is not None:
            with self.pool_manager.limited_scope(max_gb=7.0, name="groundingdino_forward"):
                return self._forward_impl(samples, exemplars, labels, targets, **kwargs)
        else:
            return self._forward_impl(samples, exemplars, labels, targets, **kwargs)
        
    def _forward_impl(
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
        """Forward pass with patch processing, memory optimization and profiling"""
        if self.profiler:
            self.profiler.checkpoint("forward_start")
        
        # Ensure clean start
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            
        if targets is None:
            captions = kw["captions"]
        else:
            captions = [t["caption"] for t in targets]

        # Process text encodings
        if self.profiler:
            with self.profiler.profile_section("text_encoding"):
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

                bert_output = self.bert(**tokenized_for_encoder)

                encoded_text = self.feat_map(bert_output["last_hidden_state"])
                text_token_mask = tokenized.attention_mask.bool()

                if encoded_text.shape[1] > self.max_text_len:
                    encoded_text = encoded_text[:, : self.max_text_len, :]
                    text_token_mask = text_token_mask[:, : self.max_text_len]
                    position_ids = position_ids[:, : self.max_text_len]
                    text_self_attention_masks = text_self_attention_masks[
                        :, : self.max_text_len, : self.max_text_len
                    ]

                text_dict = {
                    "encoded_text": encoded_text,
                    "text_token_mask": text_token_mask,
                    "position_ids": position_ids,
                    "text_self_attention_masks": text_self_attention_masks,
                }
        else:
            # Same code without profiling section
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

            bert_output = self.bert(**tokenized_for_encoder)

            encoded_text = self.feat_map(bert_output["last_hidden_state"])
            text_token_mask = tokenized.attention_mask.bool()

            if encoded_text.shape[1] > self.max_text_len:
                encoded_text = encoded_text[:, : self.max_text_len, :]
                text_token_mask = text_token_mask[:, : self.max_text_len]
                position_ids = position_ids[:, : self.max_text_len]
                text_self_attention_masks = text_self_attention_masks[
                    :, : self.max_text_len, : self.max_text_len
                ]

            text_dict = {
                "encoded_text": encoded_text,
                "text_token_mask": text_token_mask,
                "position_ids": position_ids,
                "text_self_attention_masks": text_self_attention_masks,
            }

        if isinstance(samples, (list, torch.Tensor)):
            samples = nested_tensor_from_tensor_list(samples)

        # Process image features through patch processing
        if not cropped:
            if self.profiler:
                with self.profiler.profile_section("patch_processing"):
                    srcs, masks, poss, final_features = self.process_patches(samples)
            else:
                srcs, masks, poss, final_features = self.process_patches(samples)
            
            # Extract exemplar tokens if needed
            exemplar_tokens = None
            if exemplars and len(exemplars[0]) > 0:
                exemplar_tokens = self.extract_exemplars(final_features, exemplars)
            
            # Clean up final_features after use
            del final_features
            #aggressive_memory_cleanup()
            
            if self.profiler:
                self.profiler.checkpoint("patch_processing_complete")
        else:
            # Handle cropped case (unchanged from original)
            features, poss = self.backbone(samples)
            
            # Convert dict to list if needed
            if isinstance(features, dict):
                features = [features[i] for i in sorted(features.keys())]
            
            # Process exemplars with cropped approach
            num_exemplars = exemplars[0].shape[0] if exemplars and len(exemplars) > 0 else 0
            if num_exemplars > 0:
                # [Cropped exemplar processing code remains unchanged]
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
                features_exemp, _ = self.backbone(exemp_imgs)
                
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
                
                # Project to hidden dim
                if exemplar_tokens.shape[-1] != self.hidden_dim:
                    exemplar_tokens = self.exemplar_proj(exemplar_tokens)
    
                # Stack to match batch size
                exemplar_tokens = torch.stack([exemplar_tokens] * bs)
                
                # Clean up
                del exemp_imgs, features_exemp, feat
                #aggressive_memory_cleanup()
            else:
                exemplar_tokens = None
            
            # Process features through input projections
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
            
            # Clean up
            del features
            #aggressive_memory_cleanup()

        # Add exemplars to text if available
        if exemplar_tokens is not None:
            text_dict = self.add_exemplar_tokens(
                tokenized, text_dict, exemplar_tokens, labels
            )
            
            # Clean up
            del exemplar_tokens
            #aggressive_memory_cleanup()
            
            if self.profiler:
                self.profiler.checkpoint("exemplars_added")

        # Process through transformer
        if self.profiler:
            with self.profiler.profile_section("transformer"):
                input_query_bbox = input_query_label = attn_mask = dn_meta = None
                hs, reference, hs_enc, ref_enc, init_box_proposal = self.transformer(
                    srcs, masks, input_query_bbox, poss, input_query_label, attn_mask, text_dict
                )
        else:
            input_query_bbox = input_query_label = attn_mask = dn_meta = None
            hs, reference, hs_enc, ref_enc, init_box_proposal = self.transformer(
                srcs, masks, input_query_bbox, poss, input_query_label, attn_mask, text_dict
            )
        
        # Clean up srcs, masks, poss after using them
        del srcs, masks, poss
        #aggressive_memory_cleanup()

        # Deformable-detr-like anchor update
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

        if self.profiler:
            self.profiler.checkpoint("forward_complete")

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


# Add this import at the top of your file
from memory_pool_manager import CUDAMemoryPoolManager, MemoryManagedGroundingDINO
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

# @MODULE_BUILD_FUNCS.registe_with_name(module_name="groundingdino")
# def build_groundingdino(args):
#     device = torch.device(args.device)
#     backbone = build_backbone(args)
#     transformer = build_transformer(args)

#     dn_labelbook_size = args.dn_labelbook_size
#     dec_pred_bbox_embed_share = args.dec_pred_bbox_embed_share
#     sub_sentence_present = args.sub_sentence_present

#     model = GroundingDINO(
#         backbone,
#         transformer,
#         num_queries=args.num_queries,
#         aux_loss=args.aux_loss,
#         iter_update=True,
#         query_dim=4,
#         num_feature_levels=args.num_feature_levels,
#         nheads=args.nheads,
#         dec_pred_bbox_embed_share=dec_pred_bbox_embed_share,
#         two_stage_type=args.two_stage_type,
#         two_stage_bbox_embed_share=args.two_stage_bbox_embed_share,
#         two_stage_class_embed_share=args.two_stage_class_embed_share,
#         num_patterns=args.num_patterns,
#         dn_number=0,
#         dn_box_noise_scale=args.dn_box_noise_scale,
#         dn_label_noise_ratio=args.dn_label_noise_ratio,
#         dn_labelbook_size=dn_labelbook_size,
#         text_encoder_type=args.text_encoder_type,
#         sub_sentence_present=sub_sentence_present,
#         max_text_len=args.max_text_len,
#     )

#     # ============= ADD MEMORY MANAGEMENT HERE =============
#     # Option 1: Always enable memory management (recommended)
#     if torch.cuda.is_available():
#         # Initialize pool manager (singleton, so safe to call multiple times)
#         pool_manager = CUDAMemoryPoolManager(
#             max_memory_gb=7.5,  # Safe for RTX 2080 Ti
#             device=device.index if device.type == 'cuda' else 0,
#             enable_async=True,
#             debug=getattr(args, 'debug_memory', False)  # Optional debug flag
#         )
        
#         # Wrap model with memory management
#         model = MemoryManagedGroundingDINO(model, pool_manager)
#         print("[GroundingDINO] Memory management enabled (9.5GB limit)")
    
#     # Option 2: Make it configurable via args (if you want control)
#     # if getattr(args, 'enable_memory_management', True) and torch.cuda.is_available():
#     #     pool_manager = CUDAMemoryPoolManager(
#     #         max_memory_gb=getattr(args, 'max_memory_gb', 9.5),
#     #         device=device.index if device.type == 'cuda' else 0,
#     #         enable_async=True,
#     #         debug=getattr(args, 'debug_memory', False)
#     #     )
#     #     model = MemoryManagedGroundingDINO(model, pool_manager)
#     #     print(f"[GroundingDINO] Memory management enabled ({pool_manager.max_memory_gb}GB limit)")
#     # ======================================================

#     matcher = build_matcher(args)

#     # prepare weight dict
#     weight_dict = {'loss_ce': args.cls_loss_coef, 'loss_bbox': args.bbox_loss_coef}
#     weight_dict['loss_giou'] = args.giou_loss_coef
#     clean_weight_dict_wo_dn = copy.deepcopy(weight_dict)

#     clean_weight_dict = copy.deepcopy(weight_dict)

#     # TODO this is a hack
#     if args.aux_loss:
#         aux_weight_dict = {}
#         for i in range(args.dec_layers - 1):
#             aux_weight_dict.update({k + f'_{i}': v for k, v in clean_weight_dict.items()})
#         weight_dict.update(aux_weight_dict)

#     if args.two_stage_type != 'no':
#         interm_weight_dict = {}
#         try:
#             no_interm_box_loss = args.no_interm_box_loss
#         except:
#             no_interm_box_loss = False
#         _coeff_weight_dict = {
#             'loss_ce': 1.0,
#             'loss_bbox': 1.0 if not no_interm_box_loss else 0.0,
#             'loss_giou': 1.0 if not no_interm_box_loss else 0.0,
#         }
#         try:
#             interm_loss_coef = args.interm_loss_coef
#         except:
#             interm_loss_coef = 1.0
#         interm_weight_dict.update({k + f'_interm': v * interm_loss_coef * _coeff_weight_dict[k] for k, v in clean_weight_dict_wo_dn.items()})
#         weight_dict.update(interm_weight_dict)

#     losses = ['labels', 'boxes']

#     criterion = SetCriterion(matcher=matcher, weight_dict=weight_dict,
#                              focal_alpha=args.focal_alpha, focal_gamma=args.focal_gamma,losses=losses
#                              )
#     criterion.to(device)
#     postprocessors = {'bbox': PostProcess(num_select=args.num_select  , text_encoder_type=args.text_encoder_type,nms_iou_threshold=args.nms_iou_threshold,args=args)}

#     return model, criterion, postprocessors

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
        #     #("beg:", beg, "end:", end)
        #     #("token_positive:", tokens_positive)
        #     # #("beg_pos:", beg_pos, "end_pos:", end_pos)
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

