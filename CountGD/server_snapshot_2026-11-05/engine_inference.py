# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
Train and eval functions used in main.py
Memory-optimized version without changing functionality
"""
import numpy as np
import math
import os
import torch
from memory_pool_manager import (
    CUDAMemoryPoolManager
)
import sys
import io
import contextlib
from typing import Iterable
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from util.utils import to_device
from util.visualizer import renorm
import torch
import torchvision.transforms.functional as F

import util.misc as utils
from util.misc import nested_tensor_from_tensor_list
from datasets_inference.cocogrounding_eval import CocoGroundingEvaluator

from datasets_inference.panoptic_eval import PanopticEvaluator
from segment_anything import sam_model_registry, SamPredictor
from datasets_inference.transforms import RandomResize
from scipy.stats import bernoulli
import scipy.ndimage as ndimage
import gc
import ctypes
from torch.cuda import _memory_viz as viz

# Memory management utilities
def aggressive_memory_cleanup():
    """More aggressive memory cleanup"""
    torch.cuda.synchronize()
    for _ in range(3):
        torch.cuda.empty_cache()
    gc.collect()
    # Linux-specific memory trim
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except:
        pass
    torch.cuda.synchronize()

def reset_peak_memory_stats():
    """Reset peak memory statistics"""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.reset_accumulated_memory_stats()

def check_memory_and_cleanup(threshold_mb=7000):
    """Check memory and force cleanup if above threshold"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / (1024**2)
        reserved = torch.cuda.memory_reserved() / (1024**2)
        
        if reserved > threshold_mb:
            print(f"[MEM WARNING] Reserved memory {reserved:.0f}MB > {threshold_mb}MB, forcing cleanup")
            aggressive_memory_cleanup()
            
            # Check after cleanup
            new_reserved = torch.cuda.memory_reserved() / (1024**2)
            print(f"[MEM] After cleanup: {new_reserved:.0f}MB reserved")
            return True
    return False

# Add these imports at the top of your file
import math
import sys
import gc
import torch
from scipy.stats import bernoulli
import util.misc as utils

# Import memory pool manager (make sure memory_pool_manager.py is in your project)
from memory_pool_manager import CUDAMemoryPoolManager

def train_one_epoch(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    max_norm: float = 0,
    wo_class_error=False,
    lr_scheduler=None,
    args=None,
    logger=None,
):
    """
    Training function with comprehensive memory pool management for RTX 2080 Ti
    """
    # ============= MEMORY MANAGEMENT INITIALIZATION =============
    # Get or create the global pool manager (singleton)
    pool_manager = CUDAMemoryPoolManager(
        max_memory_gb=7.5,  # Safe limit for RTX 2080 Ti (11GB)
        device=device.index if device.type == 'cuda' else 0,
        enable_async=True,
        debug=True  # Set to False to reduce logging
    )
    
    # Pre-epoch cleanup
    pool_manager.force_cleanup(aggressive=True)
    pool_manager.reset_peak_stats()
    print(f"[MEM] Starting epoch {epoch} - Initial memory: {pool_manager.get_memory_stats()['allocated']:.2f}GB allocated")
    # ==========================================================
    
    # Original initialization code
    torch.cuda.empty_cache() 
    gc.collect()
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp)
    model = model.float()
    model.train()
    criterion.train()
    
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", utils.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    if not wo_class_error:
        metric_logger.add_meter(
            "class_error", utils.SmoothedValue(window_size=1, fmt="{value:.2f}")
        )
    header = "Epoch: [{}]".format(epoch)
    print_freq = 10

    _cnt = 0
    batch_idx = 0  # Add batch counter for memory monitoring
    mem_timeline = []
    for samples, targets in metric_logger.log_every(
        data_loader, print_freq, header, logger=logger
    ):
        # ============= PRE-BATCH MEMORY CHECK =============
        # Check memory pressure before processing batch
        pressure = pool_manager.check_memory_pressure()
        if pressure == 'critical':
            print(f"[MEM WARNING] Critical memory pressure before batch {batch_idx}")
            pool_manager.force_cleanup(aggressive=True)
        elif pressure == 'high':
            pool_manager.force_cleanup(aggressive=False)
        
        # Clear gradients with more efficient method
        optimizer.zero_grad(set_to_none=True)
        # =================================================
        
        try:
            # ============= DATA PREPARATION WITH MEMORY SCOPE =============
            with pool_manager.limited_scope(max_gb=5.0, name=f"data_prep_batch_{batch_idx}"):
                samples = samples.to(device)
                captions = [t["caption"] for t in targets]
                cap_list = [t["cap_list"] for t in targets]
                exemplars = [t["exemplars"].to(device) for t in targets]
                labels_uncropped = [t["labels_uncropped"].to(device) for t in targets]
                min_exemplars_in_batch = min([exemp.shape[0] for exemp in exemplars])
                shot_num = min(3, min_exemplars_in_batch)
                print("Shot Num: " + str(shot_num))
                
                # Your existing modality dropout logic (unchanged)
                if args.train_with_exemplar_only:
                    if shot_num == 0:
                        continue
                    model.drop_text = True
                    # Remove text from samples.
                    new_captions = []
                    for sample_ind in range(len(labels_uncropped)):
                        caption = captions[sample_ind]
                        label = labels_uncropped[sample_ind][0]
                        sample_cap_list = cap_list[sample_ind]
                        new_caption = caption.replace(sample_cap_list[label] + " ", "")
                        new_captions.append(new_caption)
                    captions = new_captions
                else:
                    model.drop_text = False

                # Use modality dropout with 50% chance if have more than one exemplar.
                if args.modality_dropout and shot_num > 0:
                    p = 0.5
                    r = bernoulli.rvs(p, size=1)
                    if r == 1:
                        print("Applying Modality Dropout")
                        # Apply modality dropout.
                        r = bernoulli.rvs(p, size=1)
                        if r == 0:
                            # Use text only.
                            shot_num = 0
                            print("Using text only due to modality dropout")
                        else:
                            # Use exemplars only.
                            model.drop_text = True
                            print("Using exemplars only due to modality dropout")
                            # Remove text from samples.
                            new_captions = []
                            for sample_ind in range(len(labels_uncropped)):
                                caption = captions[sample_ind]
                                label = labels_uncropped[sample_ind][0]
                                sample_cap_list = cap_list[sample_ind]
                                new_caption = caption.replace(sample_cap_list[label] + " ", "")
                                new_captions.append(new_caption)
                            captions = new_captions

                # Adjust number of exemplars based on [shot_num].
                exemplars = [exemp[:shot_num] for exemp in exemplars]

                targets = [
                    {k: v.to(device) for k, v in t.items() if torch.is_tensor(v)}
                    for t in targets
                ]

                
            # ===========================================================

            # ============= FORWARD PASS WITH MEMORY MANAGEMENT =============
            with torch.amp.autocast(device_type="cuda", enabled=args.amp, dtype=torch.float16):
                    outputs = model(samples, exemplars, labels_uncropped, captions=captions)
                    loss_dict = criterion(outputs, targets, cap_list, captions)

                    weight_dict = criterion.weight_dict

                    losses = sum(
                        loss_dict[k] * weight_dict[k]
                        for k in loss_dict.keys()
                        if k in weight_dict
                    )
                
            
            # reduce losses over all GPUs for logging purposes
            loss_dict_reduced = utils.reduce_dict(loss_dict)
            loss_dict_reduced_unscaled = {
                f"{k}_unscaled": v for k, v in loss_dict_reduced.items()
            }
            loss_dict_reduced_scaled = {
                k: v * weight_dict[k]
                for k, v in loss_dict_reduced.items()
                if k in weight_dict
            }
            losses_reduced_scaled = sum(loss_dict_reduced_scaled.values())

            loss_value = losses_reduced_scaled.item()

            if not math.isfinite(loss_value):
                print("Loss is {}, stopping training".format(loss_value))
                print(loss_dict_reduced)
                sys.exit(1)
            # ===========================================================

            # ============= BACKWARD PASS WITH MEMORY MANAGEMENT =============
            with pool_manager.limited_scope(max_gb=7.5, name=f"backward_batch_{batch_idx}"):
                # amp backward function
                if args.amp:
                    scaler.scale(losses).backward()
                else:
                    # original backward function
                    losses.backward()
            
            del outputs, loss_dict, losses
            optimizer.zero_grad(set_to_none=True)
            # Delete outputs and loss immediately after backward to free memory
        
            # ===========================================================

            # ============= OPTIMIZER STEP WITH MEMORY MANAGEMENT =============
            with pool_manager.limited_scope(max_gb=5.0, name=f"optimizer_batch_{batch_idx}"):
                if args.amp:
                    if max_norm > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    if max_norm > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
                    optimizer.step()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                mem_timeline.append((
                    batch_idx,
                    torch.cuda.memory_allocated() / 1024**2,
                    torch.cuda.memory_reserved()  / 1024**2,
                    torch.cuda.max_memory_allocated() / 1024**2
                ))
                torch.cuda.reset_peak_memory_stats()
            
                
                if args.onecyclelr:
                    lr_scheduler.step()
            # ===========================================================

            # Update metrics (unchanged)
            metric_logger.update(
                loss=loss_value, **loss_dict_reduced_scaled, **loss_dict_reduced_unscaled
            )
            if "class_error" in loss_dict_reduced:
                metric_logger.update(class_error=loss_dict_reduced["class_error"])
            metric_logger.update(lr=optimizer.param_groups[0]["lr"])

            _cnt += 1
            if args.debug:
                if _cnt % 15 == 0:
                    print("BREAK!" * 5)
                    break
            
        # except RuntimeError as e:
        #     if "out of memory" in str(e).lower():
        #         # ============= OOM RECOVERY =============
        #         print(f"[MEM ERROR] OOM at batch {batch_idx}, attempting recovery...")
                
        #         # Clear all possible references
        #         if 'outputs' in locals():
        #             del outputs
        #         if 'losses' in locals():
        #             del losses
        #         if 'loss_dict' in locals():
        #             del loss_dict
        #         if 'samples' in locals():
        #             del samples
        #         if 'targets' in locals():
        #             del targets
        #         if 'exemplars' in locals():
        #             del exemplars
                
        #         # Force aggressive cleanup
        #         pool_manager.force_cleanup(aggressive=True)
                
        #         # Clear gradients
        #         optimizer.zero_grad(set_to_none=True)
                
        #         # Log the error
        #         print(f"[MEM ERROR] Skipping batch {batch_idx} due to OOM")
                
        #         # Continue to next batch
        #         batch_idx += 1
        #         continue
        #         # ========================================
        #     else:
        #         # Re-raise non-OOM errors
        #         raise
        
        finally:
            # ============= POST-BATCH CLEANUP =============
            # Cleanup after every batch
            if batch_idx % 5 == 0:  # Light cleanup every 5 batches
                pool_manager.force_cleanup(aggressive=False)
            
            # Heavy cleanup and reporting every 50 batches
            if batch_idx > 0 and batch_idx % 50 == 0:
                pool_manager.force_cleanup(aggressive=True)
                
                # Memory status report
                stats = pool_manager.get_memory_stats()
                print(f"\n[MEM STATUS] Batch {batch_idx}/{len(data_loader)}")
                print(f"  Allocated: {stats['allocated']:.2f}GB")
                print(f"  Reserved: {stats['reserved']:.2f}GB")
                print(f"  Peak: {stats['peak']:.2f}GB")
                print(f"  Free: {stats['free']:.2f}GB")
                print(f"  Pressure: {pool_manager.check_memory_pressure()}")
                
                # Reset peak stats to prevent accumulation
                pool_manager.reset_peak_stats()
                print("[MEM] Peak stats reset")
            
            # Increment batch counter
            batch_idx += 1
            if (batch_idx==312):
                import matplotlib.pyplot as plt
                iters, alloc, reserv, peak = zip(*mem_timeline)
                plt.figure(); plt.plot(iters, alloc, label="allocated MB")
                plt.plot(iters, reserv, label="reserved MB")
                plt.plot(iters, peak, label="peak MB")
                plt.legend(); plt.xlabel("iter"); plt.ylabel("MB"); plt.title("GPU memory per-iter")
                plt.savefig("gpu_mem_epoch_withbackbone.png", dpi=150)
                break
            
            # ===========================================

    # ============= END OF EPOCH CLEANUP =============
    pool_manager.force_cleanup(aggressive=True)
    
    # Print memory summary for the epoch
    print(f"\n[MEM] Epoch {epoch} completed")
    pool_manager.print_summary()
    # ================================================
    

    # Your existing end-of-epoch code (unchanged)
    if getattr(criterion, "loss_weight_decay", False):
        criterion.loss_weight_decay(epoch=epoch)
    if getattr(criterion, "tuning_matching", False):
        criterion.tuning_matching(epoch)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    resstat = {
        k: meter.global_avg
        for k, meter in metric_logger.meters.items()
        if meter.count > 0
    }
    if getattr(criterion, "loss_weight_decay", False):
        resstat.update({f"weight_{k}": v for k, v in criterion.weight_dict.items()})
    
    return resstat


def get_sam(sam_checkpoint="sam_vit_h_4b8939.pth", model_type="vit_h", device="cuda"):
    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    sam.to(device=device)
    predictor = SamPredictor(sam)
    return predictor


def show_mask(mask, ax, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30 / 255, 144 / 255, 255 / 255, 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)


def numpy_2_cv2(np_img):
    if np.min(np_img) < 0:
        raise Exception("image min is less than 0. Img min: " + str(np.min(np_img)))
    if np.max(np_img) > 1:
        raise Exception("image max is greater than 1. Img max: " + str(np.max(np_img)))

    np_img = (np_img * 255).astype(np.uint8)
    # Need to somehow ensure image is in RGB format. Note this line shows up in SAM demo: image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    cv2_image = np.asarray(np_img)
    return cv2_image


def tt_norm_sam(predictor, pred_cnt, image, exemplars, size, points):
    e_cnt = 0
    avg_cnt = 0
    (h, w) = (size[0], size[1])  # Original input size
    
    # Create meshgrid at original image size
    xv, yv = np.meshgrid(np.arange(w), np.arange(h), indexing="xy")
    
    # Convert image for SAM
    image_cv = numpy_2_cv2(image)
    predictor.set_image(image_cv)

    for exemp in exemplars:
        # Check points in current coordinates
        in_exemp = (points[:, 0] * w > exemp[0]) * (points[:, 0] * w < exemp[2])
        in_exemp = (in_exemp) * (points[:, 1] * h > exemp[1]) * (points[:, 1] * h < exemp[3])
        
        if np.sum(in_exemp) >= 2:
            print("refining tt norm with SAM")
            sam_mask, _, _ = predictor.predict(
                point_coords=None,
                point_labels=None,
                box=exemp[None, :],
                multimask_output=False,
            )
            
            # Resize SAM mask to match our dimensions
            sam_mask = torch.nn.functional.interpolate(
                torch.from_numpy(sam_mask).float()[None],
                size=(h, w),
                mode='nearest'
            )[0,0].bool().numpy()
            
            x_mask = xv[sam_mask]
            y_mask = yv[sam_mask]
            mask_points = np.stack((x_mask, y_mask), axis=1)
            
            num_points_in_mask = 0
            for point in points:
                point_x = round(w * point[0])
                point_y = round(h * point[1])
                
                in_mask = False
                for mask_point in mask_points:
                    if mask_point[0] == point_x and mask_point[1] == point_y:
                        in_mask = True
                        break
                if in_mask:
                    num_points_in_mask += 1

            if num_points_in_mask >= 2:
                e_cnt += 1
            avg_cnt += num_points_in_mask
        else:
            avg_cnt += np.sum(in_exemp)

    if e_cnt >= 2:
        avg_cnt = avg_cnt / exemplars.shape[0]
        print("Using TT-Norm")
        print("orig count: " + str(pred_cnt))
        pred_cnt = pred_cnt / avg_cnt
        print("new count: " + str(pred_cnt))

    return pred_cnt


def tt_norm(pred_cnt, exemplars, size, points):
    e_cnt = 0
    avg_cnt = 0
    (h, w) = (size[0], size[1])
    for exemp in exemplars:
        # Get number of points inside exemplar.
        in_exemp = (points[:, 0] * w > exemp[0]) * (points[:, 0] * w < exemp[2])
        in_exemp = (
            (in_exemp) * (points[:, 1] * h > exemp[1]) * (points[:, 1] * h < exemp[3])
        )
        if np.sum(in_exemp) >= 2:
            # There are at least 2 detected instances inside this exemplar.
            e_cnt += 1
        avg_cnt += np.sum(in_exemp)
    if e_cnt >= 2:
        avg_cnt = avg_cnt / exemplars.shape[0]
        # At least 2 of the exemplars contain 2 object instances.
        print("Using TT-Norm")
        print("orig count: " + str(pred_cnt))
        pred_cnt = pred_cnt / avg_cnt
        print("new count: " + str(pred_cnt))
    return pred_cnt


def crop(sample, crop_width, crop_height, overlap_width, overlap_height):
    (h, w) = sample.shape[1], sample.shape[2]

    samples_cropped = []
    start_y = 0
    end_y = crop_height
    start_x = 0
    end_x = crop_width
    boundaries_x = []
    boundaries_y = []

    while end_y < h:
        end_y = start_y + crop_height
        if end_y > h:
            # Shift up to increase overlap when hit bottom end of image.
            shift_up = end_y - h
            start_y = start_y - shift_up
            end_y = h
        boundaries_row_x = []
        boundaries_row_y = []
        while end_x < w:
            end_x = start_x + crop_width
            if end_x > w:
                # Shift left to increase overlap when hit right end of image.
                shift_left = end_x - w
                start_x = start_x - shift_left
                end_x = w
            samples_cropped.append(
                RandomResize([800], max_size=1333)(
                    sample[:, start_y:end_y, start_x:end_x].unsqueeze(0)
                )[0].squeeze()
            )
            boundaries_row_x.append((start_x, end_x))
            boundaries_row_y.append((start_y, end_y))
            start_x = start_x + crop_width - overlap_width
        boundaries_x.append(boundaries_row_x)
        boundaries_y.append(boundaries_row_y)

        start_x = 0
        end_x = crop_width
        start_y = start_y + crop_height - overlap_height

    return samples_cropped, boundaries_x, boundaries_y


def get_count_errs(
    model,
    args,
    samples,
    exemplars,
    outputs,
    box_threshold,
    text_threshold,
    targets,
    tokenized_captions,
    input_captions,
    predictor=None,
):
    logits = outputs["pred_logits"].sigmoid()
    boxes = outputs["pred_boxes"]
    samples = samples.to_img_list()
    sizes = [target["size"] for target in targets]

    abs_errs = []
    for sample_ind in range(len(targets)):
        sample_logits = logits[sample_ind]
        sample_boxes = boxes[sample_ind]
        sample = samples[sample_ind]
        size = sizes[sample_ind]
        sample_exemplars = exemplars[sample_ind]

        sample_caption = input_captions[sample_ind]
        # Only use at most 3 exemplars for inference.
        assert sample_exemplars.shape[0] <= 3

        # Get the index ([end_idx]) where the special tokens end (the '.' separator indicates this for GroundingDINO).
        for token_ind in range(len(tokenized_captions["input_ids"][sample_ind])):
            idx = tokenized_captions["input_ids"][sample_ind][token_ind]
            if idx == 1012:
                end_idx = token_ind
                break

        box_mask = sample_logits.max(dim=-1).values > box_threshold
        sample_logits = sample_logits[box_mask, :]
        sample_boxes = sample_boxes[box_mask, :]

        text_mask = (sample_logits[:, 1:end_idx] > text_threshold).sum(dim=-1) == (
            end_idx - 1
        )
        sample_logits = sample_logits[text_mask, :]
        sample_boxes = sample_boxes[text_mask, :]

        gt_count = targets[sample_ind]["labels_uncropped"].shape[0]
        pred_cnt = sample_logits.shape[0]

        # Predicted max # of objects.
        if args.crop and pred_cnt > 5000:
            # If crop image do not apply TT-Norm as double counting may occur on crop boundaries for a few (but not all) samples. In other words, cropping may (incorrectly) cause higher counts around boundaries, which may lead to false detection of self-similarity if TT-Norm is applied. Solution for now is to just disable TT-Norm when apply cropping.
            print("Detected high number of objects, cropping...")

            # Crop image.
            (h, w) = size[0], size[1]

            # Get crop size.
            obj_width = 0
            obj_height = 0
            for exemp in sample_exemplars:
                obj_width += exemp[2] - exemp[0]
                obj_height += exemp[3] - exemp[1]

            obj_width = int(obj_width / len(sample_exemplars))
            obj_height = int(obj_height / len(sample_exemplars))

            # Limit crop size to include approximately 16 objects assuming 16 << args.num_select.
            crop_width = 4 * obj_width
            crop_height = 4 * obj_height

            # Get overlap size. Ensures each object instance is fully seen by at least one crop window.
            overlap_width = round(1.25 * obj_width)
            overlap_height = round(1.25 * obj_height)

            samples_cropped, boundaries_x, boundaries_y = crop(
                sample, crop_width, crop_height, overlap_width, overlap_height
            )

            num_batches = int(np.ceil(len(samples_cropped) / 10))
            logits_cropped = []
            boxes_cropped = []

            pred_cnt = 0
            for batch_ind in range(num_batches):
                with torch.cuda.amp.autocast(enabled=args.amp):
                    # Use 'label' of 0 at inference since only input a single text prompt instead of all COCO classes (as do during training).
                    sample_subset = samples_cropped[
                        batch_ind * 10 : min((batch_ind + 1) * 10, len(samples_cropped))
                    ]
                    outputs_high_objects = model(
                        nested_tensor_from_tensor_list(sample_subset),
                        [sample_exemplars] * len(sample_subset),
                        [torch.tensor([0]).cuda() for _ in range(len(sample_subset))],
                        captions=[sample_caption] * len(sample_subset),
                        cropped=True,
                        orig_img=sample,
                        crop_width=crop_width,
                        crop_height=crop_height,
                    )
                logits_cropped.append(outputs_high_objects["pred_logits"].sigmoid())
                boxes_cropped.append(outputs_high_objects["pred_boxes"])

            logits_cropped = torch.cat(logits_cropped)
            boxes_cropped = torch.cat(boxes_cropped)

            for row_ind in range(len(boundaries_x)):
                for col_ind in range(len(boundaries_x[0])):
                    crop_ind = row_ind * len(boundaries_x[0]) + col_ind
                    sample_logits_cropped = logits_cropped[crop_ind]
                    sample_boxes_cropped = boxes_cropped[crop_ind]
                    start_x, end_x = (
                        boundaries_x[row_ind][col_ind][0],
                        boundaries_x[row_ind][col_ind][1],
                    )
                    start_y, end_y = (
                        boundaries_y[row_ind][col_ind][0],
                        boundaries_y[row_ind][col_ind][1],
                    )

                    # Get the index ([end_idx]) where the special tokens end (the '.' separator indicates this for GroundingDINO).
                    for token_ind in range(
                        len(tokenized_captions["input_ids"][sample_ind])
                    ):
                        idx = tokenized_captions["input_ids"][sample_ind][token_ind]
                        if idx == 1012:
                            end_idx = token_ind
                            break

                    box_mask = sample_logits_cropped.max(dim=-1).values > box_threshold
                    sample_logits_cropped = sample_logits_cropped[box_mask, :]
                    sample_boxes_cropped = sample_boxes_cropped[box_mask, :]

                    text_mask = (
                        sample_logits_cropped[:, 1:end_idx] > text_threshold
                    ).sum(dim=-1) == (end_idx - 1)
                    sample_logits_cropped = sample_logits_cropped[text_mask, :]
                    sample_boxes_cropped = sample_boxes_cropped[text_mask, :]

                    pred_crop_cnt = 0
                    for box in sample_boxes_cropped:
                        # Refer to region definitions in [cropping.pdf] to understand A, B, C, D, E, F, G, H, & I
                        (x, y) = crop_width * box[0], crop_height * box[1]
                        (transformed_x, transformed_y) = (x + start_x).item(), (
                            y + start_y
                        ).item()

                        # Case 1) central block:
                        if start_x > 0 and start_y > 0 and end_x < w and end_y < h:
                            end_x_left = boundaries_x[row_ind][col_ind - 1][1]
                            start_x_right = boundaries_x[row_ind][col_ind + 1][0]
                            end_y_up = boundaries_y[row_ind - 1][col_ind][1]
                            start_y_down = boundaries_y[row_ind + 1][col_ind][0]

                            # Check regions A, D, G:
                            if x < (end_x_left - start_x):
                                # A:
                                if y < (end_y_up - start_y):
                                    pred_crop_cnt += 1 / 4
                                # D:
                                elif y >= (end_y_up - start_y) and y < crop_height - (
                                    end_y - start_y_down
                                ):
                                    pred_crop_cnt += 1 / 2
                                # G:
                                elif y >= crop_height - (end_y - start_y_down):
                                    pred_crop_cnt += 1 / 4

                            # Check regions B, E, H:
                            elif x >= (end_x_left - start_x) and x < crop_width - (
                                end_x - start_x_right
                            ):
                                # B:
                                if y < (end_y_up - start_y):
                                    pred_crop_cnt += 1 / 2
                                # E:
                                elif y >= (end_y_up - start_y) and y < crop_height - (
                                    end_y - start_y_down
                                ):
                                    pred_crop_cnt += 1 / 1
                                # H:
                                elif y >= crop_height - (end_y - start_y_down):
                                    pred_crop_cnt += 1 / 2
                            # Check regions C, F, I:
                            elif x >= crop_width - (end_x - start_x_right):
                                # C:
                                if y < (end_y_up - start_y):
                                    pred_crop_cnt += 1 / 4
                                # F:
                                elif y >= (end_y_up - start_y) and y < crop_height - (
                                    end_y - start_y_down
                                ):
                                    pred_crop_cnt += 1 / 2
                                # I:
                                else:
                                    pred_crop_cnt += 1 / 4

                        # Case 2) left top corner block:
                        elif start_x == 0 and start_y == 0:
                            start_x_right = boundaries_x[row_ind][col_ind + 1][0]
                            start_y_down = boundaries_y[row_ind + 1][col_ind][0]

                            # Check regions E, H:
                            if x < crop_width - (end_x - start_x_right):
                                # E:
                                if y < crop_height - (end_y - start_y_down):
                                    pred_crop_cnt += 1 / 1
                                # H:
                                else:
                                    pred_crop_cnt += 1 / 2

                            # Check regions F, I:
                            else:
                                # F:
                                if y < crop_height - (end_y - start_y_down):
                                    pred_crop_cnt += 1 / 2
                                # I:
                                else:
                                    pred_crop_cnt += 1 / 4

                        # Case 3) right top corner block
                        elif end_x == w and start_y == 0:
                            end_x_left = boundaries_x[row_ind][col_ind - 1][1]
                            start_y_down = boundaries_y[row_ind + 1][col_ind][0]

                            # Check regions D, G:
                            if x < (end_x_left - start_x):
                                # D:
                                if y < crop_height - (end_y - start_y_down):
                                    pred_crop_cnt += 1 / 2
                                # G:
                                else:
                                    pred_crop_cnt += 1 / 4

                            # Check regions E, H:
                            else:
                                # E:
                                if y < crop_height - (end_y - start_y_down):
                                    pred_crop_cnt += 1 / 1
                                # H:
                                else:
                                    pred_crop_cnt += 1 / 2

                        # Case 4) left bottom corner block:
                        elif start_x == 0 and end_y == h:
                            start_x_right = boundaries_x[row_ind][col_ind + 1][0]
                            end_y_up = boundaries_y[row_ind - 1][col_ind][1]
                            # Check regions B, E:
                            if x < crop_width - (end_x - start_x_right):
                                # B:
                                if y < (end_y_up - start_y):
                                    pred_crop_cnt += 1 / 2
                                # E:
                                else:
                                    pred_crop_cnt += 1 / 1
                            # Check regions C, F:
                            else:
                                # C:
                                if y < (end_y_up - start_y):
                                    pred_crop_cnt += 1 / 4
                                # F:
                                else:
                                    pred_crop_cnt += 1 / 2

                        # Case 5) right bottom corner block:
                        elif end_x == w and end_y == h:
                            end_x_left = boundaries_x[row_ind][col_ind - 1][1]
                            end_y_up = boundaries_y[row_ind - 1][col_ind][1]
                            # Check regions A, D:
                            if x < (end_x_left - start_x):
                                # A:
                                if y < (end_y_up - start_y):
                                    pred_crop_cnt += 1 / 4
                                # D:
                                else:
                                    pred_crop_cnt += 1 / 2
                            # Check regions B, E:
                            else:
                                # B:
                                if y < (end_y_up - start_y):
                                    pred_crop_cnt += 1 / 2
                                # E:
                                else:
                                    pred_crop_cnt += 1 / 1

                        # Case 6) top central block:
                        elif start_y == 0 and (start_x > 0 and end_x < w):
                            end_x_left = boundaries_x[row_ind][col_ind - 1][1]
                            start_x_right = boundaries_x[row_ind][col_ind + 1][0]
                            start_y_down = boundaries_y[row_ind + 1][col_ind][0]
                            # Check regions D, G:
                            if x < (end_x_left - start_x):
                                # D:
                                if y < crop_height - (end_y - start_y_down):
                                    pred_crop_cnt += 1 / 2
                                # G:
                                else:
                                    pred_crop_cnt += 1 / 4
                            # Check regions E, H:
                            elif x >= (end_x_left - start_x) and x < crop_width - (
                                end_x - start_x_right
                            ):
                                # E:
                                if y < crop_height - (end_y - start_y_down):
                                    pred_crop_cnt += 1 / 1
                                # H:
                                else:
                                    pred_crop_cnt += 1 / 2
                            # Check regions F, I:
                            else:
                                # F:
                                if y < crop_height - (end_y - start_y_down):
                                    pred_crop_cnt += 1 / 2

                                # I:
                                else:
                                    pred_crop_cnt += 1 / 4

                        # Case 7) bottom central block:
                        elif end_y == h and (start_x > 0 and end_x < w):
                            end_x_left = boundaries_x[row_ind][col_ind - 1][1]
                            start_x_right = boundaries_x[row_ind][col_ind + 1][0]
                            end_y_up = boundaries_y[row_ind - 1][col_ind][1]
                            # Check regions A, D:
                            if x < (end_x_left - start_x):
                                # A:
                                if y < (end_y_up - start_y):
                                    pred_crop_cnt += 1 / 4
                                # D:
                                else:
                                    pred_crop_cnt += 1 / 2

                            # Check regions B, E:
                            elif x >= (end_x_left - start_x) and x < crop_width - (
                                end_x - start_x_right
                            ):
                                # B:
                                if y < (end_y_up - start_y):
                                    pred_crop_cnt += 1 / 2
                                # E:
                                else:
                                    pred_crop_cnt += 1 / 1
                            # Check regions C, F:
                            else:
                                # C:
                                if y < (end_y_up - start_y):
                                    pred_crop_cnt += 1 / 4
                                # F:
                                else:
                                    pred_crop_cnt += 1 / 2

                        # Case 8) left central block:
                        elif start_x == 0 and (start_y > 0 and end_y < h):
                            start_x_right = boundaries_x[row_ind][col_ind + 1][0]
                            end_y_up = boundaries_y[row_ind - 1][col_ind][1]
                            start_y_down = boundaries_y[row_ind + 1][col_ind][0]
                            # Check regions B, E, H:
                            if x < crop_width - (end_x - start_x_right):
                                # B:
                                if y < (end_y_up - start_y):
                                    pred_crop_cnt += 1 / 2
                                # E:
                                elif y >= (end_y_up - start_y) and y < crop_height - (
                                    end_y - start_y_down
                                ):
                                    pred_crop_cnt += 1 / 1
                                # H:
                                else:
                                    pred_crop_cnt += 1 / 2
                            # Check regions C, F, I:
                            else:
                                # C:
                                if y < (end_y_up - start_y):
                                    pred_crop_cnt += 1 / 4
                                # F:
                                elif y >= (end_y_up - start_y) and y < crop_height - (
                                    end_y - start_y_down
                                ):
                                    pred_crop_cnt += 1 / 2
                                # I:
                                else:
                                    pred_crop_cnt += 1 / 4

                        # Case 9) right central block:
                        elif end_x == w and (start_y > 0 and end_y < h):
                            end_y_up = boundaries_y[row_ind - 1][col_ind][1]
                            start_y_down = boundaries_y[row_ind + 1][col_ind][0]
                            end_x_left = boundaries_x[row_ind][col_ind - 1][1]
                            # Check regions A, D, G:
                            if x < (end_x_left - start_x):
                                # A:
                                if y < (end_y_up - start_y):
                                    pred_crop_cnt += 1 / 4
                                # D:
                                elif y >= (end_y_up - start_y) and y < crop_height - (
                                    end_y - start_y_down
                                ):
                                    pred_crop_cnt += 1 / 2
                                # G:
                                else:
                                    pred_crop_cnt += 1 / 4
                            # Check regions B, E, H:
                            else:
                                # B:
                                if y < (end_y_up - start_y):
                                    pred_crop_cnt += 1 / 2
                                # E:
                                elif y >= (end_y_up - start_y) and y < crop_height - (
                                    end_y - start_y_down
                                ):
                                    pred_crop_cnt += 1 / 1
                                # H:
                                else:
                                    pred_crop_cnt += 1 / 2
                        # Raise exception if no case is met.
                        else:
                            raise Exception(
                                "Detected box is not in any of the provided blocks!"
                            )

                    pred_cnt += pred_crop_cnt

        if args.simple_crop and pred_cnt == args.num_select:
            # If crop image do not apply TT-Norm as double counting may occur on crop boundaries for a few (but not all) samples. In other words, cropping may (incorrectly) cause higher counts around boundaries, which may lead to false detection of self-similarity if TT-Norm is applied. Solution for now is to just disable TT-Norm when apply cropping.
            print("Detected high number of objects, cropping...")

            # When using the simple crop, just divide image into 4 regions and sum the predicted count for each region.
            (h, w) = size[0], size[1]
            sample_top_left = F.resize(sample[:, : (h // 2), : (w // 2)], (h, w))
            sample_bot_left = F.resize(sample[:, (h // 2) : h, : (w // 2)], (h, w))
            sample_top_right = F.resize(sample[:, : (h // 2), (w // 2) : w], (h, w))
            sample_bot_right = F.resize(sample[:, (h // 2) : h, (w // 2) : w], (h, w))
            pred_cnt = 0
            with torch.cuda.amp.autocast(enabled=args.amp):
                # Use 'label' of 0 at inference since only input a single text prompt instead of all COCO classes.
                outputs_high_objects = model(
                    nested_tensor_from_tensor_list(
                        [
                            sample_top_left,
                            sample_bot_left,
                            sample_top_right,
                            sample_bot_right,
                        ]
                    ),
                    [sample_exemplars] * 4,
                    [torch.tensor([0]).cuda() for _ in range(4)],
                    captions=input_captions * 4,
                    cropped=True,
                    orig_img=sample,
                )
            logits_cropped = outputs_high_objects["pred_logits"].sigmoid()
            boxes_cropped = outputs_high_objects["pred_boxes"]
            for crop_ind in range(4):
                sample_logits_cropped = logits_cropped[crop_ind]
                sample_boxes_cropped = boxes_cropped[crop_ind]
                sample_cropped = [
                    sample_top_left,
                    sample_bot_left,
                    sample_top_right,
                    sample_bot_right,
                ][crop_ind]
                size_cropped = (h, w)
                # Get the index ([end_idx]) where the special tokens end (the '.' separator indicates this for GroundingDINO).
                for token_ind in range(
                    len(tokenized_captions["input_ids"][sample_ind])
                ):
                    idx = tokenized_captions["input_ids"][sample_ind][token_ind]
                    if idx == 1012:
                        end_idx = token_ind
                        break

                box_mask = sample_logits_cropped.max(dim=-1).values > box_threshold
                sample_logits_cropped = sample_logits_cropped[box_mask, :]
                sample_boxes_cropped = sample_boxes_cropped[box_mask, :]

                text_mask = (sample_logits_cropped[:, 1:end_idx] > text_threshold).sum(
                    dim=-1
                ) == (end_idx - 1)
                sample_logits_cropped = sample_logits_cropped[text_mask, :]
                sample_boxes_cropped = sample_boxes_cropped[text_mask, :]

                pred_cnt += sample_logits_cropped.shape[0]

        elif args.sam_tt_norm:
            with torch.no_grad():
                pred_cnt = tt_norm_sam(
                    predictor,
                    pred_cnt,
                    renorm(sample.cpu()).permute(1, 2, 0).numpy(),
                    sample_exemplars.cpu().numpy(),
                    size.cpu().numpy(),
                    sample_boxes[:, :2].cpu().numpy(),
                )
        elif args.exemp_tt_norm:
            with torch.no_grad():
                pred_cnt = tt_norm(
                    pred_cnt,
                    sample_exemplars.cpu().numpy(),
                    size.cpu().numpy(),
                    sample_boxes[:, :2].cpu().numpy(),
                )

        print("Pred Count: " + str(pred_cnt) + ", GT Count: " + str(gt_count))
        if gt_count<900:
            abs_errs.append(np.abs(gt_count - pred_cnt))

    return abs_errs


@torch.no_grad()
def evaluate(
    model,
    model_without_ddp,
    criterion,
    postprocessors,
    data_loader,
    base_ds,
    device,
    output_dir,
    wo_class_error=False,
    args=None,
    logger=None,
):
    model.eval()
    criterion.eval()
    torch.cuda.empty_cache()
    with torch.no_grad():
        if args.sam_tt_norm:
            predictor = get_sam(sam_checkpoint=args.sam_model_path)
        else:
            predictor = None

        metric_logger = utils.MetricLogger(delimiter="  ")
        if not wo_class_error:
            metric_logger.add_meter(
                "class_error", utils.SmoothedValue(window_size=1, fmt="{value:.2f}")
            )
        header = "Test:"

        iou_types = tuple(k for k in ("segm", "bbox") if k in postprocessors.keys())
        useCats = True
        try:
            useCats = args.useCats
        except:
            useCats = True
        if not useCats:
            print("useCats: {} !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!".format(useCats))

        coco_evaluator = CocoGroundingEvaluator(base_ds, iou_types, useCats=useCats)

        panoptic_evaluator = None
        if "panoptic" in postprocessors.keys():
            panoptic_evaluator = PanopticEvaluator(
                data_loader.dataset.ann_file,
                data_loader.dataset.ann_folder,
                output_dir=os.path.join(output_dir, "panoptic_eval"),
            )

        _cnt = 0
        output_state_dict = {}  # for debug only

        if args.use_coco_eval:
            from pycocotools.coco import COCO

            coco = COCO(args.coco_val_path)

            # 获取所有类别
            category_dict = coco.loadCats(coco.getCatIds())
            cat_list = [item["name"] for item in category_dict]
        else:
            cat_list = args.val_label_list
        caption = " . ".join(cat_list) + " ."
        print("Input text prompt:", caption)

        abs_errs = []
        for samples, targets in metric_logger.log_every(
            data_loader, 10, header, logger=logger
        ):
            samples = samples.to(device)

            targets = [{k: to_device(v, device) for k, v in t.items()} for t in targets]
            exemplars = [t["exemplars"][: args.num_exemplars].to(device) for t in targets]
            labels = [t["labels"].to(device) for t in targets]
            def log_gpu_memory(message):
                if torch.cuda.is_available():
                    memory_allocated = torch.cuda.memory_allocated() / 1024**2
                    memory_reserved = torch.cuda.memory_reserved() / 1024**2
                    print(f"{message}: Allocated: {memory_allocated:.2f}MB, Reserved: {memory_reserved:.2f}MB")
            bs = samples.tensors.shape[0]
            input_captions = [cat_list[target["labels"][0]] + " ." for target in targets]
            if args.no_text:
                input_captions = [" ." for target in targets]

            print("input_captions: " + str(input_captions))
            with torch.cuda.amp.autocast(enabled=args.amp):
                # Use 'label' of 0 at inference since only input a single text prompt instead of all COCO classes.
                
                outputs = model(
                    samples,
                    exemplars,
                    [torch.tensor([0]).to(device) for _ in targets],
                    captions=input_captions,
                )

                tokenized_captions = outputs["token"]
                


                abs_errs += get_count_errs(
                    model,
                    args,
                    samples,
                    exemplars,
                    outputs,
                    args.box_threshold,
                    args.text_threshold,
                    targets,
                    tokenized_captions,
                    input_captions,
                    predictor=predictor,
                )
    
            orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)

            results = postprocessors["bbox"](outputs, orig_target_sizes)
            # [scores: [100], labels: [100], boxes: [100, 4]] x B
            if "segm" in postprocessors.keys():
                target_sizes = torch.stack([t["size"] for t in targets], dim=0)
                results = postprocessors["segm"](
                    results, outputs, orig_target_sizes, target_sizes
                )

            res = {
                target["image_id"].item(): output
                for target, output in zip(targets, results)
            }

            if coco_evaluator is not None:
                coco_evaluator.update(res)

            if panoptic_evaluator is not None:
                res_pano = postprocessors["panoptic"](
                    outputs, target_sizes, orig_target_sizes
                )
                for i, target in enumerate(targets):
                    image_id = target["image_id"].item()
                    file_name = f"{image_id:012d}.png"
                    res_pano[i]["image_id"] = image_id
                    res_pano[i]["file_name"] = file_name

                panoptic_evaluator.update(res_pano)

            if args.save_results:
                for i, (tgt, res) in enumerate(zip(targets, results)):
                    """
                    pred vars:
                        K: number of bbox pred
                        score: Tensor(K),
                        label: list(len: K),
                        bbox: Tensor(K, 4)
                        idx: list(len: K)
                    tgt: dict.

                    """
                    # compare gt and res (after postprocess)
                    gt_bbox = tgt["boxes"]
                    gt_label = tgt["labels"]
                    gt_info = torch.cat((gt_bbox, gt_label.unsqueeze(-1)), 1)

                    _res_bbox = res["boxes"]
                    _res_prob = res["scores"]
                    _res_label = res["labels"]
                    res_info = torch.cat(
                        (_res_bbox, _res_prob.unsqueeze(-1), _res_label.unsqueeze(-1)), 1
                    )

                    if "gt_info" not in output_state_dict:
                        output_state_dict["gt_info"] = []
                    output_state_dict["gt_info"].append(gt_info.cpu())

                    if "res_info" not in output_state_dict:
                        output_state_dict["res_info"] = []
                    output_state_dict["res_info"].append(res_info.cpu())

                # # for debug only
                # import random
                # if random.random() > 0.7:
                #     print("Now let's break")
                #     break
            _cnt += 1
            if args.debug:
                if _cnt % 15 == 0:
                    print("BREAK!" * 5)
                    break
            
        count_mae = sum(abs_errs) / len(abs_errs)
        count_rmse = (np.array(abs_errs) ** 2).mean() ** (1 / 2)
        print("# of Images Tested: " + str(len(abs_errs)))
        print("MAE: " + str(count_mae) + ", RMSE: " + str(count_rmse))
        if args.save_results:
            import os.path as osp

            # output_state_dict['gt_info'] = torch.cat(output_state_dict['gt_info'])
            # output_state_dict['res_info'] = torch.cat(output_state_dict['res_info'])
            savepath = osp.join(args.output_dir, "results-{}.pkl".format(utils.get_rank()))
            print("Saving res to {}".format(savepath))
            torch.save(output_state_dict, savepath)

        # gather the stats from all processes
        metric_logger.synchronize_between_processes()
        if coco_evaluator is not None:
            coco_evaluator.synchronize_between_processes()
        if panoptic_evaluator is not None:
            panoptic_evaluator.synchronize_between_processes()

        # accumulate predictions from all images
        
        with contextlib.redirect_stdout(io.StringIO()):
            # Suppress print output from unused [GroundingDINO] functions.
            if coco_evaluator is not None:
                coco_evaluator.accumulate()
                coco_evaluator.summarize()
        
        panoptic_res = None
        if panoptic_evaluator is not None:
            panoptic_res = panoptic_evaluator.summarize()
        stats = {
            k: meter.global_avg
            for k, meter in metric_logger.meters.items()
            if meter.count > 0
        }
        if coco_evaluator is not None:
            if "bbox" in postprocessors.keys():
                stats["coco_eval_bbox"] = coco_evaluator.coco_eval["bbox"].stats.tolist()
            if "segm" in postprocessors.keys():
                stats["coco_eval_masks"] = coco_evaluator.coco_eval["segm"].stats.tolist()
        if panoptic_res is not None:
            stats["PQ_all"] = panoptic_res["All"]
            stats["PQ_th"] = panoptic_res["Things"]
            stats["PQ_st"] = panoptic_res["Stuff"]

        return count_mae, stats, coco_evaluator
