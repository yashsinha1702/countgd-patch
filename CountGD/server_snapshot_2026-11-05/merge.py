import argparse
import torch
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def clean_state_dict(state_dict):
    """Remove 'module.' prefix from state dict keys if present"""
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    return new_state_dict

def merge_checkpoints(current_ckpt_path, pretrained_ckpt_path, output_ckpt_path, components_to_load):
    """
    Merge weights from two checkpoint files:
    1. Current training checkpoint for most layers
    2. Pretrained checkpoint for specified components (backbone, BERT, etc.)
    """
    logger.info(f"Loading current checkpoint from: {current_ckpt_path}")
    current_ckpt = torch.load(current_ckpt_path, map_location="cpu")
    current_state_dict = current_ckpt["model"] if "model" in current_ckpt else current_ckpt
    
    logger.info(f"Loading pretrained components from: {pretrained_ckpt_path}")
    pretrained_ckpt = torch.load(pretrained_ckpt_path, map_location="cpu")
    pretrained_state_dict = pretrained_ckpt["model"] if "model" in pretrained_ckpt else pretrained_ckpt
    
    # Clean state dicts if needed
    current_state_dict = clean_state_dict(current_state_dict)
    pretrained_state_dict = clean_state_dict(pretrained_state_dict)
    
    # Create merged state dict
    merged_state_dict = {}
    
    # First, add all keys from current checkpoint
    current_keys_count = 0
    for k, v in current_state_dict.items():
        merged_state_dict[k] = v
        current_keys_count += 1
    
    # Then, override or add components from pretrained checkpoint
    pretrained_keys_count = 0
    pretrained_component_counts = {comp: 0 for comp in components_to_load}
    
    for k, v in pretrained_state_dict.items():
        for comp in components_to_load:
            if k.startswith(comp + '.'):
                merged_state_dict[k] = v
                pretrained_keys_count += 1
                pretrained_component_counts[comp] += 1
                break
    
    # Log statistics
    logger.info(f"Kept {current_keys_count} keys from current checkpoint")
    logger.info(f"Added/replaced {pretrained_keys_count} keys from pretrained checkpoint")
    for comp, count in pretrained_component_counts.items():
        logger.info(f"  - {comp}: {count} keys")
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(os.path.abspath(output_ckpt_path)), exist_ok=True)
    
    # Save the merged checkpoint
    logger.info(f"Saving merged checkpoint to: {output_ckpt_path}")
    torch.save({"model": merged_state_dict}, output_ckpt_path)
    logger.info(f"Successfully saved merged checkpoint with {len(merged_state_dict)} total keys")
    
    return merged_state_dict

def main():
    parser = argparse.ArgumentParser(description="Merge two checkpoint files for model training")
    parser.add_argument("--current_ckpt", required=True, help="Path to current training checkpoint")
    parser.add_argument("--pretrained_ckpt", required=True, help="Path to pretrained components checkpoint")
    parser.add_argument("--output_ckpt", required=True, help="Path to save the merged checkpoint")
    parser.add_argument("--components", nargs='+', default=['backbone', 'bert', 'feat_map'],
                        help="Components to load from pretrained checkpoint")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    
    args = parser.parse_args()
    
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    
    merge_checkpoints(
        args.current_ckpt,
        args.pretrained_ckpt,
        args.output_ckpt,
        args.components
    )

if __name__ == "__main__":
    main()