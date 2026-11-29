import torch
import gc
import time
from contextlib import contextmanager
import tabulate
import numpy as np
import os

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
                f.write(f"CUDA version: {torch.version.cuda}\n")
                f.write(f"GPU: {torch.cuda.get_device_name(0)}\n\n")
                f.write("Checkpoint,Time,Allocated (MB),Reserved (MB),Peak (MB)\n")
        
    def reset_stats(self):
        """Reset peak memory stats"""
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.reset_accumulated_memory_stats()
        gc.collect()
        torch.cuda.empty_cache()
        
    def checkpoint(self, name):
        """Record a memory checkpoint with a name"""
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
        print(f"Checkpoint [{name}]: {allocated:.2f}MB allocated, {reserved:.2f}MB reserved, {peak:.2f}MB peak")
        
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
        return torch.cuda.memory_summary(abbreviated=True)
    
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
            
        # Format for printing
        headers = ["Checkpoint", "Allocated (MB)", "Change (MB)", "Peak (MB)", "Time (s)"]
        rows = []
        for i, cp in enumerate(self.checkpoints):
            time_delta = f"{cp.get('time_delta', 0):.2f}" if i > 0 else "-"
            allocated_delta = f"{cp.get('allocated_delta', 0):.2f}" if i > 0 else "-"
            rows.append([
                cp['name'],
                f"{cp['allocated']:.2f}",
                allocated_delta,
                f"{cp['peak']:.2f}",
                time_delta
            ])
        
        summary_table = tabulate.tabulate(rows, headers=headers, tablefmt="grid")
        print(summary_table)
        
        # Save summary to file
        if self.log_file is not None:
            with open(f"{self.log_file}_summary.txt", 'w') as f:
                f.write(summary_table + "\n\n")
        
        # Identify largest memory increases
        if len(self.checkpoints) > 1:
            deltas = [(i, cp.get('allocated_delta', 0)) for i, cp in enumerate(self.checkpoints) if i > 0]
            top_increases = sorted(deltas, key=lambda x: x[1], reverse=True)[:3]
            
            print("\nLargest memory increases:")
            largest_increases = []
            for idx, delta in top_increases:
                if delta > 0:
                    message = f"  {self.checkpoints[idx]['name']}: +{delta:.2f}MB (from {self.checkpoints[idx-1]['name']})"
                    print(message)
                    largest_increases.append(message)
            
            # Save to file
            if self.log_file is not None and largest_increases:
                with open(f"{self.log_file}_summary.txt", 'a') as f:
                    f.write("\nLargest memory increases:\n")
                    for msg in largest_increases:
                        f.write(msg + "\n")

    @contextmanager
    def profile_section(self, section_name):
        """Context manager to profile a section of code"""
        self.checkpoint(f"{section_name} - start")
        torch.cuda.reset_peak_memory_stats()
        start_time = time.time()
        
        try:
            yield
        finally:
            end_time = time.time()
            duration = end_time - start_time
            peak_during_section = torch.cuda.max_memory_allocated() / (1024 ** 2)
            
            self.checkpoint(f"{section_name} - end")
            print(f"Section [{section_name}] completed in {duration:.2f}s with peak memory: {peak_during_section:.2f}MB")
            
            # Log to file
            if self.log_file is not None:
                with open(f"{self.log_file}_sections.txt", 'a') as f:
                    f.write(f"Section [{section_name}] completed in {duration:.2f}s with peak memory: {peak_during_section:.2f}MB\n")

    def tensor_sizes(self, threshold_mb=10):
        """Print all tensors greater than threshold_mb in size"""
        gc.collect()  # Collect garbage to have accurate counts
        
        print(f"\nLarge Tensors (>{threshold_mb}MB):")
        large_tensors = []
        for obj in gc.get_objects():
            try:
                if torch.is_tensor(obj) and obj.device.type == 'cuda':
                    size_mb = np.prod(obj.size()) * obj.element_size() / (1024**2)
                    if size_mb > threshold_mb:
                        large_tensors.append((obj.shape, obj.dtype, size_mb))
            except:
                pass
        
        if not large_tensors:
            print(f"  No tensors larger than {threshold_mb}MB found")
            return []
            
        tensor_info = []
        for i, (shape, dtype, size_mb) in enumerate(sorted(large_tensors, key=lambda x: x[2], reverse=True)[:10]):
            info = f"  {i+1}. Tensor with shape {shape}, type {dtype}: {size_mb:.2f}MB"
            print(info)
            tensor_info.append(info)
            
        # Log to file
        if self.log_file is not None and tensor_info:
            with open(f"{self.log_file}_tensors.txt", 'a') as f:
                f.write(f"\nLarge Tensors at {time.strftime('%H:%M:%S')} (>{threshold_mb}MB):\n")
                for info in tensor_info:
                    f.write(info + "\n")
            
        return large_tensors

    def log_model_memory(self, model, name="model"):
        """Log memory usage of model parameters and buffers"""
        total_params_mb = 0
        total_buffers_mb = 0
        total_size_mb = 0
        
        # Track parameters by size
        param_sizes = []
        
        for name, param in model.named_parameters():
            param_size_mb = param.numel() * param.element_size() / (1024**2)
            total_params_mb += param_size_mb
            total_size_mb += param_size_mb
            
            if param_size_mb > 1:  # Only log params > 1MB
                param_sizes.append((name, param.shape, param_size_mb))
        
        for name, buffer in model.named_buffers():
            buffer_size_mb = buffer.numel() * buffer.element_size() / (1024**2)
            total_buffers_mb += buffer_size_mb
            total_size_mb += buffer_size_mb
        
        print(f"\nModel Memory Usage:")
        print(f"  Parameters: {total_params_mb:.2f}MB")
        print(f"  Buffers: {total_buffers_mb:.2f}MB")
        print(f"  Total: {total_size_mb:.2f}MB")
        
        # Log largest parameters
        if param_sizes:
            print("\nLargest parameters:")
            for name, shape, size_mb in sorted(param_sizes, key=lambda x: x[2], reverse=True)[:5]:
                print(f"  {name}: {shape}, {size_mb:.2f}MB")
        
        # Log to file
        if self.log_file is not None:
            with open(f"{self.log_file}_model.txt", 'w') as f:
                f.write(f"Model Memory Usage:\n")
                f.write(f"  Parameters: {total_params_mb:.2f}MB\n")
                f.write(f"  Buffers: {total_buffers_mb:.2f}MB\n")
                f.write(f"  Total: {total_size_mb:.2f}MB\n\n")
                
                if param_sizes:
                    f.write("Largest parameters:\n")
                    for name, shape, size_mb in sorted(param_sizes, key=lambda x: x[2], reverse=True)[:10]:
                        f.write(f"  {name}: {shape}, {size_mb:.2f}MB\n")

# Singleton instance for easy access across files
_GLOBAL_PROFILER = None

def get_profiler(detailed=False, log_file=None):
    """Get or create a global profiler instance"""
    global _GLOBAL_PROFILER
    if _GLOBAL_PROFILER is None:
        _GLOBAL_PROFILER = MemoryProfiler(detailed=detailed, log_file=log_file)
    return _GLOBAL_PROFILER