# memory_pool_manager.py
"""
Complete CUDA Memory Pool Solution for RTX 2080 Ti (11GB)
Compatible with PyTorch 2.4.1 and CUDA 11.8
"""

import torch
import gc
import os
import time
from contextlib import contextmanager
from typing import Optional, Dict, Any, Callable
import functools
import warnings

# ================== CORE MEMORY POOL MANAGER ==================

class CUDAMemoryPoolManager:
    """
    Advanced CUDA memory pool manager with comprehensive control
    Designed for RTX 2080 Ti with 11GB memory
    """
    
    _instance = None  # Singleton instance
    
    def __new__(cls, *args, **kwargs):
        """Singleton pattern to ensure one manager per process"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, 
                 max_memory_gb: float = 9.5,
                 device: int = 0,
                 enable_async: bool = True,
                 debug: bool = True):
        """
        Initialize memory pool manager
        
        Args:
            max_memory_gb: Maximum memory in GB (9.5GB safe for 11GB GPU)
            device: CUDA device index
            enable_async: Use cudaMallocAsync backend
            debug: Enable debug logging
        """
        # Skip if already initialized
        if hasattr(self, '_initialized'):
            return
            
        self.device = device
        self.max_memory_gb = max_memory_gb
        self.max_memory_bytes = int(max_memory_gb * 1024**3)
        self.enable_async = enable_async
        self.debug = debug
        self._initialized = False
        
        # Memory thresholds for RTX 2080 Ti
        self.thresholds = {
            'critical': 10.0,    # 10GB - near maximum
            'high': 9.0,         # 9GB - needs attention
            'target': 7.0,       # 7GB - comfortable operating
            'low': 5.0           # 5GB - plenty of headroom
        }
        
        # Statistics tracking
        self.stats = {
            'peak_memory': 0,
            'oom_recoveries': 0,
            'forced_cleanups': 0,
            'total_allocated': 0
        }
        
        #self._setup_environment()
        self._initialize_pool()
        self._initialized = True
    
    def _setup_environment(self):
        """Configure environment for optimal memory management"""
        if self.enable_async:
            # Use CUDA async allocator for better memory management
            config = (
                'backend:cudaMallocAsync,'
                'max_split_size_mb:32,'
                'expandable_segments:False,'
                'garbage_collection_threshold:0.2,'
                'release_threshold_mb:512'  # Release when 512MB unused
            )
        else:
            # Fallback to native allocator with strict settings
            config = (
                'max_split_size_mb:128,'
                'expandable_segments:False,'
                'garbage_collection_threshold:0.2,'
                'roundup_power2_divisions:16'
            )
        
        #os.environ['PYTORCH_CUDA_ALLOC_CONF'] = config
        
        if self.debug:
            print(f"[MEM POOL] Environment configured:")
            print(f"  - Backend: {'cudaMallocAsync' if self.enable_async else 'native'}")
            print(f"  - Max memory: {self.max_memory_gb}GB")
            print(f"  - Device: cuda:{self.device}")
    
    def _initialize_pool(self):
        """Initialize CUDA memory pool with limits"""
        if not torch.cuda.is_available():
            warnings.warn("CUDA not available, memory pool disabled")
            return
        
        try:
            # Set device
            torch.cuda.set_device(self.device)
            
            # Set memory fraction (85% for 2080 Ti)
            fraction = self.max_memory_gb / 11.0  # 11GB total
            torch.cuda.set_per_process_memory_fraction(fraction, self.device)
            
            # Initialize CUDA context
            torch.cuda.init()
            
            # Clear any existing allocations
            self.force_cleanup()
            
            # Warm up allocator with small allocation
            warmup = torch.empty(1, device=f'cuda:{self.device}')
            del warmup
            torch.cuda.synchronize()
            
            if self.debug:
                print(f"[MEM POOL] Initialized successfully")
                print(f"  - Memory fraction: {fraction:.2%}")
                print(f"  - Available: {self.get_available_memory():.2f}GB")
            
        except Exception as e:
            warnings.warn(f"Failed to initialize memory pool: {e}")
    
    def get_memory_stats(self) -> Dict[str, float]:
        """Get current memory statistics in GB"""
        if not torch.cuda.is_available():
            return {}
        
        stats = {
            'allocated': torch.cuda.memory_allocated(self.device) / 1024**3,
            'reserved': torch.cuda.memory_reserved(self.device) / 1024**3,
            'free': (self.max_memory_bytes - torch.cuda.memory_allocated(self.device)) / 1024**3,
            'peak': torch.cuda.max_memory_allocated(self.device) / 1024**3,
        }
        
        # Update tracked peak
        self.stats['peak_memory'] = max(self.stats['peak_memory'], stats['peak'])
        
        return stats
    
    def get_available_memory(self) -> float:
        """Get available memory in GB"""
        stats = self.get_memory_stats()
        return stats.get('free', 0)
    
    def check_memory_pressure(self) -> str:
        """Check current memory pressure level"""
        stats = self.get_memory_stats()
        allocated = stats.get('allocated', 0)
        
        if allocated > self.thresholds['critical']:
            return 'critical'
        elif allocated > self.thresholds['high']:
            return 'high'
        elif allocated > self.thresholds['target']:
            return 'moderate'
        else:
            return 'low'
    
    def force_cleanup(self, aggressive: bool = True):
        """Force memory cleanup"""
        if not torch.cuda.is_available():
            return
        
        start_mem = self.get_memory_stats()
        
        # Synchronize all CUDA operations
        torch.cuda.synchronize(self.device)
        
        # Multiple passes of cache clearing
        passes = 5 if aggressive else 3
        for _ in range(passes):
            torch.cuda.empty_cache()
        
        # Python garbage collection
        for _ in range(2):
            gc.collect()
        
        # Linux memory trim (if available)
        try:
            import ctypes
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim(0)
        except:
            pass
        
        # Final synchronization
        torch.cuda.synchronize(self.device)
        
        end_mem = self.get_memory_stats()
        freed = start_mem['reserved'] - end_mem['reserved']
        
        self.stats['forced_cleanups'] += 1
        
        if self.debug and freed > 0.1:  # Log if freed > 100MB
            print(f"[MEM POOL] Cleanup freed {freed:.2f}GB")
            print(f"  - Allocated: {end_mem['allocated']:.2f}GB")
            print(f"  - Reserved: {end_mem['reserved']:.2f}GB")
    
    @contextmanager
    def limited_scope(self, max_gb: Optional[float] = None, name: str = "operation"):
        """
        Context manager for memory-limited operations
        
        Args:
            max_gb: Maximum memory for this scope
            name: Name for debugging
        """
        if max_gb is None:
            max_gb = self.thresholds['target']
        
        # Check if we need cleanup before operation
        if self.get_memory_stats()['allocated'] > max_gb:
            if self.debug:
                print(f"[MEM POOL] Pre-cleaning for {name}")
            self.force_cleanup()
        
        # Save current memory state
        start_stats = self.get_memory_stats()
        start_time = time.time()
        
        try:
            yield self
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                self.stats['oom_recoveries'] += 1
                if self.debug:
                    print(f"[MEM POOL] OOM in {name}, attempting recovery...")
                
                # Aggressive cleanup
                self.force_cleanup(aggressive=True)
                
                # Reset peak stats
                torch.cuda.reset_peak_memory_stats(self.device)
                
                # Re-raise to let caller handle
                raise
            else:
                raise
        
        finally:
            # Post-operation cleanup if memory increased significantly
            end_stats = self.get_memory_stats()
            memory_increase = end_stats['allocated'] - start_stats['allocated']
            
            if memory_increase > 1.0:  # Increased by > 1GB
                if self.debug:
                    duration = time.time() - start_time
                    print(f"[MEM POOL] {name} completed in {duration:.2f}s")
                    print(f"  - Memory increase: {memory_increase:.2f}GB")
                    print(f"  - Peak: {end_stats['peak']:.2f}GB")
                
                # Cleanup if we're above target threshold
                if end_stats['allocated'] > self.thresholds['target']:
                    self.force_cleanup(aggressive=False)
    
    def optimize_model(self, model: torch.nn.Module):
        """
        Apply memory optimizations to model
        
        Args:
            model: PyTorch model to optimize
        """
        optimizations_applied = []
        
        # 1. Enable gradient checkpointing if available
        if hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable()
            optimizations_applied.append("gradient_checkpointing")
        
        # 2. Enable memory efficient attention
        for name, module in model.named_modules():
            # Flash attention for transformers
            if hasattr(module, 'use_flash_attention'):
                module.use_flash_attention = True
                optimizations_applied.append(f"flash_attention_{name}")
            
            # Memory efficient attention
            if 'attention' in name.lower():
                if hasattr(module, 'set_use_memory_efficient_attention'):
                    module.set_use_memory_efficient_attention(True)
                    optimizations_applied.append(f"efficient_attention_{name}")
        
        # 3. Set model to use less memory for batch norm
        for module in model.modules():
            if isinstance(module, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d)):
                module.track_running_stats = False
                optimizations_applied.append("batch_norm_optimization")
        
        if self.debug and optimizations_applied:
            print(f"[MEM POOL] Model optimizations applied: {len(optimizations_applied)}")
            for opt in optimizations_applied[:5]:  # Show first 5
                print(f"  - {opt}")
        
        return model
    
    def wrap_forward(self, forward_fn: Callable, max_gb: float = 6.5):
        """
        Decorator to wrap model forward pass with memory management
        
        Args:
            forward_fn: Original forward function
            max_gb: Memory limit for forward pass
        """
        @functools.wraps(forward_fn)
        def wrapped_forward(*args, **kwargs):
            with self.limited_scope(max_gb=max_gb, name="forward"):
                return forward_fn(*args, **kwargs)
        return wrapped_forward
    
    def wrap_backward(self, backward_fn: Callable, max_gb: float = 7.5):
        """
        Decorator to wrap backward pass with memory management
        
        Args:
            backward_fn: Original backward function
            max_gb: Memory limit for backward pass
        """
        @functools.wraps(backward_fn)
        def wrapped_backward(*args, **kwargs):
            with self.limited_scope(max_gb=max_gb, name="backward"):
                return backward_fn(*args, **kwargs)
        return wrapped_backward
    
    def reset_peak_stats(self):
        """Reset peak memory statistics"""
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.reset_accumulated_memory_stats(self.device)
    
    def print_summary(self):
        """Print memory management summary"""
        print("\n" + "="*50)
        print("[MEM POOL] Session Summary")
        print("="*50)
        print(f"Peak memory: {self.stats['peak_memory']:.2f}GB")
        print(f"OOM recoveries: {self.stats['oom_recoveries']}")
        print(f"Forced cleanups: {self.stats['forced_cleanups']}")
        
        current = self.get_memory_stats()
        print(f"Current allocated: {current['allocated']:.2f}GB")
        print(f"Current reserved: {current['reserved']:.2f}GB")
        print("="*50)

class MemoryManagedGroundingDINO:
    """
    Wrapper to add memory management to GroundingDINO model
    """
    
    def __init__(self, model, pool_manager: Optional[CUDAMemoryPoolManager] = None):
        """
        Initialize memory-managed model
        
        Args:
            model: Original GroundingDINO model
            pool_manager: Memory pool manager instance
        """
        self.model = model
        self.pool_manager = pool_manager or CUDAMemoryPoolManager()
        
        # Optimize the model
        self.pool_manager.optimize_model(self.model)
        
        # Wrap forward method
        self._wrap_forward()
    
    def _wrap_forward(self):
        """Wrap model forward with memory management"""
        original_forward = self.model.forward
        
        def managed_forward(samples, exemplars, labels, targets=None, **kwargs):
            # Check memory pressure before forward
            pressure = self.pool_manager.check_memory_pressure()
            
            if pressure == 'critical':
                print("[MEM WARNING] Critical memory pressure, forcing cleanup")
                self.pool_manager.force_cleanup(aggressive=True)
            elif pressure == 'high':
                self.pool_manager.force_cleanup(aggressive=False)
            
            # Forward pass with memory limit
            with self.pool_manager.limited_scope(max_gb=7.0, name="model_forward"):
                outputs = original_forward(samples, exemplars, labels, targets, **kwargs)
            
            return outputs
        
        self.model.forward = managed_forward
    
    def __getattr__(self, name):
        """Delegate attribute access to wrapped model"""
        return getattr(self.model, name)
