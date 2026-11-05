from torch.cuda import memory
from torch.cuda import _memory_viz as viz

# If the HTML didn't save earlier, just run:
#viz.save_html("cuda_mem_epoch.json", "cuda_mem_epoch.html")

# OR if that fails (older PyTorch versions sometimes do), use:
viz.trace_plot("cuda_mem_epoch.json", "cuda_mem_epoch.html")

# json_path = "/DATA/yash22590/CountGD/cuda_mem_epoch.json"
# html_path = "/DATA/yash22590/CountGD/cuda_mem_epoch.html"

# viz.trace_plot(json_path, html_path)
# print(f"Saved HTML to {html_path}")

# import torch

# if torch.cuda.is_available():
#     num_devices = torch.cuda.device_count()
#     print(f"Total CUDA devices: {num_devices}")

#     for i in range(num_devices):
#         print(f"Device {i}: {torch.cuda.get_device_name(i)}")
#         print(f"  Capability: {torch.cuda.get_device_capability(i)}")
#         print(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
# else:
#     print("No CUDA devices available")

