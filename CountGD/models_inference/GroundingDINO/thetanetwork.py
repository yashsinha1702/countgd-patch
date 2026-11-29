class PatchGDModule(nn.Module):
    def __init__(self, hidden_dim, patch_size=200, image_size=600):
        super().__init__()
        self.patch_size = patch_size
        self.image_size = image_size
        self.hidden_dim = hidden_dim
        
        # Feature projection
        self.feat_proj = nn.Linear(1024, 256)
        
        # CNN-based Theta Network for Z-space processing
        self.theta_network = CNNThetaNetwork(hidden_dim)
        
    def get_patch_grid(self, H, W, min_size=32):
        """Compute adaptive patch grid based on image size"""

        h_patches = max(1, min(3, H // min_size))
        w_patches = max(1, min(3, W // min_size))
        
        # Calculate patch sizes
        patch_h = H // h_patches
        patch_w = W // w_patches
        
        return h_patches, w_patches, patch_h, patch_w
    
    def forward(self, samples, backbone):
        B, C, H, W = samples.tensors.shape
        device = samples.tensors.device

        h_patches, w_patches, patch_h, patch_w = self.get_patch_grid(H, W)
        
    
        Z = torch.zeros(B, 256, h_patches, w_patches, device=device)
        
        with torch.cuda.amp.autocast():
            for h_idx in range(h_patches):
                for w_idx in range(w_patches):
               
                    h_start = h_idx * patch_h
                    w_start = w_idx * patch_w
                    h_end = min(h_start + patch_h, H)
                    w_end = min(w_start + patch_w, W)
                    
               
                    if h_end - h_start < 32 or w_end - w_start < 32:
                        h_end = min(h_start + 32, H)
                        w_end = min(w_start + 32, W)
                    
               
                    patch = samples.tensors[..., h_start:h_end, w_start:w_end]
                    patch_mask = samples.mask[..., h_start:h_end, w_start:w_end]
                    
                   
                    if patch.shape[2] < 32 or patch.shape[3] < 32:
                        target_h = max(32, patch.shape[2])
                        target_w = max(32, patch.shape[3])
                        patch = F.interpolate(patch, size=(target_h, target_w), 
                                           mode='bilinear', align_corners=True)
                        patch_mask = F.interpolate(patch_mask[None].float(), 
                                                 size=(target_h, target_w))[0].bool()
                    
                    patch_nested = NestedTensor(patch, patch_mask)
                    
                    # Process through backbone
                    patch_feats, _ = backbone(patch_nested)
                    feat = patch_feats[-1].tensors
                    feat = F.adaptive_avg_pool2d(feat, 1).squeeze(-1).squeeze(-1)
                    feat = self.feat_proj(feat)
                    
                    # Store in Z
                    Z[:, :, h_idx, w_idx] = feat
                    
                    del patch_feats, feat, patch_nested
                    torch.cuda.empty_cache()
            
            # Process Z through CNN Theta Network for better counting accuracy
            global_features = self.theta_network(Z)
        
        return global_features


class CNNThetaNetwork(nn.Module):
    """CNN-based Theta Network for processing Z-space features"""
    def __init__(self, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.conv_layers = nn.Sequential(
         
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
          
            nn.Conv2d(256, 256, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
           
            nn.Conv2d(256, 512, kernel_size=1)
        )
        
     
        self.global_context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
      
        self.final_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
    
    @torch.cuda.amp.autocast()
    def forward(self, Z):
        """
        Process Z-space features using CNN
        Args:
            Z: Tensor of shape [B, 256, h_patches, w_patches]
        Returns:
            global_features: Tensor of shape [B, hidden_dim]
        """
   
        features = self.conv_layers(Z)
        
      
        global_features = self.global_context(features)
        
       
        global_features = self.final_proj(global_features)
        
        return global_features