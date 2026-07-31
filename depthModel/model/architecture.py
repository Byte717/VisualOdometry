import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------
# STAGE 1: Feature Extraction (The Shallow CNN)
# ---------------------------------------------------------
class FeatureExtractor(nn.Module):
    def __init__(self, in_channels=3, out_channels=64):
        super(FeatureExtractor, self).__init__()
        # A lightweight series of convolutions to extract edges and textures
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, out_channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        return x # Output shape: [Batch, 64, Height, Width]


# ---------------------------------------------------------
# STAGE 2: The Motion Engine (Cost Volume Generation)
# ---------------------------------------------------------
class CostVolumeLayer(nn.Module):
    def __init__(self, max_displacement=4):
        super(CostVolumeLayer, self).__init__()
        self.max_disp = max_displacement
        # The search window size (e.g., if max_disp=4, window is 9x9 = 81 channels)
        self.out_channels = (2 * max_displacement + 1) ** 2

    def forward(self, f1, f2):
        """
        f1, f2: Feature maps from Frame i and Frame i+j
        Computes the dot product correlation over a local search window.
        """
        B, C, H, W = f1.shape
        
        # Pad f2 so we can shift it easily without going out of bounds
        f2_padded = F.pad(f2, (self.max_disp, self.max_disp, self.max_disp, self.max_disp))
        
        cost_volume = []
        
        # Slide f2 over f1 and calculate the dot product at each offset
        for dy in range(2 * self.max_disp + 1):
            for dx in range(2 * self.max_disp + 1):
                # Extract the shifted version of f2
                f2_shifted = f2_padded[:, :, dy:dy+H, dx:dx+W]
                
                # Calculate the dot product (correlation) across the channel dimension
                # and maintain the dimension to stack later
                correlation = torch.sum(f1 * f2_shifted, dim=1, keepdim=True)
                cost_volume.append(correlation)
                
        # Stack all 81 correlation maps into a single 3D tensor
        # Output shape: [Batch, 81, Height, Width]
        return torch.cat(cost_volume, dim=1)


# ---------------------------------------------------------
# STAGE 3 & 4: The Deep Context CNN & Depth Probability Head
# ---------------------------------------------------------
class DepthDecoder(nn.Module):
    def __init__(self, feature_channels=64, cv_channels=81, num_bins=64):
        super(DepthDecoder, self).__init__()
        
        # Input channels = Visual Context (64) + Motion Context (81)
        in_channels = feature_channels + cv_channels
        
        # The Main Deep CNN (simplified encoder-decoder representation)
        self.conv1 = nn.Conv2d(in_channels, 128, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        
        # The Probability Head (M(f,d))
        self.depth_head = nn.Conv2d(64, num_bins, kernel_size=3, padding=1)

    def forward(self, f1, cost_volume):
        # Fuse the visual features from Frame i with the Cost Volume
        x = torch.cat([f1, cost_volume], dim=1)
        
        # Process through the deep network to synthesize geometry
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        
        # Generate raw depth bin scores
        raw_bins = self.depth_head(x) # Shape: [Batch, num_bins, Height, Width]
        
        # Apply Softmax across the channel dimension (dim=1) to create probabilities
        # This is exactly M(f,d)
        M_fd = F.softmax(raw_bins, dim=1) 
        
        return M_fd


# ---------------------------------------------------------
# THE FULL PIPELINE: Tying it all together
# ---------------------------------------------------------
class MotionDepthNetwork(nn.Module):
    def __init__(self, num_depth_bins=64, max_displacement=4):
        super(MotionDepthNetwork, self).__init__()
        self.feature_extractor = FeatureExtractor(in_channels=3, out_channels=64)
        self.cost_volume_layer = CostVolumeLayer(max_displacement=max_displacement)
        
        cv_channels = self.cost_volume_layer.out_channels
        self.decoder = DepthDecoder(feature_channels=64, cv_channels=cv_channels, num_bins=num_depth_bins)

    def forward(self, frame_i, frame_j):
        """
        frame_i: The current frame (from batch B_k)
        frame_j: The future/past frame (smeared target)
        """
        # 1. Extract Features
        f_i = self.feature_extractor(frame_i)
        f_j = self.feature_extractor(frame_j)
        
        # 2. Build Cost Volume (The "Mathematical Smear")
        cost_volume = self.cost_volume_layer(f_i, f_j)
        
        # 3 & 4. Decode into M(f,d)
        M_fd = self.decoder(f_i, cost_volume)
        
        return M_fd
