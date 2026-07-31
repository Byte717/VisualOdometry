import torch
from architecture import MotionDepthNetwork
if __name__ == "__main__":
    # Define our parameters
    BATCH_SIZE = 2
    CHANNELS = 3
    HEIGHT, WIDTH = 256, 256
    NUM_BINS = 64 # e.g., representing 0.5m to 32.5m in 0.5m increments
    
    # Initialize the architecture
    # Pushing to GPU if available for maximum speed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MotionDepthNetwork(num_depth_bins=NUM_BINS, max_displacement=4).to(device)
    
    # Simulate two consecutive frames (i and i+j)
    frame_i = torch.randn(BATCH_SIZE, CHANNELS, HEIGHT, WIDTH).to(device)
    frame_j = torch.randn(BATCH_SIZE, CHANNELS, HEIGHT, WIDTH).to(device)
    
    # ---- INFERENCE (REALLY FAST) ----
    # 1. Forward Pass
    M_fd = model(frame_i, frame_j)
    
    print(f"M(f,d) Output Shape: {M_fd.shape}") 
    # Expected: [2, 64, 256, 256] -> [Batch, Bins, Height, Width]
    
    # 2. Extracting the single depth map (Expected Value)
    # Create an array of our actual distance values to multiply against the probabilities
    bin_values = torch.arange(1, NUM_BINS + 1, dtype=torch.float32).view(1, NUM_BINS, 1, 1).to(device)
    
    # Multiply the probability by the distance value and sum across the bin dimension
    final_depth_map = torch.sum(M_fd * bin_values, dim=1)
    
    print(f"Final Depth Map Shape: {final_depth_map.shape}")
    # Expected: [2, 256, 256] -> [Batch, Height, Width]
