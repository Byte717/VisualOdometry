#!/usr/bin/env sh
# Copy these commands from the project root. They are commented out so this
# file will not start a download or training run if executed directly.

# Download and prepare measured NYU depth for the smaller model. An existing
# NYU cache in the old location is reused without launching the Max model.
# python train/train.py download --dataset nyu

# Train the smaller model and test it on NYU's held-out test images.
# python train/train.py train --dataset nyu
# python train/train.py test --dataset nyu

# Compare against the preserved previous 128-token NYU checkpoint.
# python train/train.py test --dataset nyu --previous-model

# Compare against the preserved 192-token, 16-pixel-patch NYU checkpoint.
# python train/train.py test --dataset nyu --patch16-model

# Fine-tune a cross-patch, image-guided decoder from the saved 16-pixel model.
# It saves a separate checkpoint and automatically loads the existing baseline.
# python train/train.py train --dataset nyu --refine-decoder

# If the current directory is depthModelMax, use this path to the SMALL trainer:
# python ../train/train.py train --dataset nyu --refine-decoder

# Compare both checkpoints on the validation split before using the test set.
# python train/train.py eval --dataset nyu --refine-decoder
# python train/train.py eval --dataset nyu --patch16-model

# Alternatively label images from train/Images/ using the default YOLO teacher.
# python train/train.py train

# Use the larger teacher for your own images and a separate label cache.
# python train/train.py train --teacher-model yolo26x-depth.pt
# python train/train.py eval --teacher-model yolo26x-depth.pt

# Start NYU training using a compatible 8-pixel-patch, 192-token checkpoint.
# The optimizer starts fresh; 16-pixel-patch and Max checkpoints are incompatible.
# python train/train.py train --dataset nyu --init-from "PATH_TO_SMALL_CHECKPOINT"
