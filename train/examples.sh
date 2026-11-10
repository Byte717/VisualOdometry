#!/usr/bin/env sh
# Copy these commands from the project root. They are commented out so this
# file will not start a download or training run if executed directly.

# Download and prepare measured NYU depth (shared with depthModelMax).
# python train/train.py download --dataset nyu

# Train the smaller model and test it on NYU's held-out test images.
# python train/train.py train --dataset nyu
# python train/train.py test --dataset nyu

# Alternatively label images from train/Images/ using the default YOLO teacher.
# python train/train.py train

# Use the larger teacher for your own images and a separate label cache.
# python train/train.py train --teacher-model yolo26x-depth.pt
# python train/train.py eval --teacher-model yolo26x-depth.pt

# Start NYU training using weights from a compatible SMALL-model checkpoint.
# The optimizer starts fresh; Max-model checkpoints use a different architecture.
# python train/train.py train --dataset nyu --init-from "PATH_TO_SMALL_CHECKPOINT"
