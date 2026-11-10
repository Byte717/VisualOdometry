#!/usr/bin/env sh
# Example commands to run from the project root after connecting over SSH.
# These are commented out so running this file cannot start a large download
# or training run by accident. Copy the commands you want into your shell.

# Download and prepare NYU Depth V2 (about 1.5 GB, plus extracted files).
# python depthModelMax/train.py download --dataset nyu

# Train on NYU; downloads it first if needed.
# python depthModelMax/train.py train --dataset nyu

# Evaluate the saved NYU checkpoint on the separate NYU test images.
# python depthModelMax/train.py test --dataset nyu

# Generate labels for images in train/Images/ with the larger YOLO teacher,
# then train. The output prints the path to the teacher-trained checkpoint.
# python depthModelMax/train.py train --teacher-model yolo26x-depth.pt

# Evaluate that teacher-trained checkpoint against the teacher's labels.
# python depthModelMax/train.py eval --teacher-model yolo26x-depth.pt

# Initialize a new NYU run from the printed teacher checkpoint path.
# Replace the placeholder with the actual path; the optimizer starts fresh.
# python depthModelMax/train.py train --dataset nyu --init-from "PATH_TO_TEACHER_CHECKPOINT"
