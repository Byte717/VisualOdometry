# Reproducible GPU image (NOT BUILT in session 4: no container runtime was available on the preparation machine; the file is validated only by reading and by the
# equivalent steps of setup_environment.sh).  Build from the repository root:
#   docker build -f research_reset/deploy/Dockerfile -t rr-e1 .
# Run (data, weights and results on a mounted persistent volume):
#   docker run --gpus all --rm -it -v /persistent/rr_work:/rr_work -e RR_HOME=/rr_work rr-e1 bash
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive RR_HOME=/rr_work CUDA_TAG=cu126 PYTHON_BIN=python3.10
RUN apt-get update && apt-get install -y --no-install-recommends python3.10 python3.10-venv python3-pip git curl ca-certificates unzip && rm -rf /var/lib/apt/lists/*
WORKDIR /repo
COPY research_reset /repo/research_reset
RUN bash /repo/research_reset/deploy/setup_environment.sh --no-weights
# The weights (419 MB, CC BY-NC-SA 4.0) are NOT baked into the image: setup_environment.sh downloads them to $RR_HOME on first run and verifies the sha256.
CMD ["bash"]
