# OTS (Object-to-Scene, IROS 2021): evaluation with the released weights. No training.
#
#   docker build -t ots:demo .
#   mkdir -p data                        # about 13 GB free
#   docker run --rm --init --user "$(id -u):$(id -g)" -v "$PWD/data:/data" ots:demo bash docker/fetch_data.sh
#   docker run --rm --init --gpus all --shm-size=2g --user "$(id -u):$(id -g)" -v "$PWD/data:/data" ots:demo
#
# The second run evaluates Places365-7, Places365-14 and SUN RGB-D, writes one CSV per set to
# /data/results and compares the accuracies with the paper. Options (docker run -e ...):
#   SETS="places7"        only some of the sets
#   DEVICE=cpu            no GPU (chosen automatically if there is none); results in /data/results_cpu
#   EVERY=20              only every 20th image: a quick look, without a verdict
#   TIME_LIMIT=<seconds>  stop early; the next run continues from the CSV files
FROM python:3.8-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# CUDA 11.1 build: Maxwell to RTX 30/40 GPUs (the PyPI wheel of torch 1.8.1 has CUDA 10.2, up to Turing).
RUN pip install --no-cache-dir -f https://download.pytorch.org/whl/torch_stable.html \
        torch==1.8.1+cu111 torchvision==0.9.1+cu111 numpy==1.21.6 \
        Pillow==8.4.0 scipy==1.7.3 yacs==0.1.8 tqdm==4.66.5 PyYAML==6.0.1

WORKDIR /ots
COPY main.py functions.py dataset.py utils.py ./
COPY config config
COPY data data
COPY lib lib
COPY models models
COPY docker docker

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp
RUN useradd -m -u 1000 demo
USER demo
CMD ["python", "docker/eval_ots.py"]
