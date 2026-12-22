FROM ghcr.io/sign-language-processing/reproduction@sha256:305b6165d306192996358ca312d9a751fa409f43063a76dc7758880a8f905291

# ultralytics/yolov5: last master commit on or before 2025-09-22, the dataset access date cited in the paper.
RUN git clone https://github.com/ultralytics/yolov5 /opt/yolov5 \
    && git -C /opt/yolov5 checkout --detach 725b922eb16cddd396471b5a0148297b29143962

# That commit's requirements, with its ultralytics dependency pinned to the last release on or before
# 2025-09-22. The image's own torch/torchvision stay fixed through its constraint file.
RUN pip install --no-cache-dir -c /tmp/image-versions.txt -r /opt/yolov5/requirements.txt "ultralytics==8.3.203" \
    && pip freeze > /opt/pip-freeze.txt

# COCO-pretrained YOLOv5x, v7.0 release asset (GitHub publishes no digest; SHA-256 computed on 2026-12-18).
RUN mkdir -p /opt/weights \
    && curl -fsSL -o /opt/weights/yolov5x.pt https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5x.pt \
    && echo "9f27a794fa0308e2606f90565164571d6f0a0ba18a3ce2e5e5d323b71c157859  /opt/weights/yolov5x.pt" | sha256sum -c -

# Third-party experiment loggers are not part of the recipe; YOLOv5 enables them only if importable.
RUN pip uninstall -y wandb comet_ml clearml

# No runtime pip installs: yolov5 checks requirements through ultralytics (YOLO_AUTOINSTALL); YOLOv5's own flag for completeness.
ENV YOLO_AUTOINSTALL=False YOLOv5_AUTOINSTALL=False
ENV MPLBACKEND=Agg HF_HOME=/cache/huggingface HF_HUB_CACHE=/cache/huggingface/hub
WORKDIR /opt/yolov5
