FROM tensorflow/tensorflow:1.15.5-py3@sha256:181ff142e73ed8efe350f49288c7b0f5681fde66534a76d8de4fc75d4e30d571
# Modal 1.7.0 adds Python after these lines; with this workspace's image builder its step runs
# `ln -s /usr/local/bin/python3 /usr/local/bin/python`, which fails if this image's own link is still there.
RUN rm -f /usr/local/bin/python
