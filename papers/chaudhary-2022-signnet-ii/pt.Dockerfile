# T2P (Progressive Transformers) environment, guess pt-environment: the study base image (tried first, as AGENTS.md
# requires), Miniconda Python 3.7 (as slt.Dockerfile), PT pinned by commit, and only the packages PT's training entry
# point imports, at the versions of PT's requirements.txt (a full Ubuntu 18.04 system freeze that pip cannot install as
# a whole); opencv-python-headless is not in that file but is imported at load time. The torch 1.3.0 wheel bundles
# its own CUDA runtime, so the base image only supplies the driver interface.
FROM ghcr.io/sign-language-processing/reproduction@sha256:305b6165d306192996358ca312d9a751fa409f43063a76dc7758880a8f905291

ARG DEBIAN_FRONTEND=noninteractive
ARG PT_REVISION=ff8b28cb0817d177f63dfa18c7c322806ee5dd96
ARG MINICONDA_SHA256=4dc4214839c60b2f5eb3efbdee1ef5d9b45e74f2c09fcae6c8934a13f36ffc3e

RUN apt-get update \
    && apt-get install -y --no-install-recommends git wget ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-py37_4.12.0-Linux-x86_64.sh \
    && echo "${MINICONDA_SHA256}  Miniconda3-py37_4.12.0-Linux-x86_64.sh" | sha256sum -c - \
    && bash Miniconda3-py37_4.12.0-Linux-x86_64.sh -b \
    && rm Miniconda3-py37_4.12.0-Linux-x86_64.sh

RUN git clone https://github.com/BenSaunders27/ProgressiveTransformersSLP.git /pt \
    && git -C /pt checkout "${PT_REVISION}"

RUN /root/miniconda3/bin/pip install --no-cache-dir \
        torch==1.3.0 torchtext==0.4.0 numpy==1.17.3 scipy==1.3.1 PyYAML==5.1.2 \
        tensorboard==1.14.0 future==0.18.1 absl-py==0.8.1 grpcio==1.24.1 Markdown==3.1.1 protobuf==3.10.0 \
        six==1.12.0 Werkzeug==0.16.0 tqdm==4.36.1 requests==2.22.0 certifi==2019.9.11 chardet==3.0.4 idna==2.8 \
        urllib3==1.25.6 opencv-python-headless==4.1.1.26 \
    && /root/miniconda3/bin/pip freeze > /pt-pip-freeze.txt

# /pt-upstream stays unpatched for the resume test's patched-against-upstream check. The patch is corrective only.
COPY patches/02-pt-resume-state.patch /tmp/02-pt-resume-state.patch
RUN cp -a /pt /pt-upstream \
    && git -C /pt apply /tmp/02-pt-resume-state.patch && git -C /pt diff --stat

# Our own code: data conversion, resume-test compare, and the SignNet II triplet term (hooked in by the launcher).
COPY slt_tools.py pt_tools.py pt_triplet.py /opt/
# Compatibility: the study image's LD_LIBRARY_PATH puts NGC's PyTorch 2.11 libraries first, which torch 1.3.0 would load
# instead of its own (smoke attempt 1); PT's Python runs without the two python3.12/dist-packages entries.
RUN cd /pt && LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v '/python3.12/dist-packages/' | paste -sd:) \
    PYTHONPATH=/opt /root/miniconda3/bin/python -c "import pt_triplet; pt_triplet.selftest()"

ENV HF_HOME=/cache/huggingface \
    HF_HUB_CACHE=/cache/huggingface/hub
