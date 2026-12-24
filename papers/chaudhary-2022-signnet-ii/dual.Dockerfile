# Dual-learning environment (guess dual-environment): the study base image, tried first as AGENTS.md requires, with two
# separate Python 3.7 venvs from one Miniconda (as slt.Dockerfile and pt.Dockerfile): /envs/slt holds neccam/slt with
# slt's requirements (torch 1.4.0, torchtext 0.5.0) and patches/01; /envs/pt holds Progressive Transformers with the pt.Dockerfile
# packages (torch 1.3.0, torchtext 0.4.0) and patches/02. The two torchtext versions conflict, so the models run as two
# worker processes; the coordinator (dual_learning.py) runs under Modal's Python 3.11 and imports no torch.
FROM ghcr.io/sign-language-processing/reproduction@sha256:305b6165d306192996358ca312d9a751fa409f43063a76dc7758880a8f905291

ARG DEBIAN_FRONTEND=noninteractive
ARG SLT_REVISION=90588825f6229474bc19ac7a6b30ea3116635ba3
ARG PT_REVISION=ff8b28cb0817d177f63dfa18c7c322806ee5dd96
ARG MINICONDA_SHA256=4dc4214839c60b2f5eb3efbdee1ef5d9b45e74f2c09fcae6c8934a13f36ffc3e

RUN apt-get update \
    && apt-get install -y --no-install-recommends git wget ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-py37_4.12.0-Linux-x86_64.sh \
    && echo "${MINICONDA_SHA256}  Miniconda3-py37_4.12.0-Linux-x86_64.sh" | sha256sum -c - \
    && bash Miniconda3-py37_4.12.0-Linux-x86_64.sh -b \
    && rm Miniconda3-py37_4.12.0-Linux-x86_64.sh
# Compatibility (gate dual-preflight-attempt-2): Miniconda's bundled linker cannot read the study image's glibc (.relr.dyn),
# so packages built from source (pycosat in slt's requirements) fail to link; without it gcc uses the system linker.
RUN rm /root/miniconda3/compiler_compat/ld

RUN git clone https://github.com/neccam/slt.git /slt && git -C /slt checkout "${SLT_REVISION}" \
    && git clone https://github.com/BenSaunders27/ProgressiveTransformersSLP.git /pt && git -C /pt checkout "${PT_REVISION}"

# slt: the requirement edits of slt.Dockerfile (three pins disappeared from PyPI; only patch releases change).
RUN cd /slt && sed -i '/^conda==4.8.0$/d' requirements.txt \
    && sed -i '/^conda-package-handling==1.6.0$/d' requirements.txt \
    && sed -i 's/^tensorboard==2.1.2$/tensorboard==2.1.1/' requirements.txt \
    && sed -i 's/^tensorflow-estimator==2.1.2$/tensorflow-estimator==2.1.0/' requirements.txt \
    && sed -i 's/^warmup-scheduler==0.1.1$/warmup-scheduler==0.3/' requirements.txt \
    && /root/miniconda3/bin/python -m venv /envs/slt \
    && /envs/slt/bin/pip install --no-cache-dir -r requirements.txt typing-extensions==4.7.1 \
    && /envs/slt/bin/pip freeze > /slt-pip-freeze.txt

# PT: the package list of pt.Dockerfile.
RUN /root/miniconda3/bin/python -m venv /envs/pt \
    && /envs/pt/bin/pip install --no-cache-dir \
        torch==1.3.0 torchtext==0.4.0 numpy==1.17.3 scipy==1.3.1 PyYAML==5.1.2 \
        tensorboard==1.14.0 future==0.18.1 absl-py==0.8.1 grpcio==1.24.1 Markdown==3.1.1 protobuf==3.10.0 \
        six==1.12.0 Werkzeug==0.16.0 tqdm==4.36.1 requests==2.22.0 certifi==2019.9.11 chardet==3.0.4 idna==2.8 \
        urllib3==1.25.6 opencv-python-headless==4.1.1.26 \
    && /envs/pt/bin/pip freeze > /pt-pip-freeze.txt

COPY patches/01-slt-resume-state.patch patches/02-pt-resume-state.patch /tmp/
RUN git -C /slt apply /tmp/01-slt-resume-state.patch && git -C /pt apply /tmp/02-pt-resume-state.patch

COPY slt_tools.py pt_triplet.py dual_common.py dual_slt_worker.py dual_pt_worker.py /opt/
# Compatibility (as pt.Dockerfile): the study image's LD_LIBRARY_PATH puts NGC's PyTorch 2.11 libraries first; both venvs
# run without the python3.12/dist-packages entries. Build-time checks: imports, the triplet selftest, the n-best transform.
RUN export LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v '/python3.12/dist-packages/' | paste -sd:) \
    && cd /pt && PYTHONPATH=/opt /envs/pt/bin/python -c "import pt_triplet; pt_triplet.selftest(); import dual_pt_worker" \
    && cd /slt && PYTHONPATH=/opt /envs/slt/bin/python -c "import dual_slt_worker; dual_slt_worker.n_best_beam_search(); print('n-best ok')"

ENV HF_HOME=/cache/huggingface \
    HF_HUB_CACHE=/cache/huggingface/hub
