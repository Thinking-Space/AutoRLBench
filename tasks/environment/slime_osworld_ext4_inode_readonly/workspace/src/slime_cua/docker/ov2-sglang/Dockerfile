ARG BASE_IMAGE=pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel
FROM ${BASE_IMAGE}
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libnuma1 libgomp1 build-essential && rm -rf /var/lib/apt/lists/*
ARG OV2_REVISION=unknown
LABEL org.opencontainers.image.title="roll-infer-ov2" \
      org.opencontainers.image.revision="${OV2_REVISION}"
COPY . /opt/ov2-sglang
RUN python -m pip install --no-cache-dir uv \
 && uv python install 3.11 \
 && uv venv --python 3.11 /opt/ov2 \
 && uv pip install --python /opt/ov2/bin/python -r /opt/ov2-sglang/requirements-ov2.txt \
 && uv pip install --python /opt/ov2/bin/python --no-deps /opt/ov2-sglang/python
RUN uv pip install --python /opt/ov2/bin/python pybase64 ipython uvloop python-multipart httptools partial-json-parser dill loguru\
 && uv pip install --python /opt/ov2/bin/python --no-deps compressed-tensors==0.15.0.1 torchao==0.9.0
RUN /opt/ov2/bin/python -c "import pathlib,sglang; p=pathlib.Path(sglang.__file__); assert sglang.__version__ == '0.5.2'; assert (p.parent/'srt/models/llava_onevision_2.py').is_file(); print(sglang.__version__, p)"
ENV PATH=/opt/ov2/bin:$PATH
WORKDIR /opt/ov2-sglang
CMD ["sleep", "infinity"]
