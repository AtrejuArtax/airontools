# docker build -t airontools .
FROM --platform=linux/amd64 nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04 AS base
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ="UTC"
ENV PYTHONUNBUFFERED=True
ENV PATH="/root/.local/bin:$PATH"
# Large wheels (tensorflow) time out with Poetry's default 15s read timeout
ENV POETRY_REQUESTS_TIMEOUT=300
ENV POETRY_INSTALLER_MAX_WORKERS=4
RUN apt update && \
    apt upgrade -y
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

# Install dependencies.
FROM base AS build_base
RUN apt update && \
    apt install --no-install-recommends -y \
    software-properties-common && \
    add-apt-repository ppa:deadsnakes/ppa
RUN apt update && \
    apt install --no-install-recommends -y \
    curl \
    python3.12 \
    python3.12-dev \
    python3.12-venv \
    build-essential \
    gcc \
    pkg-config \
    libhdf5-dev \
    ca-certificates \
    git \
    && update-ca-certificates
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1 && \
    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1
RUN curl -sS https://bootstrap.pypa.io/get-pip.py | python3 && \
    python3 -m pip install poetry==2.2.1 && \
    pip install --upgrade twine && \
	echo "$$(python3 -m site --user-base)/bin" >> $$GITHUB_PATH
RUN rm -rf /usr/lib/python3.*/ensurepip

# Copy the code to the container image
FROM build_base AS build_airontools
WORKDIR /app
COPY airontools /app/airontools
COPY pyproject.toml /app/pyproject.toml
COPY README.md /app/README.md
COPY LICENSE /app/LICENSE
COPY .pypirc /app/.pypirc

# Build the wheel and publish it (dependencies are not installed)
RUN poetry cache clear --all pypi --no-interaction && \
    poetry env use 3.12 && \
    poetry lock --no-cache --regenerate && \
    poetry config virtualenvs.in-project true && \
    poetry self add poetry-plugin-export && \
    poetry build && \
    python -m twine upload dist/*.whl --config-file .pypirc --verbose