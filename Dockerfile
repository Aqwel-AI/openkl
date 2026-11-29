# ==============================================================================
# OpenKL Official CPU Container Image
# Multi-stage build for lightweight, high-performance CPU SIMD deployment
# ==============================================================================
FROM python:3.12-slim-bookworm AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ninja-build \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY . /build

RUN pip install --no-cache-dir --upgrade pip setuptools wheel pybind11
RUN pip install --no-cache-dir -e . --no-build-isolation

# ------------------------------------------------------------------------------
# Runtime stage
# ------------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --from=builder /build/python /app/python

ENV PYTHONPATH=/app/python

# Verification smoke test
RUN python -c "import openkl as okl; print(okl.backend_info())"

CMD ["python"]
