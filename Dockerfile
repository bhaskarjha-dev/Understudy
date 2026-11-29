# Multi-stage non-root ROS 2 Jazzy container (pure Python rclpy + MuJoCo 3.8.1 + LeRobot 0.7.0)
FROM ghcr.io/astral-sh/uv:0.13.9 AS uv_bin

FROM ros:jazzy-ros-base@sha256:5147d3ae250ce754afd399f6bfec15b33dd4e473ca357e30432a3182031bfad6

ENV DEBIAN_FRONTEND=noninteractive \
    ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
    ROS_DOMAIN_ID=42 \
    MUJOCO_GL=osmesa \
    PYTHONUNBUFFERED=1 \
    PORT=8080

RUN apt-get update && apt-get install -y --no-install-recommends \
    libosmesa6-dev \
    libgl1 \
    libegl1 \
    libglib2.0-0 \
    ffmpeg \
    python3-pip \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv_bin /uv /usr/local/bin/uv

# Create system-site-packages venv on Ubuntu 24.04 Python 3.12 so native rclpy C extensions stay intact
RUN python3 -m venv --system-site-packages /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app
COPY pyproject.toml README.md .python-version ./
RUN mkdir -p src/understudy && touch src/understudy/__init__.py \
    && uv pip install --python /opt/venv/bin/python --no-cache --torch-backend cpu -e . \
    && uv pip uninstall --python /opt/venv/bin/python opencv-python opencv-python-headless \
    && uv pip install --python /opt/venv/bin/python --no-cache opencv-python-headless==4.13.0.92

COPY src/ src/
COPY configs/ configs/
COPY contracts/ contracts/
COPY eval/ eval/
COPY scripts/ scripts/

ENV LIBERO_CONFIG_PATH=/home/understudy/.libero
RUN uv pip install --python /opt/venv/bin/python --no-cache --no-deps -e .

RUN groupadd -g 10001 understudy && useradd -u 10001 -g 10001 -m -s /bin/bash understudy \
    && mkdir -p /home/understudy/.cache/torch /home/understudy/.cache/huggingface /home/understudy/.cache/libero /home/understudy/.libero \
    && chown -R understudy:understudy /app /home/understudy

USER understudy

ENTRYPOINT ["/bin/bash", "-c", "source /opt/ros/jazzy/setup.bash && exec \"$@\"", "--"]
CMD ["python3", "-m", "understudy.bridge.policy_node"]
