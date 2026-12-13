FROM osrf/ros:jazzy-desktop

ENV DEBIAN_FRONTEND=noninteractive
ENV ROS_DISTRO=jazzy

# Install ROS 2 packages, Gazebo Harmonic bridge, Clearpath Husky simulator, Nav2, and C++ build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    # Build & developer utilities
    build-essential \
    cmake \
    ninja-build \
    git \
    curl \
    wget \
    nano \
    vim \
    tmux \
    gdb \
    sudo \
    # Libraries (KISS-ICP & EKF C++ dependencies)
    libeigen3-dev \
    libtbb-dev \
    # OpenGL / Mesa utilities (for Gazebo GUI & gpu_lidar)
    libgl1 \
    libglx-mesa0 \
    mesa-utils \
    # Python & colcon tooling
    python3-pip \
    python3-colcon-common-extensions \
    python3-rosdep \
    python3-vcstool \
    # ROS 2 Jazzy packages required by the project
    ros-jazzy-ros-gz \
    ros-jazzy-clearpath-simulator \
    ros-jazzy-navigation2 \
    ros-jazzy-nav2-bringup \
    ros-jazzy-robot-state-publisher \
    ros-jazzy-rosbag2-storage-mcap \
    ros-jazzy-tf2-eigen \
    ros-jazzy-eigen3-cmake-module \
    ros-jazzy-rmw-cyclonedds-cpp \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch (CUDA-enabled wheel; automatically falls back to CPU if no NVIDIA GPU is present)
# and evo for trajectory evaluation. Pin numpy<2 to stay ABI-compatible with Ubuntu 24.04 ROS 2 packages.
RUN pip3 install --no-cache-dir --break-system-packages \
    "numpy<2" \
    scipy \
    matplotlib \
    torch \
    evo

# Additional analysis & teleop dependencies (separate layer after PyTorch to preserve build cache)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-tk \
    && rm -rf /var/lib/apt/lists/* \
    && pip3 install --no-cache-dir --break-system-packages \
    "numpy<2" \
    rosbags \
    kiss-icp

# Configure the built-in non-root 'ubuntu' user (UID 1000) with passwordless sudo
RUN usermod -aG sudo ubuntu \
    && echo "ubuntu ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/ubuntu \
    && chmod 0440 /etc/sudoers.d/ubuntu

# Prepare workspace directory owned by ubuntu
RUN mkdir -p /workspace && chown -R ubuntu:ubuntu /workspace

USER ubuntu
WORKDIR /workspace

# Update rosdep database for the ubuntu user
RUN rosdep update || true

# Auto-source ROS 2 Jazzy and the local colcon workspace in interactive shells
RUN echo "" >> /home/ubuntu/.bashrc \
    && echo "# ROS 2 Jazzy & project workspace" >> /home/ubuntu/.bashrc \
    && echo "source /opt/ros/jazzy/setup.bash" >> /home/ubuntu/.bashrc \
    && echo "if [ -f /workspace/install/setup.bash ]; then source /workspace/install/setup.bash; fi" >> /home/ubuntu/.bashrc
