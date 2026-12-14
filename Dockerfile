# syntax=docker/dockerfile:1.7-labs
FROM ros:jazzy AS base

RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-venv \
    git git-lfs \
    python3-dev \
    python3-tk \
    libgl1 libglfw3 libglfw3-dev \
    libosmesa6-dev \
    libglew-dev \
    mesa-utils \
    x11-apps \
    nano vim screen tmux \
    sudo \
&& rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --shell /bin/bash sailor && \
    usermod -aG sudo sailor && \
    echo "sailor ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers
WORKDIR /home/sailor
USER sailor
ENV HOME=/home/sailor

WORKDIR /home/sailor/sailboat_simulator

# Dependencies first, from the files that declare them only, so a code change
# reuses these layers from the build cache instead of reinstalling everything.
# Do not use a virtual environment because for some reason ROS always uses the system python packages
# Install PyTorch CPU-only first to avoid pulling CUDA dependencies (saves several GBs)
RUN pip3 install torch --index-url https://download.pytorch.org/whl/cpu --break-system-packages
COPY --chown=sailor:sailor requirements.txt ./
RUN grep -v '^-e' requirements.txt > /tmp/requirements.txt && \
    pip3 install -r /tmp/requirements.txt --break-system-packages

RUN rosdep update -q
# The ROS packages' package.xml files (src/*/ and maps/, which holds sail_maps)
COPY --chown=sailor:sailor --parents src/*/package.xml maps/package.xml ./
USER root
# apt lists were wiped above, so refresh them or rosdep's apt-get install
# cannot find anything.
RUN apt-get update && \
    rosdep install --from-paths src maps --ignore-src -r -y && \
    rm -rf /var/lib/apt/lists/*
# scripts/sim/unity_live.sh mounts a checkout at /ws and builds it into Docker
# volumes at /ws/build, /ws/install, /ws/log: created here, so they belong to sailor
RUN mkdir -p /ws/build /ws/install /ws/log && chown -R sailor:sailor /ws
USER sailor

# Then the code
COPY --chown=sailor:sailor . ./
# Remove local venv folders (not needed in container, causes colcon issues)
RUN rm -rf venv .venv */venv */.venv
# The local packages in requirements.txt (-e lines); their dependencies are installed above
RUN grep '^-e' requirements.txt | xargs -r pip3 install --no-deps --break-system-packages

# Build ROS workspace (must use bash for ROS setup script)
SHELL ["/bin/bash", "-c"]
RUN source /opt/ros/jazzy/setup.bash && colcon build

# Source ROS on every bash session
RUN echo "source /opt/ros/jazzy/setup.bash" >> ~/.bashrc && \
    echo "source /home/sailor/sailboat_simulator/install/setup.bash" >> ~/.bashrc

# Headless rendering
ENV MUJOCO_GL=osmesa

CMD ["/bin/bash"]
