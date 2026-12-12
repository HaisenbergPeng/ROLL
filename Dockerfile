# ROLL (IROS 2022) - LiDAR localization with temporary mapping, on ROS 1 Melodic.
# Builds ROLL + the authors' FAST_LIO fork (LIO front end) + GTSAM 4.0.2 + a message-only
# livox_ros_driver stand-in. CPU only, headless.
#
# Build:
#   docker build --progress=plain -t osrr/haisenbergpeng__roll:demo .
#
# Data (NCLT slices, ~1.2 GB raw: GT prefix + IMU/GPS CSVs + first VEL_MB=250 MB of the velodyne
# tarball per session (~170 s of driving); the S3 bucket is slow, 0.2-2 MB/s):
#   docker run --rm -v $PWD/nclt:/data osrr/haisenbergpeng__roll:demo \
#       /catkin_ws/src/roll/docker/fetch_nclt_sample.sh /data 2012-02-02 2012-03-17
#
# Demo (bag conversion -> GT mapping on 2012-02-02 -> ROLL localization on 2012-03-17 against
# that map -> error vs NCLT ground truth; prints "[demo] RESULT: PASS|FAIL"):
#   docker run --rm --name osrr_roll -e ROS_MASTER_URI=http://localhost:11352 \
#       -v $PWD/nclt:/data osrr/haisenbergpeng__roll:demo
#   (if /data is empty the demo downloads the slices itself)
#
# Knobs (env): MAP_SESSION, LOC_SESSION, VEL_MB (download size per session), PLAY_RATE, MAX_SEC.

FROM ros:melodic-ros-base-bionic

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

# melodic is EOL: the base image already points to snapshots.ros.org/melodic/final
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git curl wget ca-certificates libboost-all-dev libtbb-dev \
        libpcl-dev libopencv-dev libceres-dev libeigen3-dev python-dev \
        ros-melodic-pcl-ros ros-melodic-pcl-conversions ros-melodic-cv-bridge ros-melodic-tf \
        ros-melodic-eigen-conversions ros-melodic-robot-state-publisher ros-melodic-xacro \
        ros-melodic-rosbag ros-melodic-tf2-msgs \
        python-numpy python-scipy python-progressbar python-tqdm python-opencv \
    && rm -rf /var/lib/apt/lists/*

# GTSAM 4.0.2 as required by the README (march=native OFF)
RUN git clone --depth 1 -b 4.0.2 https://github.com/borglab/gtsam.git /tmp/gtsam \
    && mkdir /tmp/gtsam/build && cd /tmp/gtsam/build && cmake .. -DCMAKE_BUILD_TYPE=Release \
        -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF -DGTSAM_USE_SYSTEM_EIGEN=ON \
        -DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF -DGTSAM_BUILD_UNSTABLE=OFF \
        -DGTSAM_WITH_TBB=OFF \
    && make -j"$(nproc)" install && ldconfig && cd / && rm -rf /tmp/gtsam

# The authors' FAST_LIO fork (provides fast_lio/launch/mapping_nclt.launch used by ROLL)
ARG FASTLIO_COMMIT=043ce49
RUN mkdir -p /catkin_ws/src && git clone https://github.com/HaisenbergPeng/FAST_LIO.git /catkin_ws/src/FAST_LIO \
    && git -C /catkin_ws/src/FAST_LIO checkout ${FASTLIO_COMMIT} \
    && mkdir -p /catkin_ws/src/FAST_LIO/Log /catkin_ws/src/FAST_LIO/PCD

COPY . /catkin_ws/src/roll
RUN cp -r /catkin_ws/src/roll/docker/livox_ros_driver /catkin_ws/src/livox_ros_driver \
    && touch /catkin_ws/src/roll/docker/CATKIN_IGNORE

RUN source /opt/ros/melodic/setup.bash && cd /catkin_ws \
    && catkin_make -DCMAKE_BUILD_TYPE=Release -j"$(nproc)" 2>&1 | tail -n 60 \
    && test -x devel/lib/roll/roll_mapOptmization && test -x devel/lib/fast_lio/fastlio_mapping

RUN echo "source /catkin_ws/devel/setup.bash" >> /root/.bashrc
ENV ROS_MASTER_URI=http://localhost:11352
WORKDIR /catkin_ws
CMD ["/catkin_ws/src/roll/docker/run_demo.sh"]
