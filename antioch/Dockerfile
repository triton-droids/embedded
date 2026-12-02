# Session image for antioch.yaml: Antioch's base engine plus mjlab at the revision
# the repository is tested with. Project files are not build inputs: antioch.yaml
# syncs humanoid_mjlab/ and simplified/ into /workspace/project before each command,
# so editing them does not rebuild this image.
FROM antioch-engine/base

ENV ANTIOCH_PROJECT_DIR=/workspace/project

# git to fetch mjlab; EGL/GL for headless MuJoCo rendering (videos, pool previews).
RUN if command -v apt-get >/dev/null 2>&1; then \
        apt-get update \
        && apt-get install -y --no-install-recommends git ca-certificates libegl1 libgl1 libglib2.0-0 \
        && rm -rf /var/lib/apt/lists/*; \
    fi
RUN python3 -m pip install --no-cache-dir uv

# mjlab outside /workspace (the session mounts its shared folder there).
ARG MJLAB_REVISION=a982b2105607524dd5f3567e12ae6cbc325113de
RUN git clone https://github.com/mujocolab/mjlab.git /opt/mjlab \
    && git -C /opt/mjlab checkout "$MJLAB_REVISION" \
    && cd /opt/mjlab && uv sync
# TensorBoard 2.20 still imports pkg_resources, which setuptools 81+ no longer has.
RUN uv pip install --python /opt/mjlab/.venv/bin/python "setuptools<81"

# Every command in the session: run Python as $MJLAB_PYTHON -m humanoid_mjlab.<...>.
# Antioch replaces PYTHONPATH at run time; antioch.yaml's `environment` sets the one used.
ENV MJLAB_PYTHON=/opt/mjlab/.venv/bin/python \
    PYTHONPATH=/workspace/project/humanoid_mjlab/src \
    MUJOCO_GL=egl
WORKDIR /workspace/project
