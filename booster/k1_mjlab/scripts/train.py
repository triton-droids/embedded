"""Train with mjlab's PPO script, with the K1 tasks registered.

    PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.train \
        Booster-K1-Walk-Critic --env.scene.num-envs 4096
"""

from mjlab.scripts.train import main

import k1_mjlab  # noqa: F401  (registers the tasks)

if __name__ == "__main__":
    main()
