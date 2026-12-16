"""Watch a K1 policy with mjlab's play script, with the K1 tasks registered.

    PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.play \
        Booster-K1-Kick-Track --checkpoint-file <run>/model_5000.pt \
        --motion-file booster/motions/kick_R_p000_t01.pt
"""

from mjlab.scripts.play import main

import k1_mjlab  # noqa: F401  (registers the tasks)

if __name__ == "__main__":
    main()
