"""Run one experiment:

    python experiments/run.py experiments/configs/<name>.yaml [--set field=value ...] [--run-dir DIR] [--resume]
    python experiments/run.py experiments/configs/<name>.yaml [--set field=value ...] --timing 100 [--out FILE]

Loads the config, trains its model, validates it and leaves the run in a folder outside the repo.
With `--timing` nothing is trained: that many training batches and one validation
are timed, which says what a run would cost. The code is in `vsgnn.train`.
"""

import sys

from vsgnn import train

if __name__ == "__main__":
    sys.exit(train.main(sys.argv[1:]))
