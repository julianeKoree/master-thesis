"""Run a list of experiments, and write their results table:

    python experiments/batch.py start experiments/packages/<name>.yaml     # in the background, under caffeinate -i (needs macOS)
    python experiments/batch.py status experiments/packages/<name>.yaml
    python experiments/batch.py table
    python experiments/batch.py final experiments/packages/<name>.yaml     # once, when every run of the list is done

`start` hands the list to a supervisor that runs one process per run (`experiments/run.py`), keeps
a log and can be started again: finished runs are left alone, interrupted ones go on. The runs and
the table are in `experiments/` under the runs directory, outside the repo.
`final` is the final evaluation of a list that names its `final_records`: the runs of those test
records are simulated and every run of the list is scored on them once. The code is in `vsgnn.batch`.
"""

import sys

from vsgnn import batch

if __name__ == "__main__":
    sys.exit(batch.main(sys.argv[1:]))
