# Scripts

Developer tools for building, benchmarking, and checking the repository.

| Script | Purpose |
|---|---|
| `buildcpp.py` | Build and install the optional C++ shared library |
| `builddocs.sh` | Check that required documentation files exist |
| `checktree.py` | Enforce file and folder naming rules |
| `checklicenses.py` | Audit dataset cards and model manifests |
| `checkblood.sh` | Validate the experiment bundle schema |
| `validatefixtures.py` | Validate test fixture contracts |
| `verifyweights.py` | Check model weight hashes and manifests |
| `runbenchmarks.py` | Measure the full inspection path |
| `benchmarkinspection.py` | Time each inspection stage |
| `benchmarklargeimages.py` | Measure 48 MP and multi-resolution presets |
| `benchmark48mp.py` | Focused 48 MP benchmark |
| `benchmarktracker.py` | Compare tracker index backends |
| `testinternetimages.py` | Run the pipeline on openly licensed internet images |

All scripts resolve paths from the repository root you pass as the first argument.
