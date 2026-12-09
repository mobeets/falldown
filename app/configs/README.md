# Falldown configurations

Choose an experiment schedule with `experiment=<filename without .json>` and a gameplay preset with `params_name=<filename without .json>`. The browser loads both from `/configs/` and records the selected paths in the session log. Use the filename from the first column of the tables below.

## Current EMU schedules

Run the following from the repository root to print all three localhost links for a participant. The server must be running to open them.

```sh
python3 tools/emu_trial_links.py YGF
```

| File | Purpose |
| --- | --- |
| [interleaved_experiment_600_blocks.json](interleaved_experiment_600_blocks.json) | Set A, the original and default EMU schedule. |
| [interleaved_experiment_600_blocks_b.json](interleaved_experiment_600_blocks_b.json) | Set B, generated with seed `20261117`. |
| [interleaved_experiment_600_blocks_c.json](interleaved_experiment_600_blocks_c.json) | Set C, generated with seed `20261118`. |
| [interleaved_experiment_12_blocks.json](interleaved_experiment_12_blocks.json) | Short v8 smoke test with six practice mazes and one 12-maze test packet. |

Each full set uses `emu_research_params` and starts with six practice mazes. Its 600 test mazes comprise 200 forced 1-1-1 layouts, 100 agreement and 100 disagreement 1-2-1 layouts, and 100 each of the three- and four-route 1-2-2-1 layouts. Exact test layouts are unique across A, B, and C. See the [interleaved trial design](../../docs/interleaved_trials.md) for generation and scoring.

## Gameplay parameter presets

| File | Purpose |
| --- | --- |
| [emu_research_params.json](emu_research_params.json) | Current EMU preset and browser default. It uses follow-camera play and caps horizontal speed at 80% of the older presets. |
| [cloudresearch_params.json](cloudresearch_params.json) | CloudResearch preset with the cloud-study flag enabled and the older horizontal speed. |
| [default_params.json](default_params.json) | Older local preset configured to start in follow mode. |
| [default_drift_params.json](default_drift_params.json) | Older local preset configured to start in drift mode. |

The current main task initializes all blocks in follow mode with camera switching disabled. Camera modes below describe historical configuration values.

## Earlier EMU schedules

| File | Purpose |
| --- | --- |
| [interleaved_experiment_300_blocks.json](interleaved_experiment_300_blocks.json) | Earlier v2 interleaved design with four tutorials and 300 test mazes. |
| [emu_experiment_300_blocks.json](emu_experiment_300_blocks.json) | Four tutorials and 300 single-maze test blocks. The current generator reuses its first four tutorials. |
| [emu_experiment_500_blocks.json](emu_experiment_500_blocks.json) | Four tutorials and 500 single-maze test blocks. |
| [emu_experiment_7-29.json](emu_experiment_7-29.json) | July 29 design with four tutorials and 26 longer, 105-level test blocks. |
| [YFW_experiment.json](YFW_experiment.json) | Original 15-block YFW schedule with a short lead-in and longer maze blocks. |
| [YFW_experiment2.json](YFW_experiment2.json) | Alternate 15-block YFW schedule with different longer maze blocks. |

## Earlier cloud, local, and development schedules

| File | Purpose |
| --- | --- |
| [short_trials_experiment.json](short_trials_experiment.json) | Earlier CloudResearch schedule with four tutorials and 32 test blocks in a mix of camera settings. |
| [short_trials_experiment-7-10.json](short_trials_experiment-7-10.json) | July 10 CloudResearch schedule with four tutorials and 40 test blocks configured for drift. |
| [short_trials_experiment_nodrift.json](short_trials_experiment_nodrift.json) | Follow-camera version with four tutorials and 40 test blocks. |
| [default_experiment.json](default_experiment.json) | Original long-block local schedule with 81 blocks. |
| [default_experiment-7-10.json](default_experiment-7-10.json) | A single 30,000-level source block used by the July 10 offline generation tools. |
| [short_experiment.json](short_experiment.json) | Small development schedule with two 11-level blocks, one configured for drift. |
