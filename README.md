## Task instructions

In this experiment we are interested in what happens in the brain when we make decisions that involve planning ahead. In this game you are going to control a ball falling down through a maze. Your goal is to find the fastest path through the maze by choosing when to go left or right. Sometimes finding the fastest path will require looking ahead to the next parts of the maze.

Each maze will take around five minutes to complete, and we'll aim to get through about six mazes in total. Remember to try to move as quickly as you can through each maze.

## Requirements

- [uv](https://docs.astral.sh/uv/#installation)

## Starting the task

To start the server, run the following in a terminal:

`uv run python app/server.py`

To start the task, open a Chrome browser and navigate to `http://0.0.0.0:8000?participantId=ABC`.
Use `participantCode=ABC` when the task URL needs a longer `participantId`.

The task saves event logs and snapshots as `logs/ABC-session-<opaque-id>.jsonl`
and `logs/ABC-session-<opaque-id>.json`. The prefix is optional and accepts
exactly three ASCII letters. Reconnecting within the same page uses the same
file pair. The snapshot stores the full participant identifier and the task’s
start and completion times as metadata.

## Experiment details

The default is now 600 interleaved single-trial mazes: 200 each of 1-1-1,
1-2-1, and 1-2-2-1, after six practice blocks. See
[Interleaved trial design](docs/interleaved_trials.md) for condition balancing,
saved path metadata, regeneration, and reaction-time analysis notes. The randomized
1-2-2-1 layouts can have three or four physically reachable routes, balanced 50/50.

The browser defaults to `emu_research_params` and the original 600-block schedule
(Set A). See the [configuration catalog](app/configs/README.md) for launch options,
the three EMU schedules, and the earlier configurations.

## Controls

On the experimenter's side:
- `p` or SPACEBAR to pause
- `s` to manually save json

On the patient's side (with USB controller connected):
- Left analog stick controls position (left and right only)
- START button or SPACEBAR to pause

For patients with a keyboard:
- Left and right arrow keys control position
- SPACEBAR to pause

All task controls can be found in `app/static/task_controls.js`.

## Debugging

It is recommended to keep the Web Inspector in Chrome open in a separate window so you can make sure the WebSocket remains connected.
