# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
#   kernelspec:
#     display_name: base
#     language: python
#     name: python3
# ---

# %%
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import sklearn


# %% [markdown]
# # Importing Functions and Data

# %%
def load(fnm):
	return json.load(open(fnm))

def get_choices(data):
    """Pre-Processes Experiment Data

    Returns
        Right choice distance and left choice distance from the entry hole.
        The actual choice made.
        Reaction time.
    """
    choices = []
    for block in data['blocks']:
        trials = block['trials']
        for i, trial in enumerate(trials):
            if i == 0:
                continue
            if 'holes' in trial:
                hole_locs = sorted(trial['holes']['hole_locations'])
            elif 'events' in trial and len(trial['events']) > 0:
                hole_locs = sorted(trial['events'][0]['hole_locations'])
            else:
                print('no choice')
                continue
            if len(hole_locs) == 2:
                if 'holeUsed' in trial:
                    h_cur = trial['holeUsed']
                    h_prev = trials[i-1]['holeUsed']
                elif 'events' in trial and len(trial['events']) > 0 and 'events' in trials[i-1] and len(trials[i-1]['events']) > 0:
                    h_cur = trial['events'][0]['holeUsed']
                    h_prev = trials[i-1]['events'][0]['holeUsed']
                else:
                    continue
                dist_L = np.abs(hole_locs[0] - h_prev)
                dist_R = np.abs(hole_locs[1] - h_prev)
                choice = hole_locs.index(h_cur)
                if 'timePassedThru' in trial:
                    rt = trial['timePassedThru'] - trials[i-1]['timePassedThru']
                elif 'events' in trial and len(trial['events']) > 0 and len(trials[i-1]['events']) > 0:
                    rt = trial['events'][0]['time'] - trials[i-1]['events'][0]['time']
                else:
                    rt = np.nan
                choices.append((dist_L, dist_R, rt, choice))
        return np.vstack(choices)

def compare_greedy_vs_rollout(data, only_use_disagreements=False):
    """Pre-Processes Experiment Data

    Returns
        - Right choice distance and left choice distance from the entry hole.
        - 2-step distances from the beginning of the trial
        - The actual choice made
        - Reaction time: calculated the time passing through the choice level minus the time passing through the entry funnel
    """
    choices = []
    for block in data['blocks']:
        if len(block['trials']) == 4:
            continue
        
        trials = block['trials']
        for i, trial in enumerate(trials):
            if i == len(trials)-1:
                continue
            if 'holes' in trial:
                hole_locs = sorted(trial['holes']['hole_locations'])
                prev_hole_locs = sorted(trials[i-1]['holes']['hole_locations'])
                next_hole_locs = sorted(trials[i+1]['holes']['hole_locations'])
                h_cur = trial['holeUsed']
                h_prev = trials[i-1]['holeUsed']
                h_next = trials[i+1]['holeUsed']
            elif 'events' in trial and len(trial['events']) > 0 and len(trials[i-1]['events']) > 0 and len(trials[i+1]['events']) > 0:
                #print(i)
                hole_locs = sorted(trial['events'][0]['hole_locations'])
                prev_hole_locs = sorted(trials[i-1]['events'][0]['hole_locations'])
                next_hole_locs = sorted(trials[i+1]['events'][0]['hole_locations'])
                h_cur = trial['events'][0]['holeUsed']
                h_prev = trials[i-1]['events'][0]['holeUsed']
                h_next = trials[i+1]['events'][0]['holeUsed']
            else:
                hole_locs = []
                prev_hole_locs = []
                next_hole_locs = []
                h_cur = None
                h_prev = None
            if len(hole_locs) != 2 or len(prev_hole_locs) != 1 or len(next_hole_locs) != 1:
                continue

            dist_L1 = np.abs(hole_locs[0] - h_prev)
            dist_R1 = np.abs(hole_locs[1] - h_prev)
            dist_L2 = dist_L1 + np.abs(hole_locs[0] - h_next)
            dist_R2 = dist_R1 + np.abs(hole_locs[1] - h_next)
            if only_use_disagreements:
                # we ignore trials where both greedy and rollout would make the same choice
                if (dist_L1 < dist_R1 and dist_L2 < dist_R2) or (dist_R1 < dist_L1 and dist_R2 < dist_L2):
                    continue
            
            choice = hole_locs.index(h_cur)
            if 'timePassedThru' in trial:
                rt = trial['timePassedThru'] - trials[i-1]['timePassedThru']
            elif 'events' in trial and len(trial['events']) > 0 and len(trials[i-1]['events']) > 0:
                rt = trial['events'][0]['time'] - trials[i-1]['events'][0]['time']
            else:
                rt = np.nan
            choices.append((dist_L1, dist_R1, dist_L2, dist_R2, rt, choice))
    return np.vstack(choices)

def get_switches_per_level(data, return_drift=False):

    switches_per_level = []
    drift_flags = []

    for block in data['blocks']:
        if 'user_inputs' not in block:
            continue

        is_drift = block.get('block_config', {}).get('params', {}).get('startCameraMode', 0)
            
        input_times = np.array(block['user_inputs']['time'])
        input_vals = np.array(block['user_inputs']['input'])
        
        trials = block['trials']
        
        for i, trial in enumerate(trials):
            if i == 0:
                continue
                
            if 'events' in trial and len(trial['events']) > 0 and len(trials[i-1]['events']) > 0:
                t_start = trials[i-1]['events'][0]['time']
                t_end = trial['events'][0]['time']
            elif 'timePassedThru' in trial:
                t_start = trials[i-1]['timePassedThru']
                t_end = trial['timePassedThru']
            else:
                continue 
            mask = (input_times > t_start) & (input_times <= t_end)
            level_inputs = input_vals[mask]
            
            if len(level_inputs) > 0:
                changes = np.diff(level_inputs)
                
                num_switches = np.count_nonzero(changes)
            else:
                num_switches = 0
                
            switches_per_level.append(num_switches)
            drift_flags.append(is_drift)
            
    switches = np.array(switches_per_level)
    if return_drift:
        return switches, np.array(drift_flags)
    return switches


# %% [markdown]
# # Analysis Functions

# %%
def plot_rt_residuals_histogram(choices, rt_regression_type='linear', bins=50, fig=None):
   
    # 1. Extract columns from the compare_greedy_vs_rollout output
    dist_L1 = choices[:, 0]
    dist_R1 = choices[:, 1]
    rts = choices[:, 4]
    choice_made = choices[:, 5]

    # Filter out trials with NaN reaction times
    valid_mask = ~np.isnan(rts)
    dist_L1, dist_R1 = dist_L1[valid_mask], dist_R1[valid_mask]
    rts = rts[valid_mask]
    choice_made = choice_made[valid_mask]

    # 2. Regress RT vs the chosen 1-step distance to get residuals
    chosen_dist_1 = np.where(choice_made == 0, dist_L1, dist_R1)

    predicted_rts = np.zeros_like(rts)

    if rt_regression_type == 'linear':
        slope, intercept = np.polyfit(chosen_dist_1, rts, 1)
        predicted_rts = (slope * chosen_dist_1) + intercept
    elif rt_regression_type == 'minimum':
        unique_distances = np.unique(chosen_dist_1)
        for d in unique_distances:
            idx = chosen_dist_1 == d
            min_rt_for_d = np.min(rts[idx])
            predicted_rts[idx] = min_rt_for_d

    residuals = rts - predicted_rts

    if fig is None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    else:
        # If a figure is passed in, clear it and add two subplots
        fig.clf()
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)

    lower_bound = np.percentile(residuals, 1)
    upper_bound = np.percentile(residuals, 99)
    clean_residuals = residuals[(residuals >= lower_bound) & (residuals <= upper_bound)]

    ax1.hist(residuals, bins=bins, color='lightcoral', edgecolor='black', alpha=0.8)
    ax1.set_xlabel('Reaction Time Residual (ms)')
    ax1.set_ylabel('Frequency')
    ax1.set_title('With Outliers')
    ax1.axvline(0, color='red', linestyle='--', linewidth=2, label=f'Expected RT (N={len(residuals)})')
    ax1.legend(loc='upper right')

    ax2.hist(clean_residuals, bins=bins, color='skyblue', edgecolor='black', alpha=0.8)
    ax2.set_xlabel('Reaction Time Residual (ms)')
    ax2.set_ylabel('Frequency')
    ax2.set_title('No Outliers')
    ax2.axvline(0, color='red', linestyle='--', linewidth=2, label=f'Expected RT (N={len(clean_residuals)})')
    ax2.legend(loc='upper right')

    # Ensure the plots don't squish together
    fig.tight_layout()
    
    return fig

def plot_psychometric_curve(X, y, fig=None, color='k', xlabel='Δ Distance to hole (L - R)', label='_'):
    """Plots a Psychometric curve

    Inputs:
        - X: difference between the 1-step left distance and 1-step right distance
        - y: the actual choice made

    Returns:
        - A psychometric curve
    """

    xs = np.unique(X)
    ys = []
    ses = []
    for x in xs:
        ix = X == x
        ymu = np.nanmean(y[ix])
        ys.append(ymu)
        ses.append(np.nanstd(y[ix]) / np.sqrt(sum(ix)))

    if fig is None:
        plt.figure(figsize=(3,3), dpi=300)
    for x,y,se in zip(xs,ys,ses):
        plt.plot([x,x],[y-se,y+se],'-', color=color, alpha=0.3)
    plt.plot(xs, ys, '.-', color=color, label=label)
    plt.xlabel(xlabel)
    plt.ylabel('Prob. of choosing Right Hole')
    return fig

def plot_switch_distribution(data):
    """
    Plots side-by-side histograms of direction switches per level,
    split by block type (Follow vs. Drift).
    """
    switches, drift_flags = get_switches_per_level(data, return_drift=True)
    
    if len(switches) == 0:
        print("No valid user inputs found in the data.")
        return

    follow_switches = switches[drift_flags == 0]
    drift_switches = switches[drift_flags == 1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    max_switches = np.max(switches)
    bins = np.arange(-0.5, max_switches + 1.5, 1)
    
    if len(follow_switches) > 0:
        ax1.hist(follow_switches, bins=bins, color='skyblue', edgecolor='black', alpha=0.8)
        ax1.set_xticks(range(max_switches + 1))
    else:
        ax1.text(0.5, 0.5, 'No Follow blocks', ha='center', va='center', transform=ax1.transAxes, fontsize=12)
    ax1.set_title('Follow Blocks')
    ax1.set_xlabel('Number of Switches (per level)')
    ax1.set_ylabel('Frequency')
    
    if len(drift_switches) > 0:
        ax2.hist(drift_switches, bins=bins, color='lightcoral', edgecolor='black', alpha=0.8)
        ax2.set_xticks(range(max_switches + 1))
    else:
        ax2.text(0.5, 0.5, 'No Drift blocks', ha='center', va='center', transform=ax2.transAxes, fontsize=12)
    ax2.set_title('Drift Blocks')
    ax2.set_xlabel('Number of Switches (per level)')
    ax2.set_ylabel('Frequency')
    
    fig.suptitle('Distribution of Direction Switches Per Level')
    plt.tight_layout()
    plt.show()

def plot_trials_per_block(data, fig=None):
    """
    Extracts the number of trials in each block and plots it as a line graph.
    """
    block_numbers = []
    trial_counts = []

    # 1. Extract the data
    for i, block in enumerate(data['blocks']):
        # If your blocks are 0-indexed but you want the graph to start at Block 1, use i + 1
        block_numbers.append(i + 1) 
        
        # Count the number of trials in this specific block
        if 'trials' in block:
            trial_counts.append(len(block['trials']))
        else:
            trial_counts.append(0)  # Safe fallback if a block is totally empty

    block_numbers = block_numbers[1:]
    trial_counts = trial_counts[1:]

    # 2. Create the Plot
    if fig is None:
        fig = plt.figure(figsize=(8, 5), dpi=300)

    # Plot the line with 'o' markers to clearly show each individual block
    plt.plot(block_numbers, trial_counts, marker='o', linestyle='-', color='indigo', linewidth=2, markersize=6)

    # 3. Formatting
    plt.title('Number of Trials per Block')
    plt.xlabel('Block Number')
    plt.ylabel('Total Trials')
    
    # Force the X-axis to only show whole numbers (since you can't have Block 1.5)
    plt.xticks(block_numbers)
    
    # Add a subtle grid to make it easier to read across
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    
    return fig

def plot_y_position_over_time(data, participant_label=""):
    """
    Plots the ball's relative y-position (ball_y - camera_y) over time
    for each block of a given participant.
    """
    fig, ax = plt.subplots(figsize=(14, 6), dpi=120)

    for block_num, block in enumerate(data['blocks']):
        if block_num == 0:
            continue

        game_states = block.get('game_states', {})
        state_times = np.array(game_states.get('time', []))
        ball_y_coords = np.array(game_states.get('ball_y', []))
        camera_y_coords = np.array(game_states.get('camera_y', []))

        if len(state_times) == 0:
            continue

        relative_y = ball_y_coords - camera_y_coords
        t_start = state_times[0]
        t_norm = (state_times - t_start) / 1000

        ax.plot(t_norm, relative_y, label=f'Block {block_num}', alpha=0.7)

    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Relative Ball Y Position')
    ax.set_title(f'Ball Y Position Over Time \u2014 {participant_label}')
    ax.legend(loc='best', fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()
    return fig


# %% [markdown]
# # Merging Shitty Data Functions

# %%
import os
import glob
import json
from collections import defaultdict


# %%
def participant_recordings(folder_path, participant_id=None, file_glob=None):
    """Load opaque task recordings by metadata while accepting legacy filenames."""
    pattern = file_glob or os.path.join(folder_path, "*.json")
    for path in glob.glob(pattern):
        basename = os.path.basename(path)
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as exc:
            print(f"Error reading {path}: {exc}")
            continue
        if not isinstance(data, dict) or "blocks" not in data:
            continue
        subject = data.get("subject_id")
        recording = data.get("recording_id")
        if not isinstance(recording, str) or not recording:
            recording = None
        if file_glob is None and participant_id is not None:
            metadata_matches = isinstance(subject, str) and subject.startswith(participant_id)
            legacy_matches = recording is None and basename.startswith(participant_id)
            if not metadata_matches and not legacy_matches:
                continue
        yield recording or basename[:30], path, data


def merge_participant_files(folder_path, participant_id=None, file_glob=None):
    """
    Filter by participant metadata or a legacy filename prefix.
    Group new files by recording ID and legacy files by their original filename prefix.

    Prints merge statistics including:
      - total_repeats: number of times a (block, trial) pair was encountered
        that already existed in the merged state
      - cloned_repeats: repeats where the incoming trial has the same timestamp
        as the existing one — typically snapshots of already-finished blocks
        saved again without new play data
      - updated_repeats: repeats where the timestamp differs — usually blocks
        the participant was actively playing between saves, or data from
        a different session (WebSocket reconnect) with genuinely new timestamps

    Returns {recording_or_legacy_group: merged_data} dict.
    """
    groups = defaultdict(list)
    for group, path, _ in participant_recordings(folder_path, participant_id, file_glob):
        groups[group].append(path)
    if not groups:
        print("No files found")
        return {}

    def get_trial_timestamp(trial):
        if 'timePassedThru' in trial:
            return ('timePassedThru', trial['timePassedThru'])
        if 'events' in trial and len(trial['events']) > 0:
            ev = trial['events'][0]
            for key in ('time', 'timeBallFirstTouched'):
                if key in ev:
                    return (key, ev[key])
        return None

    def timestamps_match(a, b):
        if a is None or b is None:
            return False
        return a[0] == b[0] and abs(a[1] - b[1]) < 1e-6

    all_merged = {}
    for prefix, paths in groups.items():
        merged_blocks = {}
        metadata = {}
        total_processed = 0
        total_repeats = 0
        cloned_repeats = 0
        updated_repeats = 0

        for path in paths:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            metadata.update({key: data[key] for key in
                             ("subject_id", "participant_code", "recording_id", "session_started_at", "session_completed_at")
                             if key in data})
            for block in data['blocks']:
                b_idx = block.get('block_index')
                if b_idx is None:
                    continue
                if b_idx not in merged_blocks:
                    merged_blocks[b_idx] = {'meta': {}, 'trials': {}}

                for k, v in block.items():
                    if k not in ('block_index', 'trials'):
                        merged_blocks[b_idx]['meta'][k] = v

                if 'trials' not in block:
                    continue
                for trial in block['trials']:
                    t_idx = trial.get('index')
                    if t_idx is not None:
                        total_processed += 1
                        if t_idx in merged_blocks[b_idx]['trials']:
                            total_repeats += 1
                            existing = merged_blocks[b_idx]['trials'][t_idx]
                            existing_ts = get_trial_timestamp(existing)
                            incoming_ts = get_trial_timestamp(trial)
                            if timestamps_match(existing_ts, incoming_ts):
                                cloned_repeats += 1
                            else:
                                updated_repeats += 1
                        merged_blocks[b_idx]['trials'][t_idx] = trial

        # Convert to sorted list form
        final_data = {**metadata, "blocks": []}
        for b_idx in sorted(merged_blocks.keys()):
            block_dict = {'block_index': b_idx}
            block_dict.update(merged_blocks[b_idx]['meta'])
            block_dict['trials'] = [
                merged_blocks[b_idx]['trials'][t_idx]
                for t_idx in sorted(merged_blocks[b_idx]['trials'])
            ]
            final_data['blocks'].append(block_dict)

        unique_trials = sum(len(merged_blocks[b]['trials']) for b in merged_blocks)
        unique_blocks = len(merged_blocks)

        print(f"Recording {prefix}: {len(paths)} files -> {total_repeats} repeated trials, "
              f"{unique_trials} unique trials, {unique_blocks} unique blocks")
        if total_repeats > 0:
            print(f"  Of repeats: {cloned_repeats} cloned (same timestamp), "
                  f"{updated_repeats} updated (different timestamp)")

        all_merged[prefix] = final_data

    return all_merged


# %%
def save_merged_participants(merged_dict, output_dir='../data/cloud_study'):
    """
    Save each participant's cleaned merged data as a JSON file in output_dir.

    Filenames use an optional three-letter code and a randomly generated ID.
    """
    os.makedirs(output_dir, exist_ok=True)
    saved = []
    import re
    from uuid import uuid4
    for group, data in merged_dict.items():
        code = next((value.upper() for value in (data.get("participant_code"), data.get("subject_id"))
                     if isinstance(value, str) and re.fullmatch(r"[A-Za-z]{3}", value)), None)
        prefix = f"{code}-" if code else ""
        out_path = os.path.join(output_dir, f"{prefix}merged-{uuid4().hex}_cleaned.json")
        with open(out_path, "x", encoding="utf-8") as f:
            json.dump({"source_group": group, **data}, f)
        saved.append(out_path)
        print(f'Saved {out_path}')
    print(f'Done — {len(saved)} participant file(s) written to {output_dir}/')
    return saved


# %%
def get_trial_timestamp(trial):
    if 'timePassedThru' in trial:
        return ('timePassedThru', trial['timePassedThru'])
    if 'events' in trial and len(trial['events']) > 0:
        ev = trial['events'][0]
        for key in ('time', 'timeBallFirstTouched'):
            if key in ev:
                return (key, ev[key])
    return None

def timestamps_match(a, b):
    if a is None or b is None:
        return False
    return a[0] == b[0] and abs(a[1] - b[1]) < 1e-6

def report_repeated_trials(folder_path, participant_id=None, file_glob=None):
    """
    For each participant, prints the start time and end time of each raw file
    so you can see the active recording window per file and how they overlap.

    If participant_id is given, only that participant is analyzed (like
    merge_participant_files). If file_glob is given, uses that glob directly.
    Otherwise all .json files in folder_path are scanned.

    Does NOT merge — only inspects raw files.
    """
    groups = defaultdict(list)
    for group, path, _ in participant_recordings(folder_path, participant_id, file_glob):
        groups[group].append(path)
    if not groups:
        print("No files found")
        return

    for prefix, fp_list in groups.items():
        print(f"\n{'='*72}")
        print(f"Participant: {prefix}  ({len(fp_list)} files)")
        print(f"{'='*72}")

        file_times = []
        for fi, path in enumerate(fp_list):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            timestamps = []
            for block in data.get('blocks', []):
                for trial in block.get('trials', []):
                    ts = get_trial_timestamp(trial)
                    if ts is not None:
                        timestamps.append(ts[1])
            if timestamps:
                file_times.append((fi, min(timestamps), max(timestamps)))
            else:
                file_times.append((fi, None, None))

        print(f"  {'File':>3}  {'Start (ms)':>14}  {'End (ms)':>14}  {'Duration (s)':>14}  {'Filename':<30}")
        print(f"  {'-'*3}  {'-'*14}  {'-'*14}  {'-'*14}  {'-'*30}")
        for fi, start, end in file_times:
            fname = os.path.basename(fp_list[fi])
            if start is not None:
                dur = (end - start) / 1000
                print(f"  {fi:>3}  {start:>14.2f}  {end:>14.2f}  {dur:>14.2f}  {fname}")
            else:
                print(f"  {fi:>3}  {'N/A':>14}  {'N/A':>14}  {'N/A':>14}  {fname}")

        # Gap analysis
        if len(file_times) > 1:
            print(f"\n  Gaps between consecutive files:")
            for i in range(len(file_times) - 1):
                _, _, end_cur = file_times[i]
                _, start_next, _ = file_times[i + 1]
                if end_cur is not None and start_next is not None:
                    gap = (start_next - end_cur) / 1000
                    gap_str = f"{gap:.1f}s"
                    if gap > 60:
                        gap_str = f"{gap/60:.1f}min ({gap_str})"
                    print(f"    File {i} -> {i+1}: gap of {gap_str}")


# %%
# ---------------------- Validity check (all participants) --------------
# Run once to check every merged participant in a folder:
#
#     check_validity("data/logs_sorted/short_trials_experiment_nodrift")
#
# It reads each `*_cleaned.json`, computes per-participant validity metrics
# (blocks/trials, completion vs. the experiment config, deaths, task
# engagement, unexpected drift), prints a table, and returns it as a DataFrame.


def _repo_root():
    return Path(__file__).resolve().parent.parent


def _resolve_folder(folder_path):
    """Accept a path relative to the cwd or to the repo root."""
    p = Path(folder_path)
    if p.exists():
        return p
    alt = _repo_root() / folder_path
    return alt if alt.exists() else p


def _participant_validity(data, name, expected=None, min_p_closer=0.55,
                          min_decisions=20):
    """Compute validity metrics for one merged participant (pre-loaded data)."""
    blocks = data.get("blocks", [])

    # experimental blocks have >4 levels; practice/calibration have <=4
    exp_blocks = [b for b in blocks if len(b.get("trials", [])) > 4]
    n_trials = sum(len(b.get("trials", [])) for b in blocks)
    n_exp_trials = sum(len(b.get("trials", [])) for b in exp_blocks)

    # deaths: empty trials in experimental blocks, skipping the first 4
    # calibration trials of each block (mirrors plot_deaths_per_block)
    deaths = 0
    for b in exp_blocks:
        for j, t in enumerate(b.get("trials", [])):
            if j >= 4 and not t.get("events"):
                deaths += 1

    # engagement: on 2-hole choice trials, did they choose the closer hole?
    closer = farther = 0
    for b in blocks:
        prev_hole = None
        for t in b.get("trials", []):
            evs = t.get("events", [])
            if not evs:
                continue
            chosen = evs[0].get("holeUsed")
            holes = t.get("hole_locations")
            if (prev_hole is not None and holes is not None and len(holes) == 2
                    and chosen in holes):
                d0, d1 = abs(holes[0] - prev_hole), abs(holes[1] - prev_hole)
                if d0 != d1:
                    if (chosen == holes[0]) == (d0 < d1):
                        closer += 1
                    else:
                        farther += 1
            prev_hole = chosen
    n_dec = closer + farther
    p_closer = (closer / n_dec) if n_dec else float("nan")

    # unexpected drift: any event recorded in camera mode 1 (drift)
    drift_levels = sum(1 for b in blocks for t in b.get("trials", [])
                       for ev in t.get("events", []) if ev.get("modeIndex", 0) == 1)

    times = [ev["time"] for b in blocks for t in b.get("trials", [])
             for ev in t.get("events", []) if "time" in ev]
    median_rt = float(np.median(np.diff(times))) if len(times) > 1 else float("nan")

    # completion is reported separately from data usability
    complete = None
    if expected and expected.get("exp_blocks"):
        complete = len(exp_blocks) >= expected["exp_blocks"]

    issues = []
    if n_dec < min_decisions:
        issues.append(f"too few decisions ({n_dec})")
    elif p_closer < min_p_closer:
        issues.append("low engagement")
    if drift_levels:
        issues.append("unexpected drift")

    return {
        "participant": name,
        "blocks": len(blocks),
        "exp_blocks": len(exp_blocks),
        "complete": "" if complete is None else ("yes" if complete else "no"),
        "trials": n_trials,
        "exp_trials": n_exp_trials,
        "deaths": deaths,
        "decisions": n_dec,
        "p_closer": round(p_closer, 3) if p_closer == p_closer else None,
        "median_rt_ms": round(median_rt, 1) if median_rt == median_rt else None,
        "drift_levels": drift_levels,
        "valid": "yes" if not issues else "no",
        "issues": "; ".join(issues),
    }


# ------------------------------- plots ---------------------------------
# One figure of each validity plot, per participant.

def _save_fig(fig, path, dpi=120):
    """Save `fig` (or the current figure) if it has content; True on save."""
    if fig is None:
        fig = plt.gcf()
    if fig is None or not fig.get_axes():
        return False
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return True


def _participant_plots(data, name, out_dir):
    """Write one of each validity plot for a participant. Returns {plot: path}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = {}

    # suppress plt.show() so plotting never blocks or pops up windows
    _orig_show = plt.show
    plt.show = lambda *a, **k: None
    try:
        def _do(key, fn, *args, **kwargs):
            try:
                fig = fn(*args, **kwargs)
                if _save_fig(fig, out_dir / f"{key}.png"):
                    made[key] = str(out_dir / f"{key}.png")
            except Exception as e:
                print(f"    [{name}] {key} failed: {e}")

        _do("trials_per_block", plot_trials_per_block, data)
        _do("deaths_per_block", plot_deaths_per_block, data)
        _do("switch_distribution", plot_switch_distribution, data)
        _do("y_position_over_time", plot_y_position_over_time, data,
            participant_label=name)

        choices = None
        try:
            choices = compare_greedy_vs_rollout(data)
        except Exception as e:
            print(f"    [{name}] choices failed: {e}")

        if choices is not None and len(choices):
            _do("psychometric", plot_psychometric_curve,
                choices[:, 0] - choices[:, 1], choices[:, -1])
            _do("rt_residuals", plot_rt_residuals_histogram, choices,
                rt_regression_type="minimum")
    finally:
        plt.show = _orig_show
        plt.close("all")
    return made


def check_validity(folder_path, experiment_config=None, pattern="*_cleaned.json",
                   min_p_closer=0.55, min_decisions=20,
                   make_plots=True, plot_dir=None):
    """Check the validity of every merged participant in `folder_path` in one call.

    `experiment_config` defaults to `app/configs/<folder name>.json` when that
    file exists, which supplies the expected number of experimental blocks.

    When `make_plots` is True, one of each validity plot (trials/block,
    deaths/block, switch distribution, y-position, psychometric curve, RT
    residuals) is written to `<plot_dir>/<participant>/`; `plot_dir` defaults
    to `<folder>/validity_plots`.

    Returns the per-participant results as a pandas DataFrame.
    """
    folder = _resolve_folder(folder_path)
    files = sorted(folder.glob(pattern))
    if not files:
        print(f"No files matching {pattern!r} in {folder}")
        return pd.DataFrame()

    if experiment_config is None:
        cand = _repo_root() / "app" / "configs" / f"{folder.name}.json"
        experiment_config = cand if cand.exists() else None

    expected = None
    if experiment_config:
        cfg = json.load(open(experiment_config, encoding="utf-8"))
        exp_blocks = [b for b in cfg if len(b.get("levels", [])) > 4]
        expected = {
            "exp_blocks": len(exp_blocks),
            "exp_trials": sum(len(b.get("levels", [])) for b in exp_blocks),
        }

    if plot_dir is None:
        plot_dir = folder / "validity_plots"
    plot_dir = Path(plot_dir)

    rows = []
    for f in files:
        data = json.load(open(f, encoding="utf-8"))
        name = f.stem.replace("_cleaned", "")
        row = _participant_validity(data, name, expected,
                                    min_p_closer, min_decisions)
        if make_plots:
            made = _participant_plots(data, name, plot_dir / name)
            row["plots"] = len(made)
        rows.append(row)
    df = pd.DataFrame(rows)

    print(f"\n=== Validity check: {len(df)} participant(s) in {folder} ===")
    if experiment_config:
        print(f"Expected (from {Path(experiment_config).name}): "
              f"{expected['exp_blocks']} experimental blocks, "
              f"{expected['exp_trials']} levels")
    print(df.to_string(index=False))
    n_valid = int((df["valid"] == "yes").sum())
    n_complete = int((df["complete"] == "yes").sum())
    print(f"\n{n_valid}/{len(df)} usable (engagement/drift ok); "
          f"{n_complete}/{len(df)} complete")
    if make_plots:
        print(f"Plots written to {plot_dir}")
    return df


# %%
# Legacy exploratory demo (preserved; call exploratory_demo() manually).
def exploratory_demo(data_dir='../data/cloud_study/v2'):
    all_participant_data = merge_participant_files(
        data_dir, file_glob=os.path.join(data_dir, '*.json'))
    # save_merged_participants(all_participant_data, data_dir)
    report_repeated_trials(data_dir, 'EA4EE5B954A749C8BEED8F06A43F582C')
    prefixes = list(all_participant_data.keys())
    prefix = prefixes[4] if prefixes else None
    data = all_participant_data[prefix] if prefix else {'blocks': []}
    print(f"Analyzing participant: {prefix}")
    choices = compare_greedy_vs_rollout(data, only_use_disagreements=False)
    plot_rt_residuals_histogram(choices, rt_regression_type='minimum')
    plot_switch_distribution(data)
    plot_psychometric_curve(choices[:, 0] - choices[:, 1], choices[:, -1])
    plot_trials_per_block(data)
    plot_deaths_per_block(data)
    plot_y_position_over_time(data, participant_label=prefix)
    return data


# %%
def plot_deaths_per_block(data, fig=None):
    """
    Plots the number of deaths (active gameplay trials with no events) per block.
    Skips block 0 (instruction block), pure calibration blocks (exactly 4 trials),
    and the first 4 calibration trials within each remaining block.
    """
    block_numbers = []
    death_counts = []

    for i, block in enumerate(data['blocks']):
        if i == 0:
            continue

        trials = block.get('trials', [])
        if len(trials) == 4:
            continue

        deaths = 0
        for j, trial in enumerate(trials):
            if j < 4:
                continue
            if 'events' not in trial or len(trial.get('events', [])) == 0:
                deaths += 1

        block_numbers.append(i + 1)
        death_counts.append(deaths)

    if fig is None:
        fig = plt.figure(figsize=(8, 5), dpi=300)

    plt.bar(block_numbers, death_counts, color='tomato', edgecolor='black', alpha=0.8)

    plt.title('Number of Deaths per Block')
    plt.xlabel('Block Number')
    plt.ylabel('Deaths')

    plt.xticks(block_numbers)
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()

    return fig


# %%
def plot_y_position_for_participant(participant_prefix, data_dir='../data/cloud_study'):
    """
    Loads a participant by metadata or a legacy filename prefix.
    """
    recordings = participant_recordings(data_dir, participant_prefix)
    match = next(recordings, None)
    if match is None:
        print(f"No files found matching '{participant_prefix}' in {data_dir}/")
        return
    _, _, data = match
    plot_y_position_over_time(data, participant_label=participant_prefix)


# %%
# Run the validity check on all participants in the nodrift study (one call).
check_validity("data/logs_sorted/short_trials_experiment_nodrift")

# %%
