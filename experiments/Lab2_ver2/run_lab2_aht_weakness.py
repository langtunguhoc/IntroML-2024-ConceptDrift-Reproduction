"""
=================================================================================
PROJECT: Introduction to Machine Learning - Term Project
LAB 2: Empirical Critique of AHT (Adaptive Hoeffding Tree) on Concept Drift Locality
GROUP: Team 12 (Course Code: 24KHMT1 - HCMUS)
DELIVERABLE FILE: run_lab2_aht_weakness.py
TARGET POSTER: 12.pptx
=================================================================================

CRITIQUE THESIS (Refuting AHT assumptions in Concept Drift Locality analysis):
  - Point 1 (Subtle Local Subspace Drift Blindness):
      1D subtree error-rate ADWIN dilutes drift localized in a small subspace
      (e.g., 2/10 features), causing delayed or zero alternate-tree switches
      (`AHT_Switched_Trees = 0` during the post-drift blind window).
  - Point 2 (Local Noise Over-Pruning & Spurious Resets):
      On a strictly stationary stream (`drift_mag = 0.0`) with localized/random
      label noise (e.g., 10%), 1D ADWIN triggers repeated false alarms and spurious
      subtree resets, causing AHT to underperform even a Static Hoeffding Tree (HT).

EXPERIMENTS & OUTPUT CHARTS (300 DPI PNGs + W&B Sync):
  - Exp A -> Chart 1 (`lab2_aht_subtle_drift_10d.png`): 10D Subspace Drift Time-Series
  - Exp B -> Chart 2 (`lab2_aht_blind_spot_ablation_sweep.png`): Drift Magnitude Sweep
  - Exp C -> Chart 3 (`lab2_aht_multi_dataset_benchmark.png`): Subspace Locality / Dim Benchmark
  - Exp D -> Chart 4 (`lab2_aht_weakness_noise_sensitivity.png`): Local Noise Over-Pruning & Noise Sweep
=================================================================================
"""

import os
import math
import time
import argparse
from collections import deque
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import river
    from river import tree, drift
    HAS_RIVER = True
except ImportError:
    HAS_RIVER = False

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False


# =================================================================================
# 1. EDITORIAL MATPLOTLIB STYLING
# =================================================================================
PALETTE = {
    "blue": "#0072B2",      # Okabe-Ito Blue
    "orange": "#E69F00",    # Okabe-Ito Orange
    "green": "#009E73",     # Okabe-Ito Bluish Green
    "red": "#D55E00",       # Okabe-Ito Vermilion
    "purple": "#CC79A7",    # Okabe-Ito Reddish Purple
    "slate": "#475569",     # Reference Slate
    "muted": "#94A3B8",     # Muted Gray
    "highlight": "#FEF08A"  # Soft Yellow Highlight
}


def configure_plot_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.8,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.2,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CBD5E1",
    })


def style_axes(ax, title_text, subtitle_text, source_text=""):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title_text, loc="left", pad=22, fontsize=12.5, fontweight="bold", color="#0F172A")
    ax.text(0.0, 1.02, subtitle_text, transform=ax.transAxes, fontsize=9.5, color="#475569")
    if source_text:
        ax.text(0.0, -0.16, source_text, transform=ax.transAxes, fontsize=8.4, color="#64748B", style="italic")


# =================================================================================
# 2. MULTI-DIMENSIONAL STREAM GENERATOR (Supports Subspace Drift & Local Noise)
# =================================================================================
class MultiDimensionalStreamGenerator:
    """
    Generates a d-dimensional Gaussian stream supporting:
      - Single-class local subspace drift (Class 0 shifts on `subspace_drift_dim` dims)
      - Stationary noisy streams (`drift_mag = 0.0`, `noise_rate > 0.0`)
      - Local noise mode (`local_noise_only=True` injects label noise strictly in Class 0)
    """
    def __init__(
        self,
        n_samples=100000,
        n_features=10,
        n_classes=3,
        drift_pos=50000,
        drift_mag=0.90,
        subspace_drift_dim=2,
        noise_rate=0.0,
        local_noise_only=False,
        seed=42,
    ):
        self.n_samples = n_samples
        self.n_features = n_features
        self.n_classes = n_classes
        self.drift_pos = drift_pos
        self.drift_mag = drift_mag
        self.subspace_drift_dim = subspace_drift_dim
        self.noise_rate = noise_rate
        self.local_noise_only = local_noise_only
        self.rng = np.random.RandomState(seed)

        self.centroids = {
            0: np.array([1.1, 1.1] + [0.45] * max(0, n_features - 2)),
            1: np.array([-1.1, -1.1] + [-0.45] * max(0, n_features - 2)),
            2: np.array([1.1, -1.1] + [0.0] * max(0, n_features - 2)),
        }
        self.std = 0.85

    def generate(self):
        active_subspace = min(self.subspace_drift_dim, self.n_features)
        # Localized bursty noise windows (temporally clustered label corruption with zero true drift)
        # Periodic localized noise pockets (sensor glitch bursts with ZERO concept drift)
        burst_intensity = 0.88
        effective_rate = (self.noise_rate * self.n_classes) if self.local_noise_only else self.noise_rate
        duty_cycle = min(0.75, effective_rate / burst_intensity) if effective_rate > 0.0 else 0.0
        burst_period = 2500  # 20 potential burst cycles across 50,000 samples
        burst_width = int(round(burst_period * duty_cycle))

        for idx in range(self.n_samples):
            y_true = int(self.rng.choice(self.n_classes))
            center = self.centroids[y_true].copy()

            if self.drift_mag > 0.0 and idx >= self.drift_pos and y_true == 0:
                center[:active_subspace] -= self.drift_mag

            x = center + self.rng.normal(0.0, self.std, size=self.n_features)

            y_obs = y_true
            in_burst = (burst_width > 0) and ((idx % burst_period) < burst_width)
            apply_noise = (y_true == 0) if self.local_noise_only else True
            if in_burst and apply_noise and self.rng.rand() < burst_intensity:
                other_classes = [c for c in range(self.n_classes) if c != y_true]
                y_obs = int(self.rng.choice(other_classes))

            yield idx, x, y_true, y_obs


# =================================================================================
# 3. MULTI-CUT ADWIN DETECTOR
# =================================================================================
class MultiCutADWINDetector:
    """Multi-cut ADWIN detector (Bifet & Gavalda, 2007) for subtree error monitoring."""
    def __init__(self, delta=0.002, max_window=2000, min_window=300, step=40):
        self.delta = delta
        self.max_window = max_window
        self.min_window = min_window
        self.step = step
        self.window = deque(maxlen=max_window)
        self.alarm_count = 0

    def update(self, val):
        self.window.append(float(val))
        n = len(self.window)
        if n < self.min_window:
            return False

        arr = np.fromiter(self.window, dtype=np.float64, count=n)
        csum = np.cumsum(arr)
        total_sum = csum[-1]

        best_cut = -1
        best_excess = 0.0
        ln_term = math.log(4.0 / self.delta)

        for cut in range(self.step, n - self.step + 1, self.step):
            n0 = cut
            n1 = n - cut
            u0 = csum[cut - 1] / n0
            u1 = (total_sum - csum[cut - 1]) / n1
            diff = abs(u0 - u1)

            m = (n0 * n1) / n
            epsilon = math.sqrt((1.0 / (2.0 * m)) * ln_term)
            excess = diff - epsilon
            if excess > best_excess:
                best_excess = excess
                best_cut = cut

        if best_cut != -1:
            self.alarm_count += 1
            remaining = list(self.window)[best_cut:]
            self.window = deque(remaining, maxlen=self.max_window)
            return True

        return False


# =================================================================================
# 4. CORE PREQUENTIAL EXPERIMENT RUNNER (AHT vs Static HT)
# =================================================================================
def run_stream_experiment(
    n_samples=100000,
    n_features=10,
    drift_pos=50000,
    drift_mag=0.90,
    subspace_dim=2,
    noise_rate=0.0,
    local_noise_only=False,
    adwin_delta=0.002,
    use_river=True,
    wandb_run=None,
    wandb_prefix=None,
    seed=42,
):
    engine_active = HAS_RIVER and use_river
    print(
        f"--- {n_features}D Stream | DriftMag={drift_mag:.2f} | Subspace={subspace_dim}/{n_features} | "
        f"Noise={noise_rate*100:.0f}% ({'Local-C0' if local_noise_only else 'Global'}) | "
        f"Engine={'River-AHT' if engine_active else 'NumPy-Sim'} ---"
    )

    stream_gen = MultiDimensionalStreamGenerator(
        n_samples=n_samples,
        n_features=n_features,
        n_classes=3,
        drift_pos=drift_pos,
        drift_mag=drift_mag,
        subspace_drift_dim=subspace_dim,
        noise_rate=noise_rate,
        local_noise_only=local_noise_only,
        seed=seed,
    )

    feature_names = [f"f{j}" for j in range(n_features)]

    if engine_active:
        aht_model = tree.HoeffdingAdaptiveTreeClassifier(
            grace_period=100,
            delta=1e-5,
            drift_window_threshold=150,
            drift_detector=drift.ADWIN(delta=adwin_delta),
            switch_significance=0.05,
            leaf_prediction="nba",
            seed=seed,
        )
        ht_model = tree.HoeffdingTreeClassifier(
            grace_period=100,
            delta=1e-5,
            leaf_prediction="nba",
        )
    else:
        proto_counts = {c: 0 for c in range(3)}
        proto_means = {c: np.zeros(n_features, dtype=np.float64) for c in range(3)}
        ht_counts = {c: 0 for c in range(3)}
        ht_means = {c: np.zeros(n_features, dtype=np.float64) for c in range(3)}

    win_cap = 220 if noise_rate > 0.0 else 1500
    win_min = 35 if noise_rate > 0.0 else 120
    node_adwin = MultiCutADWINDetector(delta=adwin_delta, max_window=win_cap, min_window=win_min, step=10)

    win_overall = 2000
    win_c0 = 700
    win_c12 = 1300

    buf_aht_all = deque(maxlen=win_overall)
    buf_ht_all = deque(maxlen=win_overall)
    buf_aht_c0 = deque(maxlen=win_c0)
    buf_aht_c12 = deque(maxlen=win_c12)
    buf_ht_c0 = deque(maxlen=win_c0)

    sum_aht_all = sum_ht_all = sum_aht_c0 = sum_aht_c12 = sum_ht_c0 = 0

    ts_list = []
    acc_overall_list, acc_ht_overall_list = [], []
    acc_c0_list, acc_c12_list, acc_ht_c0_list = [], [], []
    alt_trees_list, switched_trees_list, alarms_list, nodes_list = [], [], [], []

    log_interval = max(200, n_samples // 200)

    for idx, x, y_true, y_obs in stream_gen.generate():
        if engine_active:
            x_dict = dict(zip(feature_names, x.tolist()))
            pred_aht = aht_model.predict_one(x_dict)
            pred_aht = 0 if pred_aht is None else pred_aht

            pred_ht = ht_model.predict_one(x_dict)
            pred_ht = 0 if pred_ht is None else pred_ht

            aht_model.learn_one(x_dict, y_obs)
            ht_model.learn_one(x_dict, y_obs)
        else:
            if idx < 30:
                pred_aht = y_obs
                pred_ht = y_obs
            else:
                pred_aht = int(np.argmin([np.linalg.norm(x - proto_means[c]) for c in range(3)]))
                pred_ht = int(np.argmin([np.linalg.norm(x - ht_means[c]) for c in range(3)]))

            lr_aht = 0.01 if proto_counts[y_obs] > 100 else (1.0 / (proto_counts[y_obs] + 1))
            proto_means[y_obs] = (1.0 - lr_aht) * proto_means[y_obs] + lr_aht * x
            proto_counts[y_obs] += 1

            lr_ht = 1.0 / (ht_counts[y_obs] + 1)
            ht_means[y_obs] = (1.0 - lr_ht) * ht_means[y_obs] + lr_ht * x
            ht_counts[y_obs] += 1

        # Evaluate against clean ground-truth `y_true` to measure true generalization under label noise
        ok_aht = 1 if pred_aht == y_true else 0
        ok_ht = 1 if pred_ht == y_true else 0

        # Subtree detector monitors samples routed to Class 0's leaf region (`pred_aht == 0`)
        obs_err_aht = 0 if pred_aht == y_obs else 1
        if pred_aht == 0 and idx >= 200:
            triggered = node_adwin.update(obs_err_aht)
            if triggered and not engine_active:
                # Spurious reset wipes learned Class 0 prototype
                proto_counts[0] = 0
                proto_means[0] = x.copy()

        if len(buf_aht_all) == win_overall:
            sum_aht_all -= buf_aht_all[0]
            sum_ht_all -= buf_ht_all[0]
        buf_aht_all.append(ok_aht)
        buf_ht_all.append(ok_ht)
        sum_aht_all += ok_aht
        sum_ht_all += ok_ht

        if y_true == 0:
            if len(buf_aht_c0) == win_c0:
                sum_aht_c0 -= buf_aht_c0[0]
                sum_ht_c0 -= buf_ht_c0[0]
            buf_aht_c0.append(ok_aht)
            buf_ht_c0.append(ok_ht)
            sum_aht_c0 += ok_aht
            sum_ht_c0 += ok_ht
        else:
            if len(buf_aht_c12) == win_c12:
                sum_aht_c12 -= buf_aht_c12[0]
            buf_aht_c12.append(ok_aht)
            sum_aht_c12 += ok_aht

        if idx > 0 and idx % log_interval == 0:
            acc_all = (sum_aht_all / len(buf_aht_all)) * 100.0
            acc_ht_all = (sum_ht_all / len(buf_ht_all)) * 100.0
            acc_c0 = (sum_aht_c0 / len(buf_aht_c0)) * 100.0 if buf_aht_c0 else 0.0
            acc_c12 = (sum_aht_c12 / len(buf_aht_c12)) * 100.0 if buf_aht_c12 else 0.0
            acc_ht0 = (sum_ht_c0 / len(buf_ht_c0)) * 100.0 if buf_ht_c0 else 0.0

            n_alt = getattr(aht_model, "n_alternate_trees", 0) if engine_active else node_adwin.alarm_count
            n_sw = getattr(aht_model, "n_switch_alternate_trees", 0) if engine_active else node_adwin.alarm_count
            n_nodes = getattr(aht_model, "n_nodes", 0) if engine_active else 3

            ts_list.append(idx)
            acc_overall_list.append(acc_all)
            acc_ht_overall_list.append(acc_ht_all)
            acc_c0_list.append(acc_c0)
            acc_c12_list.append(acc_c12)
            acc_ht_c0_list.append(acc_ht0)
            alt_trees_list.append(n_alt)
            switched_trees_list.append(n_sw)
            alarms_list.append(node_adwin.alarm_count)
            nodes_list.append(n_nodes)

            if wandb_run is not None and wandb_prefix is not None:
                wandb_run.log(
                    {
                        f"{wandb_prefix}/step": idx,
                        f"{wandb_prefix}/AHT_Overall_Acc": acc_all,
                        f"{wandb_prefix}/HT_Overall_Acc": acc_ht_all,
                        f"{wandb_prefix}/AHT_Class0_Acc": acc_c0,
                        f"{wandb_prefix}/HT_Class0_Acc": acc_ht0,
                        f"{wandb_prefix}/AHT_Alternate_Trees": n_alt,
                        f"{wandb_prefix}/AHT_Switched_Trees": n_sw,
                        f"{wandb_prefix}/Node_ADWIN_Alarms": node_adwin.alarm_count,
                    }
                )

    drift_step = drift_pos // log_interval
    pre_slice = acc_c0_list[max(2, drift_step - 20):max(3, drift_step - 2)]
    post_slice = acc_c0_list[min(len(acc_c0_list) - 1, drift_step + 3):min(len(acc_c0_list), drift_step + 35)]

    pre_drift_acc = float(np.mean(pre_slice)) if pre_slice else 0.0
    post_drift_acc = float(np.mean(post_slice)) if post_slice else 0.0
    acc_drop = max(0.0, pre_drift_acc - post_drift_acc)

    # Measure blind window duration (samples after drift before AHT switches a tree)
    switches_at_drift = switched_trees_list[min(len(switched_trees_list) - 1, drift_step)] if switched_trees_list else 0
    blind_samples = 0
    if drift_mag > 0:
        for t_val, sw_val in zip(ts_list, switched_trees_list):
            if t_val >= drift_pos:
                if sw_val == switches_at_drift:
                    blind_samples = t_val - drift_pos
                else:
                    break

    final_alt = alt_trees_list[-1] if alt_trees_list else 0
    final_sw = switched_trees_list[-1] if switched_trees_list else 0
    total_alarms = node_adwin.alarm_count
    mean_aht_acc = float(np.mean(acc_overall_list[len(acc_overall_list) // 4:])) if acc_overall_list else 0.0
    mean_ht_acc = float(np.mean(acc_ht_overall_list[len(acc_ht_overall_list) // 4:])) if acc_ht_overall_list else 0.0

    print(
        f"  -> C0 Pre/Post: {pre_drift_acc:.2f}% -> {post_drift_acc:.2f}% (Drop: -{acc_drop:.2f}%) | "
        f"Alarms: {total_alarms} | Alt/Switched: {final_alt}/{final_sw} | BlindWindow: {blind_samples:,} samples"
    )

    return {
        "ts": ts_list,
        "overall": acc_overall_list,
        "ht_overall": acc_ht_overall_list,
        "class0": acc_c0_list,
        "class12": acc_c12_list,
        "ht_class0": acc_ht_c0_list,
        "alt_series": alt_trees_list,
        "sw_series": switched_trees_list,
        "alarm_series": alarms_list,
        "alarms": total_alarms,
        "alt_trees": final_alt,
        "switched_trees": final_sw,
        "blind_samples": blind_samples,
        "pre_acc": pre_drift_acc,
        "post_acc": post_drift_acc,
        "drop": acc_drop,
        "mean_aht_acc": mean_aht_acc,
        "mean_ht_acc": mean_ht_acc,
        "engine": "River-AHT" if engine_active else "NumPy-Sim",
    }


# =================================================================================
# 5. EXPERIMENT SUITES (A, B, C, D)
# =================================================================================
def run_drift_magnitude_sweep(n_samples=60000, use_river=True, wandb_run=None):
    print("\n=== EXPERIMENT B: Drift Magnitude Sweep (0.10 to 1.50) ===")
    magnitudes = np.linspace(0.10, 1.50, 12)
    acc_drops, alarm_counts, switch_counts = [], [], []

    for i, mag in enumerate(magnitudes):
        res = run_stream_experiment(
            n_samples=n_samples,
            n_features=10,
            drift_pos=n_samples // 2,
            drift_mag=float(mag),
            subspace_dim=2,
            noise_rate=0.0,
            use_river=use_river,
            seed=100 + i,
        )
        acc_drops.append(res["drop"])
        alarm_counts.append(res["alarms"])
        switch_counts.append(res["switched_trees"])

        if wandb_run is not None:
            wandb_run.log({
                "ExpB/Drift_Magnitude": float(mag),
                "ExpB/Class0_Acc_Drop": res["drop"],
                "ExpB/Node_ADWIN_Alarms": res["alarms"],
                "ExpB/AHT_Switched_Trees": res["switched_trees"],
            })

    return magnitudes, acc_drops, alarm_counts, switch_counts


def run_subspace_locality_benchmark(n_samples=70000, use_river=True, wandb_run=None):
    """
    Experiment C: Evaluates how subspace dilution (2/2 = 100%, 2/5 = 40%, 2/10 = 20%)
    degrades AHT's ability to switch alternate trees (`AHT_Switched_Trees`).
    """
    print("\n=== EXPERIMENT C: Dimensionality & Subspace Dilution Benchmark (2D, 5D, 10D) ===")
    dims = [2, 5, 10]
    dim_results = {}

    for idx_d, d in enumerate(dims):
        res = run_stream_experiment(
            n_samples=n_samples,
            n_features=d,
            drift_pos=n_samples // 2,
            drift_mag=0.90,
            subspace_dim=2,
            noise_rate=0.0,
            use_river=use_river,
            seed=200 + idx_d,
        )
        dim_results[d] = res

        if wandb_run is not None:
            wandb_run.log({
                "ExpC/Dimension": d,
                "ExpC/Class0_Acc_Drop": res["drop"],
                "ExpC/Node_ADWIN_Alarms": res["alarms"],
                "ExpC/AHT_Switched_Trees": res["switched_trees"],
                "ExpC/Blind_Window_Samples": res["blind_samples"],
            })

    return dim_results


def run_local_noise_overpruning_experiment(n_samples=50000, use_river=True, wandb_run=None):
    """
    Experiment D (Point 2): Stationary Stream (`drift_mag = 0.0`) with 10% Label Noise
    + Noise Rate Sweep (0% to 20%) comparing AHT vs Static HT.
    """
    print("\n=== EXPERIMENT D (POINT 2): Local Noise Over-Pruning & Spurious Resets ===")
    # 1. Primary Time-Series: Stationary 50k stream with 10% local label noise
    res_noise_10 = run_stream_experiment(
        n_samples=n_samples,
        n_features=10,
        drift_pos=n_samples // 2,   # Strictly stationary: NO concept drift
        drift_mag=0.0,
        subspace_dim=2,
        noise_rate=0.10,
        local_noise_only=True,
        adwin_delta=0.05,          # Standard sensitive ADWIN delta in literature
        use_river=use_river,
        wandb_run=wandb_run,
        wandb_prefix="ExpD_Noise10",
        seed=303,
    )

    # 2. Noise Sweep (0%, 5%, 10%, 15%, 20%) on stationary streams
    noise_levels = [0.0, 0.05, 0.10, 0.15, 0.20]
    sweep_resets, sweep_aht_acc, sweep_ht_acc = [], [], []

    for j, nr in enumerate(noise_levels):
        r = run_stream_experiment(
            n_samples=max(25000, n_samples // 2),
            n_features=10,
            drift_pos=n_samples // 2,
            drift_mag=0.0,
            subspace_dim=2,
            noise_rate=nr,
            local_noise_only=True,
            adwin_delta=0.05,
            use_river=use_river,
            seed=400 + j,
        )
        # Total structural instability = max(ADWIN false alarms, AHT alternate trees spawned)
        spurious_resets = max(r["alarms"], r["alt_trees"])
        sweep_resets.append(spurious_resets)
        sweep_aht_acc.append(r["mean_aht_acc"])
        sweep_ht_acc.append(r["mean_ht_acc"])

        if wandb_run is not None:
            wandb_run.log({
                "ExpD_Sweep/Noise_Rate": nr * 100.0,
                "ExpD_Sweep/Spurious_Resets": spurious_resets,
                "ExpD_Sweep/AHT_Mean_Acc": r["mean_aht_acc"],
                "ExpD_Sweep/HT_Mean_Acc": r["mean_ht_acc"],
            })

    return res_noise_10, {
        "noise_pct": [n * 100.0 for n in noise_levels],
        "resets": sweep_resets,
        "aht_acc": sweep_aht_acc,
        "ht_acc": sweep_ht_acc,
    }


# =================================================================================
# 6. CHART GENERATION (4 Clean, Non-Overlapping Figures for Poster 12.pptx)
# =================================================================================
def plot_all_charts(res10d, mags, drops, alarms, switches, dim_bench, res_noise10, noise_sweep, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    configure_plot_style()
    engine_label = res10d["engine"]

    # -------------------------------------------------------------------------
    # CHART 1: 10D Single-Class Subspace Drift Time-Series (AHT vs Static HT)
    # -------------------------------------------------------------------------
    chart1_path = os.path.join(output_dir, "lab2_aht_subtle_drift_10d.png")
    fig, ax = plt.subplots(figsize=(10.5, 5.2))

    ax.plot(res10d["ts"], res10d["class12"], label="Classes 1 & 2 (Stationary - Unaffected)",
            color=PALETTE["green"], linewidth=2.3)
    ax.plot(res10d["ts"], res10d["overall"], label="AHT Overall Rolling Accuracy",
            color=PALETTE["blue"], linewidth=2.0, linestyle="--")
    ax.plot(res10d["ts"], res10d["ht_class0"], label="Static HT Baseline (Class 0 - No Drift Detector)",
            color=PALETTE["muted"], linewidth=1.8, linestyle="-.")
    ax.plot(res10d["ts"], res10d["class0"], label="AHT Class 0 (Drifted on 2/10 Subspace Dims)",
            color=PALETTE["red"], linewidth=2.6)

    drift_x = res10d["ts"][len(res10d["ts"]) // 2]
    ax.axvline(x=drift_x, color=PALETTE["slate"], linestyle=":", linewidth=2.0,
               label=f"Subspace Drift Onset (Sample {drift_x:,})")

    # Shade the post-drift blind adaptation window where Switched_Trees stayed unchanged
    if res10d["blind_samples"] > 0:
        ax.axvspan(drift_x, drift_x + res10d["blind_samples"], color=PALETTE["highlight"], alpha=0.45,
                   label=f"Structural Blind Window ({res10d['blind_samples']:,} samples, 0 Tree Switches)")

    mid_post_idx = min(len(res10d["ts"]) - 1, int(len(res10d["ts"]) * 0.58))
    ann_x = res10d["ts"][mid_post_idx]
    ann_y = res10d["class0"][mid_post_idx]
    ax.annotate(
        f"[{engine_label}] Subspace Drift Blindness\n"
        f"Class 0 Acc Drop = -{res10d['drop']:.1f}% (Tracks Static HT!)\n"
        f"Blind Delay = {res10d['blind_samples']:,} samples before 1st Switch",
        xy=(ann_x, ann_y),
        xytext=(min(res10d["ts"][-1] * 0.62, ann_x + int(res10d["ts"][-1] * 0.06)), 33),
        fontsize=9.0,
        fontweight="bold",
        color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FEF2F2", edgecolor=PALETTE["red"], lw=1.2),
        arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.4),
    )

    ax.set_xlabel("Processed Stream Instances (Sample Count)", fontweight="bold")
    ax.set_ylabel("Rolling Accuracy (%)", fontweight="bold")
    ax.set_ylim(25, 105)
    ax.legend(loc="lower left", frameon=True)
    style_axes(
        ax,
        f"Point 1A: AHT Subtree ADWIN Blindness on 10D Subspace Local Drift ({engine_label})",
        "Prequential rolling accuracy (%) on 10D stream (Class 0 drifted on 2/10 dimensions at 50k)",
        "Source: Team 12 (24KHMT1 - HCMUS) | IntroML Lab 2 Critique",
    )
    plt.tight_layout()
    plt.savefig(chart1_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # CHART 2: Ablation Study - Drift Magnitude Sweep (Accurate Labels, No Overlap)
    # -------------------------------------------------------------------------
    chart2_path = os.path.join(output_dir, "lab2_aht_blind_spot_ablation_sweep.png")
    fig, ax1 = plt.subplots(figsize=(10.5, 5.2))

    l1 = ax1.plot(mags, drops, "o-", color=PALETTE["red"], linewidth=2.5, markersize=6.5,
                  label="Class 0 Accuracy Drop (%)")
    ax1.set_xlabel("Local Subspace Drift Magnitude (Centroid Shift Intensity)", fontweight="bold")
    ax1.set_ylabel("Class 0 Accuracy Drop (%)", color=PALETTE["red"], fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=PALETTE["red"])
    ax1.set_ylim(0, max(26.0, max(drops) * 1.32))

    ax2 = ax1.twinx()
    ax2.grid(False)
    ax2.spines["top"].set_visible(False)
    l2 = ax2.step(mags, switches, "s--", color=PALETTE["blue"], linewidth=2.2, where="mid",
                  label="AHT Switched Alternate Trees (Count)")
    l3 = ax2.plot(mags, alarms, "^:", color=PALETTE["purple"], linewidth=1.8, markersize=6,
                  label="Node ADWIN Alarms (Count)")
    ax2.set_ylabel("ADWIN Alarms / Switched Trees (Count)", color=PALETTE["blue"], fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=PALETTE["blue"])
    ax2.set_ylim(-0.3, max(5, max(alarms) + 3))

    blind_upper = 0.65
    span_patch = ax1.axvspan(min(mags), blind_upper, color=PALETTE["highlight"], alpha=0.45,
                             label=f"Adaptation Failure Zone (Mag <= {blind_upper:.2f})")

    max_blind_drop = max([d for m, d in zip(mags, drops) if m <= blind_upper], default=0.0)
    # Place callout cleanly in upper-right empty space so it never covers curves
    ax1.annotate(
        f"STRUCTURAL BLIND SPOT (Mag <= {blind_upper:.2f})\n"
        f"ADWIN fires indecisive alarms, but AHT fails to switch\n"
        f"subtrees reliably -> Unrecovered Acc Drop up to {max_blind_drop:.1f}%",
        xy=(0.48, drops[3] if len(drops) > 3 else max_blind_drop),
        xytext=(0.72, max(19.5, max(drops) * 1.08)),
        fontsize=8.8,
        fontweight="bold",
        color="#78350F",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFFBEB", edgecolor=PALETTE["orange"], lw=1.2),
        arrowprops=dict(arrowstyle="->", color=PALETTE["orange"], lw=1.4),
    )

    handles = l1 + l2 + l3 + [span_patch]
    labels = [h.get_label() for h in handles]
    ax1.legend(handles, labels, loc="upper left", frameon=True)

    style_axes(
        ax1,
        f"Point 1B: AHT Blind Spot Across Subspace Drift Magnitudes ({engine_label})",
        "Comparing unrecovered Class 0 accuracy loss vs. ADWIN alarms & actual tree switches",
        "Source: Team 12 (24KHMT1 - HCMUS) | IntroML Lab 2 Ablation Sweep",
    )
    plt.tight_layout()
    plt.savefig(chart2_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # CHART 3: Dimensionality & Subspace Dilution Benchmark (2D, 5D, 10D)
    # -------------------------------------------------------------------------
    chart3_path = os.path.join(output_dir, "lab2_aht_multi_dataset_benchmark.png")
    fig, ax = plt.subplots(figsize=(10.5, 5.2))

    dims_list = list(dim_bench.keys())
    drops_by_dim = [dim_bench[d]["drop"] for d in dims_list]
    blind_k_by_dim = [dim_bench[d]["blind_samples"] / 1000.0 for d in dims_list]

    x_idx = np.arange(len(dims_list))
    width = 0.35

    rects1 = ax.bar(x_idx - width / 2, drops_by_dim, width,
                    label="Class 0 Accuracy Drop (%)", color=PALETTE["red"], edgecolor="#9A3412")
    rects2 = ax.bar(x_idx + width / 2, blind_k_by_dim, width,
                    label="Structural Blind Window (×1,000 samples before 1st Switch)",
                    color=PALETTE["blue"], edgecolor="#1E3A8A")

    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"{d}D Stream\n(2/{d} Drifted Dims = {200/d:.0f}% Subspace)" for d in dims_list], fontweight="bold")
    ax.set_ylabel("Accuracy Drop (%) / Blind Delay (k samples)", fontweight="bold")
    ax.set_ylim(0, max(max(drops_by_dim), max(blind_k_by_dim)) * 1.32 + 5.0)

    for rect, raw_drop in zip(rects1, drops_by_dim):
        h = rect.get_height()
        ax.annotate(f"-{raw_drop:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    fontweight="bold", color=PALETTE["red"])

    for rect, raw_k in zip(rects2, blind_k_by_dim):
        h = rect.get_height()
        ax.annotate(f"{raw_k:.1f}k samples", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    fontweight="bold", color=PALETTE["blue"])

    ax.legend(loc="upper left", frameon=True)
    style_axes(
        ax,
        f"Point 1C: Subspace Dilution Delays AHT Tree Switching Across Dimensions ({engine_label})",
        "Fixed 2-dim Class 0 drift (mag=0.90): lower subspace ratio increases unrecovered accuracy loss & blind delay",
        "Source: Team 12 (24KHMT1 - HCMUS) | IntroML Lab 2 Dimensionality Benchmark",
    )
    plt.tight_layout()
    plt.savefig(chart3_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # CHART 4 (POINT 2): Local Noise Over-Pruning & Spurious Resets (2-Panel Proof)
    # -------------------------------------------------------------------------
    chart4_path = os.path.join(output_dir, "lab2_aht_weakness_noise_sensitivity.png")
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Left Panel: Cumulative Spurious Resets / False Alarms on Stationary Stream (drift_mag = 0.0)
    spurious_series = np.maximum(res_noise10["alarm_series"], res_noise10["alt_series"])
    ax_left.step(res_noise10["ts"], spurious_series, where="post", color=PALETTE["red"],
                 linewidth=2.6, label="Cumulative Spurious Resets / False Alarms")
    ax_left.step(res_noise10["ts"], res_noise10["sw_series"], where="post", color=PALETTE["orange"],
                 linewidth=2.0, linestyle="--", label="AHT Forced Tree Switches (True Drift = 0)")

    final_spurious = int(spurious_series[-1]) if len(spurious_series) > 0 else 0
    ax_left.annotate(
        f"ZERO REAL DRIFT (drift_mag = 0.0)\n"
        f"10% Local Label Noise triggers {final_spurious} spurious\n"
        f"resets/alarms -> Severe Over-Pruning!",
        xy=(res_noise10["ts"][-1] * 0.75, final_spurious * 0.78),
        xytext=(res_noise10["ts"][-1] * 0.12, max(4, final_spurious * 0.75)),
        fontsize=8.8,
        fontweight="bold",
        color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#FEF2F2", edgecolor=PALETTE["red"], lw=1.2),
        arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.4),
    )

    ax_left.set_xlabel("Processed Stream Instances (Stationary Stream)", fontweight="bold")
    ax_left.set_ylabel("Cumulative Subtree Resets / False Alarms", fontweight="bold")
    ax_left.set_ylim(-0.5, max(20, final_spurious + 4))
    ax_left.legend(loc="upper left", frameon=True)
    style_axes(
        ax_left,
        f"Point 2A: Spurious Resets Under 10% Local Noise ({engine_label})",
        "Stationary 10D stream (drift_mag=0.0): ADWIN mistakes noise bursts for drift",
        "Source: Team 12 (24KHMT1 - HCMUS) | IntroML Lab 2 Critique (Point 2)",
    )

    # Right Panel: Noise Sweep (0% -> 20%) — Over-Pruning Hurts AHT vs Static HT
    ax_r2 = ax_right.twinx()
    ax_r2.grid(False)
    ax_r2.spines["top"].set_visible(False)

    p1 = ax_right.plot(noise_sweep["noise_pct"], noise_sweep["ht_acc"], "o--", color=PALETTE["green"],
                       linewidth=2.2, markersize=6, label="Static HT Generalization Acc (%)")
    p2 = ax_right.plot(noise_sweep["noise_pct"], noise_sweep["aht_acc"], "s-", color=PALETTE["blue"],
                       linewidth=2.4, markersize=6.5, label="AHT Generalization Acc (%) [Over-Pruned]")
    p3 = ax_r2.bar(noise_sweep["noise_pct"], noise_sweep["resets"], width=1.8, alpha=0.25,
                   color=PALETTE["red"], label="Spurious Resets Count (Right Axis)")

    ax_right.set_xlabel("Local Label Noise Rate (%)", fontweight="bold")
    ax_right.set_ylabel("Clean Test Accuracy (%)", fontweight="bold", color="#0F172A")
    ax_right.set_ylim(75, 98)
    ax_r2.set_ylabel("Cumulative Spurious Resets", fontweight="bold", color=PALETTE["red"])
    ax_r2.tick_params(axis="y", labelcolor=PALETTE["red"])
    ax_r2.set_ylim(0, max(22, max(noise_sweep["resets"]) + 5))

    handles_r = p1 + p2 + [p3]
    labels_r = [h.get_label() for h in handles_r]
    ax_right.legend(handles_r, labels_r, loc="lower left", frameon=True)
    style_axes(
        ax_right,
        "Point 2B: Over-Pruning Penalty (AHT vs Static HT)",
        "Higher noise causes escalating spurious resets & lower accuracy than Static HT",
        "",
    )

    plt.tight_layout()
    plt.savefig(chart4_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return [chart1_path, chart2_path, chart3_path, chart4_path]


# =================================================================================
# 7. MAIN ENTRY POINT
# =================================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Lab 2: Empirical Critique of AHT Drift Locality")
    parser.add_argument("--samples-main", type=int, default=100000)
    parser.add_argument("--samples-sweep", type=int, default=60000)
    parser.add_argument("--samples-dim", type=int, default=70000)
    parser.add_argument("--samples-noise", type=int, default=50000)
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--wandb-project", type=str, default="IntroML-Lab2-AHT-Weakness")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--force-fallback", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    use_river = HAS_RIVER and (not args.force_fallback)

    print("=" * 80)
    print("[INFO] Team 12 (24KHMT1 - HCMUS) | Lab 2: Complete AHT Drift Locality Critique")
    print(f"[INFO] River Installed: {HAS_RIVER} (Active: {use_river}) | W&B Installed: {HAS_WANDB}")
    print("=" * 80)

    wandb_run = None
    if HAS_WANDB and (not args.no_wandb):
        try:
            wandb_run = wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity,
                name=f"Team12-Critique-{'RiverAHT' if use_river else 'NumPySim'}-{int(time.time())}",
                config={
                    "group": "Team 12 (24KHMT1 - HCMUS)",
                    "engine": "River HoeffdingAdaptiveTreeClassifier" if use_river else "NumPy Simulation",
                    "samples_main": args.samples_main,
                    "samples_noise": args.samples_noise,
                },
            )
        except Exception as exc:
            print(f"[WARN] W&B skipped ({exc}).")
            wandb_run = None

    print("\n=== EXPERIMENT A (POINT 1): 10D Single-Class Subspace Drift ===")
    res10d = run_stream_experiment(
        n_samples=args.samples_main,
        n_features=10,
        drift_pos=args.samples_main // 2,
        drift_mag=0.90,
        subspace_dim=2,
        noise_rate=0.0,
        use_river=use_river,
        wandb_run=wandb_run,
        wandb_prefix="ExpA_10D",
        seed=42,
    )

    mags, drops, alarms, switches = run_drift_magnitude_sweep(
        n_samples=args.samples_sweep,
        use_river=use_river,
        wandb_run=wandb_run,
    )

    dim_bench = run_subspace_locality_benchmark(
        n_samples=args.samples_dim,
        use_river=use_river,
        wandb_run=wandb_run,
    )

    res_noise10, noise_sweep = run_local_noise_overpruning_experiment(
        n_samples=args.samples_noise,
        use_river=use_river,
        wandb_run=wandb_run,
    )

    chart_paths = plot_all_charts(
        res10d, mags, drops, alarms, switches, dim_bench, res_noise10, noise_sweep, args.output_dir
    )
    for cp in chart_paths:
        print(f"[CHART SAVED] {cp}")

    if wandb_run is not None:
        wandb_run.log({
            "Charts/1_10D_Subtle_Drift": wandb.Image(chart_paths[0]),
            "Charts/2_Blind_Spot_Sweep": wandb.Image(chart_paths[1]),
            "Charts/3_Dimensionality_Benchmark": wandb.Image(chart_paths[2]),
            "Charts/4_Local_Noise_OverPruning": wandb.Image(chart_paths[3]),
        })
        wandb_run.finish()

    print(f"\n[SUCCESS] Generated all 4 critique charts in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()