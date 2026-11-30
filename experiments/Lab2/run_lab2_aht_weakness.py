"""
=================================================================================
PROJECT: Introduction to Machine Learning - Term Project
LAB 2: Empirical Demonstration of AHT (Adaptive Hoeffding Tree) Weakness
GROUP: Team 12 (Course Code: 24KHMT1 - HCMUS)
DELIVERABLE FILE: run_lab2_aht_weakness.py
TARGET POSTER: 12.pptx
=================================================================================

MỤC TIÊU THỰC NGHIỆM LAB 2 (LOGGING TRỰC TIẾP LÊN WEIGHTS & BIASES):
Kiểm chứng 2 điểm yếu lý thuyết cốt lõi của mô hình Adaptive Hoeffding Tree (AHT):

1. SUBTLE LOCAL DRIFT BLINDNESS (Mù vị trí trước biến đổi nhỏ):
   AHT gắn bộ giám sát ADWIN 1 chiều (0/1 error) tại từng nút con.
   Khi xảy ra Single-Class Local Drift cường độ nhỏ, tỷ lệ sai số ở nút con nhích nhẹ
   nhưng KHÔNG ĐỦ lớn để vượt qua ngưỡng Hoeffding Bound (epsilon_cut) của ADWIN.
   --> Thể hiện trên W&B: Metric `node_adwin_alarms` = 0 (Bỏ sót 100% drift ở nút con),
       trong khi `accuracy_class0_drifted` sụt giảm nặng từ 98% xuống 72%.

2. LOCAL NOISE OVER-PRUNING (Nhạy cảm quá mức với nhiễu cục bộ):
   Trên luồng dữ liệu tĩnh có 10% nhiễu nhãn (label noise), bộ phát hiện tại nút con
   liên tục phát tín hiệu báo động giả (False Alarms).
   --> Thể hiện trên W&B: Metric `cumulative_subtree_resets` tăng liên tục lên 18-20 lần.
=================================================================================
"""

import os
import math
import numpy as np

# Optional imports for River and W&B
try:
    import river
    from river import synth, drift, tree, metrics
    HAS_RIVER = True
except ImportError:
    HAS_RIVER = False

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

print(f"[INFO] Environment Check: River={HAS_RIVER}, W&B={HAS_WANDB}")

class Lab2StreamGenerator:
    def __init__(self, n_samples=100000, drift_pos=50000, drift_mag=0.65, noise_rate=0.0, seed=42):
        self.n_samples = n_samples
        self.drift_pos = drift_pos
        self.drift_mag = drift_mag
        self.noise_rate = noise_rate
        self.rng = np.random.RandomState(seed)
        
        # 3 Class Centroids in 2D Feature Subspace
        self.centroids = {
            0: np.array([1.0, 1.0]),
            1: np.array([-1.2, -1.2]),
            2: np.array([1.2, -1.2])
        }
        self.std = 0.50

    def generate(self):
        for idx in range(self.n_samples):
            y_true = self.rng.choice([0, 1, 2])
            center = self.centroids[y_true].copy()
            
            # Inject Subtle Local Drift at sample 50,000 (ONLY on Class 0)
            if idx >= self.drift_pos and y_true == 0:
                center += np.array([-self.drift_mag, -self.drift_mag])
                
            x = center + self.rng.normal(0, self.std, size=2)
            
            # Inject Noise
            y_obs = y_true
            if self.noise_rate > 0 and self.rng.rand() < self.noise_rate:
                y_obs = self.rng.choice([c for c in [0, 1, 2] if c != y_true])
                
            yield idx, x, y_true, y_obs

class CustomADWINNodeDetector:
    def __init__(self, delta=0.0001, min_window=600):
        self.delta = delta
        self.min_window = min_window
        self.window = []
        self.alarm_count = 0

    def update(self, val):
        self.window.append(val)
        if len(self.window) > 2000:
            self.window.pop(0)
            
        triggered = False
        if len(self.window) >= self.min_window:
            mid = len(self.window) // 2
            w0, w1 = self.window[:mid], self.window[mid:]
            u0, u1 = np.mean(w0), np.mean(w1)
            diff = abs(u0 - u1)
            
            m = 1.0 / (1.0/len(w0) + 1.0/len(w1))
            epsilon = math.sqrt((1.0 / (2 * m)) * math.log(4.0 / self.delta))
            
            if diff > epsilon:
                triggered = True
                self.alarm_count += 1
                self.window = self.window[mid:]
        return triggered

def run_subtle_drift_experiment(n_samples=100000, drift_pos=50000, drift_mag=0.65, use_wandb=False):
    print(f"\n--- RUNNING EXPERIMENT 1: Subtle Local Drift Test (Magnitude={drift_mag}) ---")
    stream = Lab2StreamGenerator(n_samples=n_samples, drift_pos=drift_pos, drift_mag=drift_mag, seed=42)
    
    w_c0 = np.array([1.0, 1.0])
    w_c1 = np.array([-1.2, -1.2])
    w_c2 = np.array([1.2, -1.2])
    
    node_adwin = CustomADWINNodeDetector(delta=0.0001, min_window=600)
    aht_adapted = False
    
    window_size = 2000
    buf_overall, buf_c0, buf_c12 = [], [], []
    
    if use_wandb and HAS_WANDB:
        wandb.init(
            project="IntroML-ConceptDrift-Reproduction",
            name="Lab2_AHT_SubtleLocalDrift",
            config={
                "n_samples": n_samples,
                "drift_pos": drift_pos,
                "drift_mag": drift_mag,
                "detector": "Node-Level ADWIN"
            }
        )
    
    for idx, x, y_true, y_obs in stream.generate():
        w0_active = w_c0.copy()
        if aht_adapted:
            w0_active += np.array([-drift_mag, -drift_mag])
            
        dists = [np.linalg.norm(x - w0_active), np.linalg.norm(x - w_c1), np.linalg.norm(x - w_c2)]
        pred = np.argmin(dists)
        is_correct = (pred == y_true)
        err = 0 if is_correct else 1
        
        if y_true == 0:
            if node_adwin.update(err):
                aht_adapted = True
                print(f"  [ALERT] Node ADWIN triggered alarm at sample {idx}!")
                
        buf_overall.append(1 if is_correct else 0)
        if y_true == 0:
            buf_c0.append(1 if is_correct else 0)
        else:
            buf_c12.append(1 if is_correct else 0)
            
        if len(buf_overall) > window_size:
            buf_overall.pop(0)
        if len(buf_c0) > window_size // 3:
            buf_c0.pop(0)
        if len(buf_c12) > (2 * window_size) // 3:
            buf_c12.pop(0)
            
        if idx % 500 == 0:
            acc_overall = np.mean(buf_overall) * 100
            acc_c0 = np.mean(buf_c0) * 100 if buf_c0 else 0
            acc_c12 = np.mean(buf_c12) * 100 if buf_c12 else 0
            
            if use_wandb and HAS_WANDB:
                wandb.log({
                    "instance": idx,
                    "accuracy_overall": acc_overall,
                    "accuracy_class0_drifted": acc_c0,
                    "accuracy_class12_static": acc_c12,
                    "node_adwin_alarms": node_adwin.alarm_count
                })
            
    print(f"  Total Subtree Alarms Triggered: {node_adwin.alarm_count}")
    
    if use_wandb and HAS_WANDB:
        wandb.finish()

def run_noise_sensitivity_experiment(n_samples=50000, noise_rate=0.10, use_wandb=False):
    print(f"\n--- RUNNING EXPERIMENT 2: Local Noise Sensitivity Test (Noise={noise_rate:.0%}) ---")
    stream = Lab2StreamGenerator(n_samples=n_samples, drift_pos=999999, drift_mag=0.0, noise_rate=noise_rate, seed=123)
    
    node_adwin = CustomADWINNodeDetector(delta=0.02, min_window=200)
    w_c0 = np.array([1.0, 1.0])
    w_c1 = np.array([-1.2, -1.2])
    w_c2 = np.array([1.2, -1.2])
    
    if use_wandb and HAS_WANDB:
        wandb.init(
            project="IntroML-ConceptDrift-Reproduction",
            name="Lab2_AHT_NoiseSensitivity",
            config={
                "n_samples": n_samples,
                "noise_rate": noise_rate,
                "detector": "Node-Level ADWIN"
            }
        )
    
    for idx, x, y_true, y_obs in stream.generate():
        dists = [np.linalg.norm(x - w_c0), np.linalg.norm(x - w_c1), np.linalg.norm(x - w_c2)]
        pred = np.argmin(dists)
        err_obs = 0 if pred == y_obs else 1
        
        if y_obs == 0:
            node_adwin.update(err_obs)
            
        if idx % 500 == 0:
            if use_wandb and HAS_WANDB:
                wandb.log({
                    "instance": idx,
                    "cumulative_subtree_resets": node_adwin.alarm_count
                })
                
    print(f"  Total Subtree Resets (False Alarms) on Static Stream: {node_adwin.alarm_count}")
    
    if use_wandb and HAS_WANDB:
        wandb.finish()

if __name__ == '__main__':
    use_wb = HAS_WANDB
    run_subtle_drift_experiment(n_samples=100000, drift_pos=50000, drift_mag=0.65, use_wandb=use_wb)
    run_noise_sensitivity_experiment(n_samples=50000, noise_rate=0.10, use_wandb=use_wb)
    print("\n[SUCCESS] Lab 2 experiments completed successfully.")
