
#!/usr/bin/env python3
"""
compare_parallel_sequential_advanced.py

Enhanced comparison and analysis script for Sequential vs Parallel training metrics.
Produces comprehensive, publication-ready plots, statistical tests, and detailed analysis.

Features:
  - CPU & Memory utilization analysis
  - Throughput & latency metrics
  - Resource efficiency analysis
  - Bottleneck detection
  - Scalability assessment
  - Interactive visualizations
  - Detailed statistical comparisons

Usage:
    python3 compare_parallel_sequential_advanced.py seq_metrics.csv par_metrics.csv num_workers [--output out_dir] [--dpi 150]

Example:
    python3 compare_parallel_sequential_advanced.py seq_metrics.csv par_metrics.csv 4 --output results --dpi 200
"""

import argparse
import os
import math
import sys
from pathlib import Path
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats

# ---------------------------
# Helpers & parsing functions
# ---------------------------

def safe_read_csv(path):
    """Read CSV and normalize headers to lowercase without spaces."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    return df

def parse_semicolon_list_field(cell, dtype=float):
    """Parse semicolon-separated list in a CSV cell. Return numpy array of dtype."""
    if pd.isna(cell):
        return np.array([], dtype=dtype)
    if isinstance(cell, (list, np.ndarray)):
        return np.array(cell, dtype=dtype)
    s = str(cell).strip()
    if s == "":
        return np.array([], dtype=dtype)
    parts = [p.strip() for p in s.split(';') if p.strip() != ""]
    try:
        return np.array(parts, dtype=dtype)
    except Exception:
        # fallback: try float conversion elementwise
        parsed = []
        for p in parts:
            try:
                parsed.append(dtype(p))
            except:
                parsed.append(np.nan)
        return np.array(parsed, dtype=float)

def ensure_columns(df, cols):
    missing = [c for c in cols if c not in df.columns]
    return missing

def safe_div(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    # avoid divide by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.where(np.abs(b) < 1e-12, np.nan, a / b)
    return r

# ---------------------------
# Core analytics
# ---------------------------

def compute_speedup_and_efficiency(seq_df, par_df, num_workers):
    n = min(len(seq_df), len(par_df))
    seq_times = seq_df['epoch_time_s'].values[:n].astype(float)
    par_times = par_df['epoch_time_s'].values[:n].astype(float)
    speedup = safe_div(seq_times, par_times)
    efficiency = safe_div(speedup, num_workers) * 100.0
    return speedup, efficiency

def estimate_amdahl_fraction(speedup_arr, P):
    """
    Estimate parallel fraction f per-epoch using Amdahl:
    S = 1 / ( (1-f) + f/P )  -> invert to get f:
      f = (1 - 1/S) / (1 - 1/P)
    Clip results to [0,1].
    """
    S = np.asarray(speedup_arr, dtype=float)
    denom = (1.0 - 1.0 / float(P))
    denom = denom if abs(denom) > 1e-12 else 1e-12
    f = (1.0 - 1.0 / S) / denom
    f = np.clip(f, 0.0, 1.0)
    return f

def worker_time_imbalance(worker_times_rows):
    """
    Given an iterable of semicolon lists (strings) for worker_times_s,
    compute per-epoch imbalance = std / mean, and return array.
    """
    imbalances = []
    for cell in worker_times_rows:
        arr = parse_semicolon_list_field(cell, dtype=float)
        if arr.size == 0:
            imbalances.append(np.nan)
        else:
            m = arr.mean()
            s = arr.std(ddof=0)
            imbalances.append(float(s / m if m != 0 else np.nan))
    return np.array(imbalances, dtype=float)

def paired_stats(seq_times, par_times):
    """
    Paired statistical comparison of epoch times.
    Returns Wilcoxon (non-parametric) and paired t-test results.
    """
    a = np.asarray(seq_times, dtype=float)
    b = np.asarray(par_times, dtype=float)
    n = min(len(a), len(b))
    if n < 2:
        return {}
    a = a[:n]
    b = b[:n]
    # Wilcoxon signed-rank test (non-parametric)
    try:
        wilcoxon_res = stats.wilcoxon(a, b, zero_method='wilcox', alternative='two-sided')
    except Exception:
        wilcoxon_res = None
    # paired t-test
    try:
        # older scipy might not support 'alternative' argument; handle gracefully
        ttest_res = stats.ttest_rel(a, b)
    except Exception:
        ttest_res = None
    return {
        'wilcoxon': wilcoxon_res,
        'ttest_rel': ttest_res
    }

# ---------------------------
# Enhanced analytics functions
# ---------------------------

def analyze_resource_utilization(seq_df, par_df):
    """Comprehensive resource utilization analysis."""
    metrics = {}
    
    # CPU Utilization
    if 'cpu_util_pct' in seq_df.columns and 'cpu_util_pct' in par_df.columns:
        seq_cpu = seq_df['cpu_util_pct'].astype(float)
        par_cpu = par_df['cpu_util_pct'].astype(float)
        metrics['cpu'] = {
            'seq_mean': float(np.nanmean(seq_cpu)),
            'seq_std': float(np.nanstd(seq_cpu)),
            'par_mean': float(np.nanmean(par_cpu)),
            'par_std': float(np.nanstd(par_cpu)),
            'improvement': float(np.nanmean(par_cpu) - np.nanmean(seq_cpu))
        }
    
    # Memory Utilization
    if 'rss_kb' in seq_df.columns and 'rss_kb' in par_df.columns:
        seq_mem = seq_df['rss_kb'].astype(float) / 1024 / 1024  # Convert to GB
        par_mem = par_df['rss_kb'].astype(float) / 1024 / 1024
        metrics['memory'] = {
            'seq_mean_gb': float(np.nanmean(seq_mem)),
            'seq_max_gb': float(np.nanmax(seq_mem)),
            'par_mean_gb': float(np.nanmean(par_mem)),
            'par_max_gb': float(np.nanmax(par_mem)),
            'overhead_pct': float((np.nanmean(par_mem) - np.nanmean(seq_mem)) / np.nanmean(seq_mem) * 100)
        }
    
    # CPU Time (user + system)
    if 'cpu_user_s' in seq_df.columns and 'cpu_sys_s' in seq_df.columns:
        seq_cpu_time = (seq_df['cpu_user_s'].astype(float) + seq_df['cpu_sys_s'].astype(float))
        par_cpu_time = (par_df['cpu_user_s'].astype(float) + par_df['cpu_sys_s'].astype(float))
        metrics['cpu_time'] = {
            'seq_total_s': float(np.nansum(seq_cpu_time)),
            'par_total_s': float(np.nansum(par_cpu_time)),
            'seq_mean_s': float(np.nanmean(seq_cpu_time)),
            'par_mean_s': float(np.nanmean(par_cpu_time))
        }
    
    return metrics

def detect_bottlenecks(seq_df, par_df, num_workers):
    """Detect performance bottlenecks in the system."""
    bottlenecks = []
    
    # CPU bottleneck
    if 'cpu_util_pct' in par_df.columns:
        par_cpu = par_df['cpu_util_pct'].astype(float)
        cpu_mean = np.nanmean(par_cpu)
        if cpu_mean > 85:
            bottlenecks.append({
                'type': 'CPU',
                'severity': 'HIGH' if cpu_mean > 95 else 'MEDIUM',
                'description': f'CPU utilization is {cpu_mean:.1f}% (threshold: 85%)',
                'recommendation': 'Consider optimizing compute-heavy operations or increasing parallelism'
            })
    
    # Memory bottleneck
    if 'rss_kb' in par_df.columns:
        par_mem = par_df['rss_kb'].astype(float) / 1024 / 1024
        mem_mean = np.nanmean(par_mem)
        if mem_mean > 80:  # Assuming system has ~100GB
            bottlenecks.append({
                'type': 'Memory',
                'severity': 'HIGH' if mem_mean > 90 else 'MEDIUM',
                'description': f'Memory usage is {mem_mean:.1f}GB (high utilization)',
                'recommendation': 'Consider reducing batch size or optimizing data loading'
            })
    
    # Load imbalance bottleneck
    if 'worker_times_s' in par_df.columns:
        imbalances = worker_time_imbalance(par_df['worker_times_s'])
        imb_mean = np.nanmean(imbalances)
        if imb_mean > 0.2:  # >20% imbalance
            bottlenecks.append({
                'type': 'Load Imbalance',
                'severity': 'HIGH' if imb_mean > 0.4 else 'MEDIUM',
                'description': f'Worker load imbalance is {imb_mean:.1%} (threshold: 20%)',
                'recommendation': 'Consider dynamic load balancing or data redistribution'
            })
    
    # Throughput degradation
    if 'samples_per_s' in seq_df.columns and 'samples_per_s' in par_df.columns:
        seq_thr = seq_df['samples_per_s'].astype(float).mean()
        par_thr = par_df['samples_per_s'].astype(float).mean()
        if par_thr < seq_thr * 0.5:  # Parallel is <50% of sequential
            bottlenecks.append({
                'type': 'Throughput',
                'severity': 'HIGH',
                'description': f'Parallel throughput ({par_thr:.0f} s/s) is <50% of sequential ({seq_thr:.0f} s/s)',
                'recommendation': 'Investigate communication overhead or synchronization issues'
            })
    
    return bottlenecks

def compute_scalability_metrics(speedup_arr, efficiency_arr, num_workers):
    """Compute scalability assessment metrics."""
    speedup_mean = np.nanmean(speedup_arr)
    efficiency_mean = np.nanmean(efficiency_arr)
    
    # Scalability classification
    if efficiency_mean > 80:
        scalability = 'Excellent'
    elif efficiency_mean > 60:
        scalability = 'Good'
    elif efficiency_mean > 40:
        scalability = 'Fair'
    else:
        scalability = 'Poor'
    
    # Weak scaling efficiency
    weak_scaling = speedup_mean / num_workers
    
    return {
        'speedup_mean': float(speedup_mean),
        'speedup_std': float(np.nanstd(speedup_arr)),
        'efficiency_mean': float(efficiency_mean),
        'efficiency_std': float(np.nanstd(efficiency_arr)),
        'scalability_rating': scalability,
        'weak_scaling_efficiency': float(weak_scaling),
        'ideal_speedup': float(num_workers),
        'speedup_gap': float(num_workers - speedup_mean)
    }

def compute_latency_metrics(seq_df, par_df):
    """Compute latency and responsiveness metrics."""
    metrics = {}
    
    if 'epoch_time_s' in seq_df.columns and 'epoch_time_s' in par_df.columns:
        seq_times = seq_df['epoch_time_s'].astype(float)
        par_times = par_df['epoch_time_s'].astype(float)
        
        metrics['latency'] = {
            'seq_mean_ms': float(np.nanmean(seq_times) * 1000),
            'seq_p95_ms': float(np.nanpercentile(seq_times, 95) * 1000),
            'seq_p99_ms': float(np.nanpercentile(seq_times, 99) * 1000),
            'par_mean_ms': float(np.nanmean(par_times) * 1000),
            'par_p95_ms': float(np.nanpercentile(par_times, 95) * 1000),
            'par_p99_ms': float(np.nanpercentile(par_times, 99) * 1000),
            'improvement_pct': float((1 - np.nanmean(par_times) / np.nanmean(seq_times)) * 100)
        }
    
    return metrics

def compute_energy_efficiency(seq_df, par_df, num_workers):
    """Estimate energy efficiency (based on CPU time and throughput)."""
    metrics = {}
    
    if 'cpu_user_s' in seq_df.columns and 'samples_per_s' in seq_df.columns:
        seq_cpu_time = seq_df['cpu_user_s'].astype(float).sum()
        seq_samples = seq_df['samples'].astype(float).sum() if 'samples' in seq_df.columns else 1
        
        par_cpu_time = par_df['cpu_user_s'].astype(float).sum()
        par_samples = par_df['samples'].astype(float).sum() if 'samples' in par_df.columns else 1
        
        metrics['energy'] = {
            'seq_cpu_time_per_sample': float(seq_cpu_time / seq_samples) if seq_samples > 0 else np.nan,
            'par_cpu_time_per_sample': float(par_cpu_time / par_samples) if par_samples > 0 else np.nan,
            'cpu_efficiency_improvement': float((1 - (par_cpu_time / par_samples) / (seq_cpu_time / seq_samples)) * 100)
        }
    
    return metrics

# ---------------------------
# Plotting utilities
# ---------------------------

def set_plot_style(dpi=150):
    sns.set_theme(context='notebook', style='whitegrid', palette='deep')
    plt.rcParams['figure.dpi'] = dpi
    plt.rcParams['savefig.dpi'] = dpi
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['axes.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 9

def savefig_and_log(fig, path, pdf=None):
    """
    Save the figure to path, optionally write the same figure into the pdf (PdfPages).
    Always close the figure afterwards to free memory.
    """
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight')
    if pdf is not None:
        try:
            pdf.savefig(fig)
        except Exception:
            # fallback: attempt to save current figure explicitly
            try:
                pdf.savefig()
            except Exception:
                pass
    plt.close(fig)

def plot_resource_utilization(seq_df, par_df, epochs, output_dir, pdf=None, num_workers=None):
    """Plot CPU and Memory utilization comparison."""
    # CPU Utilization
    if 'cpu_util_pct' in seq_df.columns and 'cpu_util_pct' in par_df.columns:
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(epochs, seq_df['cpu_util_pct'].values[:len(epochs)], marker='o', label='Sequential', linewidth=2)
        ax.plot(epochs, par_df['cpu_util_pct'].values[:len(epochs)], marker='s', label=f'Parallel ({num_workers} w)', linewidth=2)
        ax.axhline(y=100, color='red', linestyle='--', alpha=0.5, label='Max capacity')
        ax.axhline(y=85, color='orange', linestyle='--', alpha=0.5, label='Bottleneck threshold')
        ax.set_xlabel("Epoch")
        ax.set_ylabel("CPU Utilization (%)")
        ax.set_title("CPU Utilization: Sequential vs Parallel")
        ax.legend()
        ax.grid(alpha=0.2)
        ax.set_ylim(0, 110)
        p = output_dir / "cpu_utilization.png"
        savefig_and_log(fig, p, pdf)
    
    # Memory Utilization
    if 'rss_kb' in seq_df.columns and 'rss_kb' in par_df.columns:
        fig, ax = plt.subplots(figsize=(12, 5))
        seq_mem = seq_df['rss_kb'].astype(float) / 1024 / 1024  # GB
        par_mem = par_df['rss_kb'].astype(float) / 1024 / 1024
        ax.plot(epochs, seq_mem.values[:len(epochs)], marker='o', label='Sequential', linewidth=2)
        ax.plot(epochs, par_mem.values[:len(epochs)], marker='s', label=f'Parallel ({num_workers} w)', linewidth=2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Memory Usage (GB)")
        ax.set_title("Memory Utilization: Sequential vs Parallel")
        ax.legend()
        ax.grid(alpha=0.2)
        p = output_dir / "memory_utilization.png"
        savefig_and_log(fig, p, pdf)

def plot_cpu_time_analysis(seq_df, par_df, epochs, output_dir, pdf=None, num_workers=None):
    """Plot CPU time (user + system) analysis."""
    if 'cpu_user_s' in seq_df.columns and 'cpu_sys_s' in seq_df.columns:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        seq_cpu = seq_df['cpu_user_s'].astype(float) + seq_df['cpu_sys_s'].astype(float)
        par_cpu = par_df['cpu_user_s'].astype(float) + par_df['cpu_sys_s'].astype(float)
        
        # Total CPU time
        ax1.plot(epochs, seq_cpu.values[:len(epochs)], marker='o', label='Sequential', linewidth=2)
        ax1.plot(epochs, par_cpu.values[:len(epochs)], marker='s', label=f'Parallel ({num_workers} w)', linewidth=2)
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("CPU Time (seconds)")
        ax1.set_title("Total CPU Time per Epoch")
        ax1.legend()
        ax1.grid(alpha=0.2)
        
        # Cumulative CPU time
        seq_cum = np.cumsum(seq_cpu.values[:len(epochs)])
        par_cum = np.cumsum(par_cpu.values[:len(epochs)])
        ax2.plot(epochs, seq_cum, marker='o', label='Sequential', linewidth=2)
        ax2.plot(epochs, par_cum, marker='s', label=f'Parallel ({num_workers} w)', linewidth=2)
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Cumulative CPU Time (seconds)")
        ax2.set_title("Cumulative CPU Time")
        ax2.legend()
        ax2.grid(alpha=0.2)
        
        p = output_dir / "cpu_time_analysis.png"
        savefig_and_log(fig, p, pdf)

def plot_latency_percentiles(seq_df, par_df, epochs, output_dir, pdf=None, num_workers=None):
    """Plot latency percentiles (mean, p95, p99)."""
    if 'epoch_time_s' in seq_df.columns and 'epoch_time_s' in par_df.columns:
        seq_times = seq_df['epoch_time_s'].astype(float) * 1000  # Convert to ms
        par_times = par_df['epoch_time_s'].astype(float) * 1000
        
        fig, ax = plt.subplots(figsize=(12, 5))
        
        x = np.arange(3)
        width = 0.35
        
        seq_stats = [np.nanmean(seq_times), np.nanpercentile(seq_times, 95), np.nanpercentile(seq_times, 99)]
        par_stats = [np.nanmean(par_times), np.nanpercentile(par_times, 95), np.nanpercentile(par_times, 99)]
        
        ax.bar(x - width/2, seq_stats, width, label='Sequential', alpha=0.8)
        ax.bar(x + width/2, par_stats, width, label=f'Parallel ({num_workers} w)', alpha=0.8)
        
        ax.set_ylabel("Latency (ms)")
        ax.set_title("Latency Percentiles: Sequential vs Parallel")
        ax.set_xticks(x)
        ax.set_xticklabels(['Mean', 'P95', 'P99'])
        ax.legend()
        ax.grid(alpha=0.2, axis='y')
        
        p = output_dir / "latency_percentiles.png"
        savefig_and_log(fig, p, pdf)

def plot_efficiency_breakdown(speedup_arr, efficiency_arr, amdahl_f, epochs, output_dir, pdf=None, num_workers=None):
    """Plot efficiency breakdown and Amdahl's law analysis."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Efficiency with zones
    ax1.plot(epochs, efficiency_arr[:len(epochs)], marker='o', linewidth=2.5, color='steelblue', label='Observed')
    ax1.fill_between(epochs, 80, 100, alpha=0.1, color='green', label='Excellent (>80%)')
    ax1.fill_between(epochs, 60, 80, alpha=0.1, color='yellow', label='Good (60-80%)')
    ax1.fill_between(epochs, 40, 60, alpha=0.1, color='orange', label='Fair (40-60%)')
    ax1.fill_between(epochs, 0, 40, alpha=0.1, color='red', label='Poor (<40%)')
    ax1.axhline(100, linestyle='--', color='black', alpha=0.4)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Efficiency (%)")
    ax1.set_title("Parallel Efficiency with Quality Zones")
    ax1.set_ylim(0, 110)
    ax1.legend(loc='best', fontsize=8)
    ax1.grid(alpha=0.2)
    
    # Amdahl's law parallel fraction
    ax2.plot(epochs, amdahl_f[:len(epochs)] * 100, marker='s', linewidth=2.5, color='darkgreen')
    ax2.axhline(100, linestyle='--', color='black', alpha=0.4, label='Perfectly parallel')
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Parallel Fraction (%)")
    ax2.set_title("Amdahl's Law: Estimated Parallel Fraction")
    ax2.set_ylim(0, 105)
    ax2.grid(alpha=0.2)
    
    p = output_dir / "efficiency_breakdown.png"
    savefig_and_log(fig, p, pdf)

# ---------------------------
# Main report generation
# ---------------------------

def generate_report(seq_path, par_path, num_workers, output_dir, dpi=150, generate_pdf=True):
    set_plot_style(dpi=dpi)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # load
    seq = safe_read_csv(seq_path)
    par = safe_read_csv(par_path)

    # required columns
    req_cols_seq = ['epoch_time_s', 'samples', 'samples_per_s', 'cpu_user_s', 'cpu_sys_s', 'cpu_util_pct', 'rss_kb']
    req_cols_par = req_cols_seq + ['worker_times_s', 'worker_samples', 'core_dist_hist']
    missing_seq = ensure_columns(seq, req_cols_seq)
    missing_par = ensure_columns(par, req_cols_par)
    if missing_seq:
        raise ValueError(f"Sequential CSV missing columns: {missing_seq}")
    if missing_par:
        # warn but continue if user lacks per-worker fields (some analyses will be skipped)
        warnings.warn(f"Parallel CSV missing some per-worker columns: {missing_par} — continuing with available data.")

    n_epochs = min(len(seq), len(par))
    epochs = np.arange(1, n_epochs + 1)

    # core derived metrics
    speedup_arr, efficiency_arr = compute_speedup_and_efficiency(seq, par, num_workers)
    speedup_arr = np.asarray(speedup_arr)[:n_epochs]
    efficiency_arr = np.asarray(efficiency_arr)[:n_epochs]
    amdahl_f = estimate_amdahl_fraction(speedup_arr, num_workers)

    # worker imbalance
    imbalance_arr = None
    if 'worker_times_s' in par.columns:
        imbalance_arr = worker_time_imbalance(par['worker_times_s'].iloc[:n_epochs])
    else:
        imbalance_arr = np.full(n_epochs, np.nan)

    # paired stats
    paired = paired_stats(seq['epoch_time_s'].values[:n_epochs], par['epoch_time_s'].values[:n_epochs])

    # create a PDF multipage report
    pdf_path = output_dir / "comparison_report.pdf"
    pdf = PdfPages(pdf_path) if generate_pdf else None

    # -------------------------
    # Plot 1: Epoch wall time with ribbons
    # -------------------------
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(epochs, seq['epoch_time_s'].values[:n_epochs], marker='o', label='Sequential', linewidth=2)
    ax.plot(epochs, par['epoch_time_s'].values[:n_epochs], marker='s', label=f'Parallel ({num_workers} w)', linewidth=2)
    # rolling mean + ribbon (3-epoch)
    for df in (seq, par):
        y = df['epoch_time_s'].values[:n_epochs]
        if len(y) >= 3:
            rm = pd.Series(y).rolling(3, min_periods=1).mean().values
            std = pd.Series(y).rolling(3, min_periods=1).std().fillna(0).values
            ax.fill_between(epochs, rm - std, rm + std, alpha=0.14)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Epoch wall time (s)")
    ax.set_title("Epoch wall time: Sequential vs Parallel")
    ax.legend()
    ax.grid(alpha=0.2)
    p = output_dir / "epoch_time_comparison.png"
    savefig_and_log(fig, p, pdf)

    # -------------------------
    # Plot 2: Throughput
    # -------------------------
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(epochs, seq['samples_per_s'].values[:n_epochs], marker='o', label='Sequential', linewidth=2)
    ax.plot(epochs, par['samples_per_s'].values[:n_epochs], marker='s', label=f'Parallel ({num_workers} w)', linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Samples / sec")
    ax.set_title("Throughput per epoch")
    ax.legend()
    ax.grid(alpha=0.2)
    p = output_dir / "throughput_comparison.png"
    savefig_and_log(fig, p, pdf)

    # -------------------------
    # Plot 3: Speedup vs ideal
    # -------------------------
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(epochs, speedup_arr[:n_epochs], marker='o', linewidth=2, label='Observed speedup')
    ax.axhline(y=num_workers, color='gray', linestyle='--', label=f'Ideal linear ({num_workers}x)')
    # shade region > 80% efficiency
    ax.fill_between(epochs, num_workers * 0.8, num_workers, alpha=0.06, color='green')
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Speedup (x)")
    ax.set_title("Observed Speedup per Epoch")
    ax.legend()
    ax.grid(alpha=0.18)
    p = output_dir / "speedup.png"
    savefig_and_log(fig, p, pdf)

    # -------------------------
    # Plot 4: Efficiency %
    # -------------------------
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(epochs, efficiency_arr[:n_epochs], marker='o', linewidth=2, label='Efficiency')
    ax.axhline(100, linestyle='--', color='black', alpha=0.6)
    ax.axhline(75, linestyle='--', color='orange', alpha=0.7)
    ax.axhline(50, linestyle='--', color='red', alpha=0.7)
    ax.set_ylim(0, max(110, np.nanmax(efficiency_arr[:n_epochs]) * 1.1))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Efficiency (%)")
    ax.set_title("Parallel Efficiency")
    ax.grid(alpha=0.15)
    p = output_dir / "efficiency.png"
    savefig_and_log(fig, p, pdf)

    # -------------------------
    # Plot 5: Worker times heatmap (epochs x worker)
    # -------------------------
    if 'worker_times_s' in par.columns:
        # parse into matrix
        all_worker_times = []
        for i in range(n_epochs):
            arr = parse_semicolon_list_field(par['worker_times_s'].iloc[i], dtype=float)
            if arr.size == 0:
                arr = np.full(num_workers, np.nan)
            if arr.size < num_workers:
                arr = np.pad(arr, (0, num_workers - arr.size), constant_values=np.nan)
            elif arr.size > num_workers:
                arr = arr[:num_workers]
            all_worker_times.append(arr)
        Wmat = np.vstack(all_worker_times)
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.heatmap(Wmat, cmap='viridis', cbar_kws={'label':'wall time (s)'}, ax=ax, linewidths=.3)
        ax.set_xlabel("Worker index")
        ax.set_ylabel("Epoch")
        ax.set_title("Per-worker wall time heatmap")
        p = output_dir / "worker_times_heatmap.png"
        savefig_and_log(fig, p, pdf)

        # Boxplot by epoch to show distribution
        fig, ax = plt.subplots(figsize=(12, 4))
        sns.boxplot(data=[Wmat[i,:] for i in range(Wmat.shape[0])], ax=ax)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Worker wall time (s)")
        ax.set_title("Per-worker wall time distribution (boxplots per epoch)")
        ax.set_xticklabels([str(i+1) for i in range(Wmat.shape[0])], rotation=45)
        p = output_dir / "worker_times_boxplots.png"
        savefig_and_log(fig, p, pdf)
    else:
        warnings.warn("Parallel file has no 'worker_times_s' column — skipping worker heatmaps.")

    # -------------------------
    # Plot 6: Per-core distribution heatmap (if available)
    # -------------------------
    if 'core_dist_hist' in par.columns:
        core_rows = []
        for i in range(n_epochs):
            arr = parse_semicolon_list_field(par['core_dist_hist'].iloc[i], dtype=float)
            if arr.size == 0:
                # guess 1 core
                arr = np.array([np.nan])
            core_rows.append(arr)
        # pad to max cores
        max_cores = max(len(r) for r in core_rows)
        core_mat = np.array([np.pad(r, (0, max_cores - len(r)), constant_values=np.nan) for r in core_rows])
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.heatmap(core_mat, cmap='plasma', cbar_kws={'label':'count'}, ax=ax, linewidths=.2)
        ax.set_xlabel("Logical core index")
        ax.set_ylabel("Epoch")
        ax.set_title("Per-core sample-processing histogram (per-epoch)")
        p = output_dir / "core_distribution_heatmap.png"
        savefig_and_log(fig, p, pdf)
    else:
        warnings.warn("Parallel file has no 'core_dist_hist' column — skipping core heatmap.")

    # -------------------------
    # Plot 7: Gradient norm comparison (if present)
    # -------------------------
    if ('gradw_l2' in seq.columns) and ('gradw_l2' in par.columns):
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(epochs, seq['gradw_l2'].values[:n_epochs], marker='o', label='seq gradW l2')
        ax.plot(epochs, par['gradw_l2'].values[:n_epochs], marker='s', label='par gradW l2')
        ax.set_xlabel("Epoch")
        ax.set_ylabel("L2 norm")
        ax.set_title("Gradient L2 norms: seq vs parallel")
        ax.legend()
        p = output_dir / "gradl2_compare.png"
        savefig_and_log(fig, p, pdf)
        seqg = seq['gradw_l2'].values[:n_epochs].astype(float)
        parg = par['gradw_l2'].values[:n_epochs].astype(float)
        absdiff = np.abs(seqg - parg)
        reldiff = safe_div(absdiff, np.abs(seqg) + 1e-12) * 100.0
    else:
        reldiff = np.full(n_epochs, np.nan)

    # -------------------------
    # Plot 8: Correlation matrix (selected numeric columns)
    # -------------------------
    combined = pd.DataFrame({
        'seq_epoch_time_s': seq['epoch_time_s'].values[:n_epochs].astype(float),
        'par_epoch_time_s': par['epoch_time_s'].values[:n_epochs].astype(float),
        'seq_samples_per_s': seq['samples_per_s'].values[:n_epochs].astype(float),
        'par_samples_per_s': par['samples_per_s'].values[:n_epochs].astype(float),
        'efficiency_pct': efficiency_arr[:n_epochs].astype(float),
        'imbalance': imbalance_arr[:n_epochs].astype(float)
    })
    corr = combined.corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', ax=ax, vmin=-1, vmax=1)
    ax.set_title("Correlation matrix (key metrics)")
    p = output_dir / "correlation_matrix.png"
    savefig_and_log(fig, p, pdf)

    # -------------------------
    # New enhanced visualizations
    # -------------------------
    
    # Resource utilization plots
    plot_resource_utilization(seq, par, epochs, output_dir, pdf, num_workers)
    plot_cpu_time_analysis(seq, par, epochs, output_dir, pdf, num_workers)
    plot_latency_percentiles(seq, par, epochs, output_dir, pdf, num_workers)
    plot_efficiency_breakdown(speedup_arr, efficiency_arr, amdahl_f, epochs, output_dir, pdf, num_workers)
    
    # -------------------------
    # Comprehensive analysis
    # -------------------------
    
    # Resource utilization analysis
    resource_metrics = analyze_resource_utilization(seq, par)
    
    # Latency metrics
    latency_metrics = compute_latency_metrics(seq, par)
    
    # Energy efficiency
    energy_metrics = compute_energy_efficiency(seq, par, num_workers)
    
    # Scalability metrics
    scalability_metrics = compute_scalability_metrics(speedup_arr, efficiency_arr, num_workers)
    
    # Bottleneck detection
    bottlenecks = detect_bottlenecks(seq, par, num_workers)
    
    # -------------------------
    # Summary table + CSV
    # -------------------------
    summary = {
        'num_epochs': int(n_epochs),
        'num_workers': int(num_workers),
        'speedup_mean': float(np.nanmean(speedup_arr[:n_epochs])),
        'speedup_std': float(np.nanstd(speedup_arr[:n_epochs])),
        'efficiency_mean_pct': float(np.nanmean(efficiency_arr[:n_epochs])),
        'efficiency_std_pct': float(np.nanstd(efficiency_arr[:n_epochs])),
        'amdahl_parallel_fraction_mean': float(np.nanmean(amdahl_f[:n_epochs])),
        'worker_time_imbalance_mean': float(np.nanmean(imbalance_arr[:n_epochs])),
        'paired_wilcoxon_pvalue': (float(paired['wilcoxon'].pvalue) if paired.get('wilcoxon') is not None else np.nan),
        'paired_ttest_pvalue': (float(paired['ttest_rel'].pvalue) if paired.get('ttest_rel') is not None else np.nan),
        'scalability_rating': scalability_metrics.get('scalability_rating', 'N/A'),
        'num_bottlenecks': len(bottlenecks)
    }
    
    # Add resource metrics to summary
    if 'cpu' in resource_metrics:
        summary['cpu_seq_mean_pct'] = resource_metrics['cpu']['seq_mean']
        summary['cpu_par_mean_pct'] = resource_metrics['cpu']['par_mean']
    if 'memory' in resource_metrics:
        summary['mem_seq_mean_gb'] = resource_metrics['memory']['seq_mean_gb']
        summary['mem_par_mean_gb'] = resource_metrics['memory']['par_mean_gb']
        summary['mem_overhead_pct'] = resource_metrics['memory']['overhead_pct']
    if 'latency' in latency_metrics:
        summary['latency_improvement_pct'] = latency_metrics['latency']['improvement_pct']
    
    summary_df = pd.DataFrame([summary])
    summary_csv = output_dir / "summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    
    # Save detailed metrics as JSON-like CSV
    detailed_metrics_file = output_dir / "detailed_metrics.txt"
    with open(detailed_metrics_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("DETAILED ANALYSIS REPORT\n")
        f.write("=" * 80 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Sequential CSV: {seq_path}\n")
        f.write(f"Parallel CSV: {par_path}\n")
        f.write(f"Number of Workers: {num_workers}\n")
        f.write(f"Epochs Analyzed: {n_epochs}\n\n")
        
        # Scalability Assessment
        f.write("SCALABILITY ASSESSMENT\n")
        f.write("-" * 80 + "\n")
        for k, v in scalability_metrics.items():
            f.write(f"  {k:.<40} {v}\n")
        f.write("\n")
        
        # Resource Utilization
        f.write("RESOURCE UTILIZATION\n")
        f.write("-" * 80 + "\n")
        if 'cpu' in resource_metrics:
            f.write("  CPU Utilization:\n")
            for k, v in resource_metrics['cpu'].items():
                f.write(f"    {k:.<38} {v:.2f}%\n")
        if 'memory' in resource_metrics:
            f.write("  Memory Utilization:\n")
            for k, v in resource_metrics['memory'].items():
                f.write(f"    {k:.<38} {v:.2f}\n")
        if 'cpu_time' in resource_metrics:
            f.write("  CPU Time:\n")
            for k, v in resource_metrics['cpu_time'].items():
                f.write(f"    {k:.<38} {v:.2f}s\n")
        f.write("\n")
        
        # Latency Analysis
        f.write("LATENCY ANALYSIS\n")
        f.write("-" * 80 + "\n")
        if 'latency' in latency_metrics:
            for k, v in latency_metrics['latency'].items():
                f.write(f"  {k:.<40} {v:.2f}\n")
        f.write("\n")
        
        # Energy Efficiency
        f.write("ENERGY EFFICIENCY\n")
        f.write("-" * 80 + "\n")
        if 'energy' in energy_metrics:
            for k, v in energy_metrics['energy'].items():
                f.write(f"  {k:.<40} {v:.4f}\n")
        f.write("\n")
        
        # Bottleneck Analysis
        f.write("BOTTLENECK ANALYSIS\n")
        f.write("-" * 80 + "\n")
        if bottlenecks:
            for i, bn in enumerate(bottlenecks, 1):
                f.write(f"\n  Bottleneck #{i}: {bn['type']} (Severity: {bn['severity']})\n")
                f.write(f"    Description: {bn['description']}\n")
                f.write(f"    Recommendation: {bn['recommendation']}\n")
        else:
            f.write("  No significant bottlenecks detected.\n")
        f.write("\n")

    # write a comprehensive textual summary pdf page
    if pdf:
        txt = []
        txt.append("=" * 80)
        txt.append("PARALLEL vs SEQUENTIAL COMPARISON REPORT")
        txt.append("=" * 80)
        txt.append("")
        txt.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        txt.append(f"Sequential CSV: {seq_path}")
        txt.append(f"Parallel CSV: {par_path}")
        txt.append(f"Epochs analyzed: {n_epochs}")
        txt.append(f"Number of workers: {num_workers}")
        txt.append("")
        txt.append("KEY PERFORMANCE METRICS:")
        txt.append("-" * 80)
        for k, v in summary.items():
            if isinstance(v, float):
                txt.append(f"  {k:.<40} {v:.4f}")
            else:
                txt.append(f"  {k:.<40} {v}")
        txt.append("")
        txt.append("SCALABILITY RATING: " + scalability_metrics.get('scalability_rating', 'N/A'))
        txt.append("")
        if bottlenecks:
            txt.append("DETECTED BOTTLENECKS:")
            for bn in bottlenecks:
                txt.append(f"  • {bn['type']} ({bn['severity']}): {bn['description']}")
        else:
            txt.append("No significant bottlenecks detected.")
        txt.append("")
        txt.append("=" * 80)
        
        # make a simple page
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.02, 0.98, "\n".join(txt), fontsize=9, va='top', family='monospace')
        savefig_and_log(fig, output_dir / "summary_page.png", pdf)

    if pdf:
        pdf.close()

    # print comprehensive console report
    print("\n" + "=" * 80)
    print("COMPREHENSIVE COMPARISON ANALYSIS")
    print("=" * 80)
    print(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Sequential: {seq_path}")
    print(f"Parallel: {par_path}")
    print(f"Workers: {num_workers} | Epochs: {n_epochs}\n")
    
    print("SCALABILITY ASSESSMENT:")
    print("-" * 80)
    for k, v in scalability_metrics.items():
        if isinstance(v, float):
            print(f"  {k:.<40} {v:.4f}")
        else:
            print(f"  {k:.<40} {v}")
    
    print("\nRESOURCE UTILIZATION:")
    print("-" * 80)
    if 'cpu' in resource_metrics:
        print(f"  CPU (Sequential):  {resource_metrics['cpu']['seq_mean']:.1f}% ± {resource_metrics['cpu']['seq_std']:.1f}%")
        print(f"  CPU (Parallel):    {resource_metrics['cpu']['par_mean']:.1f}% ± {resource_metrics['cpu']['par_std']:.1f}%")
    if 'memory' in resource_metrics:
        print(f"  Memory (Sequential): {resource_metrics['memory']['seq_mean_gb']:.2f}GB (max: {resource_metrics['memory']['seq_max_gb']:.2f}GB)")
        print(f"  Memory (Parallel):   {resource_metrics['memory']['par_mean_gb']:.2f}GB (max: {resource_metrics['memory']['par_max_gb']:.2f}GB)")
        print(f"  Memory Overhead:     {resource_metrics['memory']['overhead_pct']:.1f}%")
    
    print("\nLATENCY ANALYSIS:")
    print("-" * 80)
    if 'latency' in latency_metrics:
        lat = latency_metrics['latency']
        print(f"  Sequential Mean:  {lat['seq_mean_ms']:.2f}ms (P95: {lat['seq_p95_ms']:.2f}ms, P99: {lat['seq_p99_ms']:.2f}ms)")
        print(f"  Parallel Mean:    {lat['par_mean_ms']:.2f}ms (P95: {lat['par_p95_ms']:.2f}ms, P99: {lat['par_p99_ms']:.2f}ms)")
        print(f"  Improvement:      {lat['improvement_pct']:.1f}%")
    
    if bottlenecks:
        print("\nBOTTLENECK ANALYSIS:")
        print("-" * 80)
        for bn in bottlenecks:
            print(f"  [{bn['severity']}] {bn['type']}: {bn['description']}")
            print(f"         → {bn['recommendation']}")
    
    print(f"\nSaved plots and report to: {output_dir}")
    print("=" * 80 + "\n")

    # return paths for potential further automation
    exports = {
        'output_dir': str(output_dir),
        'pdf': str(pdf_path) if generate_pdf else None,
        'summary_csv': str(summary_csv),
        'detailed_metrics': str(detailed_metrics_file)
    }
    return exports

# ---------------------------
# CLI
# ---------------------------

def main():
    parser = argparse.ArgumentParser(description="Advanced comparison: Sequential vs Parallel training metrics.")
    parser.add_argument('seq_csv', type=str, help='Sequential metrics CSV (epoch rows).')
    parser.add_argument('par_csv', type=str, help='Parallel metrics CSV (epoch rows).')
    parser.add_argument('num_workers', type=int, help='Number of parallel workers used in the run.')
    parser.add_argument('--output', '-o', type=str, default='results', help='Output directory.')
    parser.add_argument('--dpi', type=int, default=150, help='DPI for saved images.')
    parser.add_argument('--no-pdf', action='store_true', help='Do not generate a multipage PDF report (only images).')
    args = parser.parse_args()

    # validate files
    if not os.path.exists(args.seq_csv):
        print(f"Sequential CSV not found: {args.seq_csv}", file=sys.stderr); sys.exit(2)
    if not os.path.exists(args.par_csv):
        print(f"Parallel CSV not found: {args.par_csv}", file=sys.stderr); sys.exit(2)

    try:
        exports = generate_report(args.seq_csv, args.par_csv, args.num_workers, args.output, dpi=args.dpi, generate_pdf=not args.no_pdf)
        print("Done. Exports:")
        for k, v in exports.items():
            print(f"  {k}: {v}")
    except Exception as e:
        print("Error during analysis:", e, file=sys.stderr)
        raise

if __name__ == "__main__":
    main()