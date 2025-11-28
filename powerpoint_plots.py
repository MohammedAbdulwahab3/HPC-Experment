#!/usr/bin/env python3
"""
PowerPoint-Ready Visualization Suite - ENHANCED v2
Beautiful, modern plots for comparing sequential vs parallel training.
Includes ALL metrics: distributions, CPU/memory analysis, gradients, worker loads, and more.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# ============================================================================
# COLOR PALETTES
# ============================================================================

class ModernPalette:
    SEQUENTIAL = '#2E86AB'
    PARALLEL_2W = '#A23B72'
    PARALLEL_3W = '#F18F01'
    PARALLEL_4W = '#C73E1D'
    
    # Additional colors for gradients
    ACCENT_GREEN = '#06A77D'
    ACCENT_RED = '#D62828'
    ACCENT_ORANGE = '#F77F00'
    
    @staticmethod
    def get_worker_colors():
        return {
            'Sequential': ModernPalette.SEQUENTIAL,
            '2 Workers': ModernPalette.PARALLEL_2W,
            '3 Workers': ModernPalette.PARALLEL_3W,
            '4 Workers': ModernPalette.PARALLEL_4W,
        }

def setup_modern_style():
    plt.style.use('default')
    plt.rcParams.update({
        'figure.facecolor': '#FFFFFF',
        'axes.facecolor': '#FFFFFF',
        'axes.edgecolor': '#E0E0E0',
        'axes.linewidth': 1.5,
        'axes.grid': True,
        'grid.color': '#F0F0F0',
        'grid.linewidth': 0.8,
        'font.family': 'sans-serif',
        'font.sans-serif': ['Segoe UI', 'Roboto', 'Helvetica Neue', 'Arial'],
        'font.size': 11,
        'axes.titlesize': 18,
        'axes.labelsize': 13,
        'legend.fontsize': 11,
    })

# ============================================================================
# DATA LOADING
# ============================================================================

def load_metrics(seq_csv, par_2w_csv, par_3w_csv, par_4w_csv):
    return {
        'Sequential': pd.read_csv(seq_csv),
        '2 Workers': pd.read_csv(par_2w_csv),
        '3 Workers': pd.read_csv(par_3w_csv),
        '4 Workers': pd.read_csv(par_4w_csv),
    }

# ============================================================================
# PLOT 1: EPOCH TIME COMPARISON
# ============================================================================

def plot_epoch_time_comparison(data_dict, output_dir):
    fig, ax = plt.subplots(figsize=(14, 8))
    colors = ModernPalette.get_worker_colors()
    labels = list(data_dict.keys())
    
    means = [data_dict[label]['epoch_time_s'].mean() for label in labels]
    stds = [data_dict[label]['epoch_time_s'].std() for label in labels]
    
    x_pos = np.arange(len(labels))
    bars = ax.bar(x_pos, means, yerr=stds, capsize=8, 
                   color=[colors[label] for label in labels],
                   edgecolor='white', linewidth=2.5, alpha=0.85,
                   error_kw={'linewidth': 2.5})
    
    for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + std + 0.05,
                f'{mean:.3f}s', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    seq_time = means[0]
    for i in range(1, len(means)):
        speedup = seq_time / means[i]
        ax.text(i, means[i] * 0.5, f'{speedup:.2f}x', 
                ha='center', va='center', fontsize=11, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.3))
    
    ax.set_ylabel('Average Epoch Time (seconds)', fontsize=14, fontweight='bold')
    ax.set_title('Epoch Time Comparison\nSequential vs Parallel (2W, 3W, 4W)', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=12, fontweight='bold')
    ax.set_ylim(0, max(means) * 1.25)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/01_epoch_time_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 01_epoch_time_comparison.png")

# ============================================================================
# PLOT 2: THROUGHPUT TREND
# ============================================================================

def plot_throughput_trend(data_dict, output_dir):
    fig, ax = plt.subplots(figsize=(16, 8))
    colors = ModernPalette.get_worker_colors()
    labels = list(data_dict.keys())
    epochs = data_dict['Sequential']['epoch'].values
    
    for label in labels:
        throughput = data_dict[label]['samples_per_s'].values
        ax.plot(epochs, throughput, linewidth=3, label=label, 
                color=colors[label], marker='o', markersize=4, alpha=0.8)
        ax.fill_between(epochs, throughput, alpha=0.15, color=colors[label])
    
    ax.set_xlabel('Epoch', fontsize=14, fontweight='bold')
    ax.set_ylabel('Throughput (samples/sec)', fontsize=14, fontweight='bold')
    ax.set_title('Throughput Trend Across Epochs\nHigher is Better', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc='best', fontsize=12, framealpha=0.95, edgecolor='black', fancybox=True)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/02_throughput_trend.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 02_throughput_trend.png")

# ============================================================================
# PLOT 3: SPEEDUP & EFFICIENCY
# ============================================================================

def plot_speedup_factor(data_dict, output_dir):
    """Separate plot for speedup factor only."""
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = ModernPalette.get_worker_colors()
    
    seq_time = data_dict['Sequential']['epoch_time_s'].mean()
    labels = ['2 Workers', '3 Workers', '4 Workers']
    num_workers = [2, 3, 4]
    
    speedups = []
    for label, nw in zip(labels, num_workers):
        par_time = data_dict[label]['epoch_time_s'].mean()
        speedup = seq_time / par_time
        speedups.append(speedup)
    
    bars = ax.bar(labels, speedups, color=[colors[l] for l in labels],
                  edgecolor='white', linewidth=2.5, alpha=0.85)
    ax.axhline(y=4, color='red', linestyle='--', linewidth=2.5, alpha=0.6, label='Ideal (4W)')
    ax.axhline(y=3, color='orange', linestyle='--', linewidth=2.5, alpha=0.6, label='Ideal (3W)')
    ax.axhline(y=2, color='purple', linestyle='--', linewidth=2.5, alpha=0.6, label='Ideal (2W)')
    
    ax.set_ylabel('Speedup (x)', fontsize=14, fontweight='bold')
    ax.set_title('Speedup Factor Analysis\nSequential vs Parallel', fontsize=16, fontweight='bold', pad=20)
    ax.set_ylim(0, max(speedups) * 1.3)
    
    for bar, val in zip(bars, speedups):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{val:.2f}x', ha='center', fontweight='bold', fontsize=12)
    
    ax.legend(fontsize=12, loc='upper left', framealpha=0.95)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/03_speedup_factor.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 03_speedup_factor.png")

def plot_real_efficiency(data_dict, output_dir):
    """Separate plot for real efficiency."""
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = ModernPalette.get_worker_colors()
    
    seq_time = data_dict['Sequential']['epoch_time_s'].mean()
    labels = ['2 Workers', '3 Workers', '4 Workers']
    num_workers = [2, 3, 4]
    
    speedups = []
    efficiencies = []
    
    for label, nw in zip(labels, num_workers):
        par_time = data_dict[label]['epoch_time_s'].mean()
        speedup = seq_time / par_time
        efficiency = (speedup / nw) * 100
        speedups.append(speedup)
        efficiencies.append(efficiency)
    
    bars = ax.bar(labels, efficiencies, color=[colors[l] for l in labels],
                  edgecolor='white', linewidth=2.5, alpha=0.85)
    ax.axhline(y=100, color='green', linestyle='--', linewidth=2.5, alpha=0.6, label='Perfect Efficiency (100%)')
    ax.axhline(y=80, color='orange', linestyle=':', linewidth=2, alpha=0.5, label='Good Efficiency (80%)')
    
    ax.set_ylabel('Efficiency (%)', fontsize=14, fontweight='bold')
    ax.set_title('Real Parallel Efficiency\nActual vs Ideal Performance', fontsize=16, fontweight='bold', pad=20)
    ax.set_ylim(0, 120)
    
    for bar, val in zip(bars, efficiencies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{val:.1f}%', ha='center', fontweight='bold', fontsize=12)
    
    ax.legend(fontsize=12, loc='upper right', framealpha=0.95)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/04_real_efficiency.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 04_real_efficiency.png")


def plot_speedup_efficiency(data_dict, output_dir):
    """Compatibility wrapper: generate both speedup factor and real efficiency plots.

    Historically the code called `plot_speedup_efficiency`. The project now has
    `plot_speedup_factor` and `plot_real_efficiency`. This wrapper keeps the
    original call working by invoking both.
    """
    # Generate speedup factor plot
    plot_speedup_factor(data_dict, output_dir)
    # Generate real efficiency plot
    plot_real_efficiency(data_dict, output_dir)
    print("✓ Generated combined speedup & efficiency plots")

def plot_amdahl_efficiency(data_dict, output_dir):
    """Amdahl's law estimation with parallel fraction."""
    fig, ax = plt.subplots(figsize=(14, 9))
    colors = ModernPalette.get_worker_colors()
    
    seq_time = data_dict['Sequential']['epoch_time_s'].mean()
    labels = ['2 Workers', '3 Workers', '4 Workers']
    num_workers = [2, 3, 4]
    
    # Calculate actual speedups
    actual_speedups = []
    for label in labels:
        par_time = data_dict[label]['epoch_time_s'].mean()
        speedup = seq_time / par_time
        actual_speedups.append(speedup)
    
    # Estimate parallel fraction using Amdahl's law: S = 1 / ((1-f) + f/P)
    # Rearranging: f = (1 - 1/S) / (1 - 1/P)
    parallel_fractions = []
    for speedup, p in zip(actual_speedups, num_workers):
        if speedup > 0:
            f = (1 - 1/speedup) / (1 - 1/p) if p > 1 else 0
            f = max(0, min(1, f))  # Clamp between 0 and 1
            parallel_fractions.append(f)
        else:
            parallel_fractions.append(0)
    
    # Create grouped bar chart
    x_pos = np.arange(len(labels))
    width = 0.35
    
    # Real efficiency
    real_efficiencies = [(speedup / p) * 100 for speedup, p in zip(actual_speedups, num_workers)]
    
    # Theoretical efficiency based on Amdahl
    amdahl_efficiencies = []
    for f, p in zip(parallel_fractions, num_workers):
        speedup_amdahl = 1 / ((1 - f) + f / p)
        eff_amdahl = (speedup_amdahl / p) * 100
        amdahl_efficiencies.append(eff_amdahl)
    
    bars1 = ax.bar(x_pos - width/2, real_efficiencies, width, label='Real Efficiency',
                   color='#FF6B6B', edgecolor='white', linewidth=2, alpha=0.85)
    bars2 = ax.bar(x_pos + width/2, amdahl_efficiencies, width, label="Amdahl's Law Estimation",
                   color='#4ECDC4', edgecolor='white', linewidth=2, alpha=0.85)
    
    ax.axhline(y=100, color='green', linestyle='--', linewidth=2.5, alpha=0.6, label='Perfect (100%)')
    ax.axhline(y=89, color='#FFD700', linestyle=':', linewidth=2.5, alpha=0.7, label='Target (89%)')
    
    ax.set_ylabel('Efficiency (%)', fontsize=14, fontweight='bold')
    ax.set_title("Amdahl's Law: Real vs Theoretical Efficiency\nParallel Fraction Estimation", 
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=12, fontweight='bold')
    ax.set_ylim(0, 120)
    ax.legend(fontsize=12, loc='upper right', framealpha=0.95)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, val in zip(bars1, real_efficiencies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                f'{val:.1f}%', ha='center', fontweight='bold', fontsize=10)
    
    for bar, val in zip(bars2, amdahl_efficiencies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                f'{val:.1f}%', ha='center', fontweight='bold', fontsize=10)
    
    # Add parallel fraction info
    info_text = "Estimated Parallel Fractions:\n"
    for label, f in zip(labels, parallel_fractions):
        info_text += f"{label}: {f:.1%}\n"
    
    ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
            fontweight='bold', family='monospace')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/05_amdahl_efficiency.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 05_amdahl_efficiency.png")

# ============================================================================
# PLOT 4: CPU UTILIZATION ANALYSIS (Enhanced)
# ============================================================================

def plot_cpu_utilization_analysis(data_dict, output_dir):
    fig = plt.figure(figsize=(18, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
    colors = ModernPalette.get_worker_colors()
    labels = list(data_dict.keys())
    
    # 1. CPU Utilization Heatmap
    ax1 = fig.add_subplot(gs[0, :2])
    cpu_data = np.array([data_dict[label]['cpu_util_pct'].values[:40] for label in labels])
    im = ax1.imshow(cpu_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=100)
    cbar = plt.colorbar(im, ax=ax1, label='CPU Utilization (%)')
    ax1.set_yticks(np.arange(len(labels)))
    ax1.set_yticklabels(labels, fontsize=11, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax1.set_title('CPU Utilization Heatmap (First 40 Epochs)', fontsize=13, fontweight='bold')
    
    # 2. CPU Distribution Box Plot
    ax2 = fig.add_subplot(gs[0, 2])
    cpu_data_list = [data_dict[label]['cpu_util_pct'].values for label in labels]
    bp = ax2.boxplot(cpu_data_list, labels=labels, patch_artist=True)
    for patch, label in zip(bp['boxes'], labels):
        patch.set_facecolor(colors[label])
        patch.set_alpha(0.7)
    ax2.set_ylabel('CPU Utilization (%)', fontsize=11, fontweight='bold')
    ax2.set_title('CPU Distribution', fontsize=13, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    
    # 3. CPU Mean Comparison
    ax3 = fig.add_subplot(gs[1, 0])
    cpu_means = [data_dict[label]['cpu_util_pct'].mean() for label in labels]
    cpu_stds = [data_dict[label]['cpu_util_pct'].std() for label in labels]
    bars = ax3.bar(labels, cpu_means, yerr=cpu_stds, capsize=8,
                   color=[colors[l] for l in labels], edgecolor='white', 
                   linewidth=2, alpha=0.85, error_kw={'linewidth': 2})
    ax3.set_ylabel('CPU Utilization (%)', fontsize=11, fontweight='bold')
    ax3.set_title('Mean CPU Utilization', fontsize=13, fontweight='bold')
    ax3.set_ylim(0, 120)
    for bar, val in zip(bars, cpu_means):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{val:.1f}%', ha='center', fontweight='bold', fontsize=10)
    
    # 4. CPU Trend Line
    ax4 = fig.add_subplot(gs[1, 1])
    epochs = data_dict['Sequential']['epoch'].values
    for label in labels:
        ax4.plot(epochs, data_dict[label]['cpu_util_pct'].values, 
                linewidth=2.5, label=label, color=colors[label], alpha=0.8)
    ax4.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax4.set_ylabel('CPU Utilization (%)', fontsize=11, fontweight='bold')
    ax4.set_title('CPU Utilization Trend', fontsize=13, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    
    # 5. CPU Histogram Distribution
    ax5 = fig.add_subplot(gs[1, 2])
    for label in labels:
        ax5.hist(data_dict[label]['cpu_util_pct'].values, bins=20, 
                alpha=0.6, label=label, color=colors[label], edgecolor='black')
    ax5.set_xlabel('CPU Utilization (%)', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Frequency', fontsize=11, fontweight='bold')
    ax5.set_title('CPU Distribution Histogram', fontsize=13, fontweight='bold')
    ax5.legend(fontsize=10)
    ax5.grid(axis='y', alpha=0.3)
    
    fig.suptitle('CPU Utilization Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/06_cpu_utilization_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 06_cpu_utilization_analysis.png")

# ============================================================================
# PLOT 5: MEMORY USAGE ANALYSIS (Enhanced)
# ============================================================================

def plot_memory_usage_analysis(data_dict, output_dir):
    fig = plt.figure(figsize=(18, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
    colors = ModernPalette.get_worker_colors()
    labels = list(data_dict.keys())
    epochs = data_dict['Sequential']['epoch'].values
    
    # 1. Memory Trend
    ax1 = fig.add_subplot(gs[0, :2])
    for label in labels:
        memory_mb = data_dict[label]['rss_kb'].values / 1024
        ax1.plot(epochs, memory_mb, linewidth=3, label=label, 
                color=colors[label], marker='s', markersize=4, alpha=0.8)
        ax1.fill_between(epochs, memory_mb, alpha=0.15, color=colors[label])
    ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Memory Usage (MB)', fontsize=12, fontweight='bold')
    ax1.set_title('Memory Consumption Across Epochs', fontsize=13, fontweight='bold')
    ax1.legend(loc='best', fontsize=11, framealpha=0.95, edgecolor='black', fancybox=True)
    ax1.grid(True, alpha=0.3)
    
    # 2. Memory Distribution Box Plot
    ax2 = fig.add_subplot(gs[0, 2])
    memory_data_list = [data_dict[label]['rss_kb'].values / 1024 for label in labels]
    bp = ax2.boxplot(memory_data_list, labels=labels, patch_artist=True)
    for patch, label in zip(bp['boxes'], labels):
        patch.set_facecolor(colors[label])
        patch.set_alpha(0.7)
    ax2.set_ylabel('Memory (MB)', fontsize=11, fontweight='bold')
    ax2.set_title('Memory Distribution', fontsize=13, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    
    # 3. Memory Mean Comparison
    ax3 = fig.add_subplot(gs[1, 0])
    memory_means = [data_dict[label]['rss_kb'].mean() / 1024 for label in labels]
    memory_stds = [data_dict[label]['rss_kb'].std() / 1024 for label in labels]
    bars = ax3.bar(labels, memory_means, yerr=memory_stds, capsize=8,
                   color=[colors[l] for l in labels], edgecolor='white', 
                   linewidth=2, alpha=0.85, error_kw={'linewidth': 2})
    ax3.set_ylabel('Memory (MB)', fontsize=11, fontweight='bold')
    ax3.set_title('Mean Memory Usage', fontsize=13, fontweight='bold')
    for bar, val in zip(bars, memory_means):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{val:.0f}', ha='center', fontweight='bold', fontsize=10)
    
    # 4. Memory Min/Max/Mean
    ax4 = fig.add_subplot(gs[1, 1])
    x_pos = np.arange(len(labels))
    width = 0.25
    memory_mins = [data_dict[label]['rss_kb'].min() / 1024 for label in labels]
    memory_maxs = [data_dict[label]['rss_kb'].max() / 1024 for label in labels]
    
    ax4.bar(x_pos - width, memory_mins, width, label='Min', alpha=0.8, color='#90EE90')
    ax4.bar(x_pos, memory_means, width, label='Mean', alpha=0.8, color='#FFD700')
    ax4.bar(x_pos + width, memory_maxs, width, label='Max', alpha=0.8, color='#FF6B6B')
    ax4.set_ylabel('Memory (MB)', fontsize=11, fontweight='bold')
    ax4.set_title('Memory Min/Mean/Max', fontsize=13, fontweight='bold')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(labels)
    ax4.legend(fontsize=10)
    ax4.grid(axis='y', alpha=0.3)
    
    # 5. Memory Histogram Distribution
    ax5 = fig.add_subplot(gs[1, 2])
    for label in labels:
        ax5.hist(data_dict[label]['rss_kb'].values / 1024, bins=20, 
                alpha=0.6, label=label, color=colors[label], edgecolor='black')
    ax5.set_xlabel('Memory (MB)', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Frequency', fontsize=11, fontweight='bold')
    ax5.set_title('Memory Distribution Histogram', fontsize=13, fontweight='bold')
    ax5.legend(fontsize=10)
    ax5.grid(axis='y', alpha=0.3)
    
    fig.suptitle('Memory Usage Analysis', fontsize=16, fontweight='bold')
    plt.savefig(f'{output_dir}/05_memory_usage_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 05_memory_usage_analysis.png")

# ============================================================================
# PLOT 6: GRADIENT ANALYSIS
# ============================================================================

def plot_gradient_analysis(data_dict, output_dir):
    fig = plt.figure(figsize=(18, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
    colors = ModernPalette.get_worker_colors()
    labels = list(data_dict.keys())
    epochs = data_dict['Sequential']['epoch'].values
    
    # 1. Gradient W L2 Norm Trend
    ax1 = fig.add_subplot(gs[0, 0])
    for label in labels:
        ax1.plot(epochs, data_dict[label]['gradW_l2'].values, 
                linewidth=2.5, label=label, color=colors[label], alpha=0.8, marker='o', markersize=3)
    ax1.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Gradient W L2 Norm', fontsize=11, fontweight='bold')
    ax1.set_title('Weight Gradient L2 Norm Trend', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 2. Gradient b L2 Norm Trend
    ax2 = fig.add_subplot(gs[0, 1])
    for label in labels:
        ax2.plot(epochs, data_dict[label]['gradb_l2'].values, 
                linewidth=2.5, label=label, color=colors[label], alpha=0.8, marker='s', markersize=3)
    ax2.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Gradient b L2 Norm', fontsize=11, fontweight='bold')
    ax2.set_title('Bias Gradient L2 Norm Trend', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # 3. Gradient W Distribution
    ax3 = fig.add_subplot(gs[0, 2])
    gradW_data_list = [data_dict[label]['gradW_l2'].values for label in labels]
    bp = ax3.boxplot(gradW_data_list, labels=labels, patch_artist=True)
    for patch, label in zip(bp['boxes'], labels):
        patch.set_facecolor(colors[label])
        patch.set_alpha(0.7)
    ax3.set_ylabel('Gradient W L2 Norm', fontsize=11, fontweight='bold')
    ax3.set_title('Weight Gradient Distribution', fontsize=13, fontweight='bold')
    ax3.grid(axis='y', alpha=0.3)
    
    # 4. Weight L2 Norm Trend
    ax4 = fig.add_subplot(gs[1, 0])
    for label in labels:
        ax4.plot(epochs, data_dict[label]['W_l2'].values, 
                linewidth=2.5, label=label, color=colors[label], alpha=0.8, marker='o', markersize=3)
    ax4.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Weight L2 Norm', fontsize=11, fontweight='bold')
    ax4.set_title('Weight L2 Norm Trend', fontsize=13, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    
    # 5. Bias L2 Norm Trend
    ax5 = fig.add_subplot(gs[1, 1])
    for label in labels:
        ax5.plot(epochs, data_dict[label]['b_l2'].values, 
                linewidth=2.5, label=label, color=colors[label], alpha=0.8, marker='s', markersize=3)
    ax5.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Bias L2 Norm', fontsize=11, fontweight='bold')
    ax5.set_title('Bias L2 Norm Trend', fontsize=13, fontweight='bold')
    ax5.legend(fontsize=10)
    ax5.grid(True, alpha=0.3)
    
    # 6. Gradient Magnitude Comparison
    ax6 = fig.add_subplot(gs[1, 2])
    gradW_means = [data_dict[label]['gradW_l2'].mean() for label in labels]
    gradb_means = [data_dict[label]['gradb_l2'].mean() for label in labels]
    x_pos = np.arange(len(labels))
    width = 0.35
    ax6.bar(x_pos - width/2, gradW_means, width, label='Grad W', alpha=0.8, color='#FF6B6B')
    ax6.bar(x_pos + width/2, gradb_means, width, label='Grad b', alpha=0.8, color='#4ECDC4')
    ax6.set_ylabel('Mean L2 Norm', fontsize=11, fontweight='bold')
    ax6.set_title('Mean Gradient Magnitudes', fontsize=13, fontweight='bold')
    ax6.set_xticks(x_pos)
    ax6.set_xticklabels(labels)
    ax6.legend(fontsize=10)
    ax6.grid(axis='y', alpha=0.3)
    
    fig.suptitle('Gradient Analysis', fontsize=16, fontweight='bold')
    plt.savefig(f'{output_dir}/06_gradient_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 06_gradient_analysis.png")

# ============================================================================
# PLOT 7: SCALABILITY CURVE
# ============================================================================

def plot_scalability_curve(data_dict, output_dir):
    fig, ax = plt.subplots(figsize=(14, 8))
    
    seq_time = data_dict['Sequential']['epoch_time_s'].mean()
    worker_counts = [1, 2, 3, 4]
    actual_speedups = [1.0]
    ideal_speedups = [1.0]
    
    for label, num_workers in [('2 Workers', 2), ('3 Workers', 3), ('4 Workers', 4)]:
        par_time = data_dict[label]['epoch_time_s'].mean()
        speedup = seq_time / par_time
        actual_speedups.append(speedup)
        ideal_speedups.append(num_workers)
    
    ax.plot(worker_counts, ideal_speedups, 'o--', linewidth=3, markersize=10,
            label='Ideal Speedup', color='#FF6B6B', alpha=0.7)
    ax.plot(worker_counts, actual_speedups, 'o-', linewidth=3, markersize=10,
            label='Actual Speedup', color='#4ECDC4', alpha=0.9)
    ax.fill_between(worker_counts, ideal_speedups, actual_speedups, 
                    alpha=0.2, color='#FFD93D')
    
    ax.set_xlabel('Number of Workers', fontsize=14, fontweight='bold')
    ax.set_ylabel('Speedup Factor', fontsize=14, fontweight='bold')
    ax.set_title('Scalability Curve: Ideal vs Actual Performance', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(worker_counts)
    ax.legend(fontsize=12, loc='upper left', framealpha=0.95, edgecolor='black', fancybox=True)
    ax.grid(True, alpha=0.3)
    
    for i, (w, actual, ideal) in enumerate(zip(worker_counts, actual_speedups, ideal_speedups)):
        efficiency = (actual / ideal) * 100
        ax.text(w, actual + 0.15, f'{actual:.2f}x\n({efficiency:.0f}%)', 
                ha='center', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/07_scalability_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 07_scalability_curve.png")

# ============================================================================
# PLOT 8: WORKER LOAD DISTRIBUTION (for parallel runs)
# ============================================================================

def plot_worker_load_distribution(data_dict, output_dir):
    fig = plt.figure(figsize=(18, 10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
    colors = ModernPalette.get_worker_colors()
    
    # Only plot for parallel configurations
    parallel_labels = ['2 Workers', '3 Workers', '4 Workers']
    
    for idx, label in enumerate(parallel_labels):
        if label not in data_dict:
            continue
            
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        
        # Parse worker times
        worker_times_str = data_dict[label]['worker_times_s'].values
        worker_times_list = []
        
        for times_str in worker_times_str:
            times = [float(t) for t in str(times_str).split(';')]
            worker_times_list.append(times)
        
        worker_times_array = np.array(worker_times_list)
        epochs = data_dict[label]['epoch'].values
        
        # Plot worker times
        num_workers = worker_times_array.shape[1]
        for w in range(num_workers):
            ax.plot(epochs, worker_times_array[:, w], linewidth=2.5, 
                   label=f'Worker {w+1}', marker='o', markersize=3, alpha=0.8)
        
        ax.set_xlabel('Epoch', fontsize=11, fontweight='bold')
        ax.set_ylabel('Worker Time (s)', fontsize=11, fontweight='bold')
        ax.set_title(f'Worker Load Distribution - {label}', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    
    # 4th subplot: Load Balance Efficiency
    ax4 = fig.add_subplot(gs[1, 1])
    load_balance_data = []
    load_balance_labels = []
    
    for label in parallel_labels:
        if label not in data_dict:
            continue
        
        worker_times_str = data_dict[label]['worker_times_s'].values
        worker_times_list = []
        
        for times_str in worker_times_str:
            times = [float(t) for t in str(times_str).split(';')]
            worker_times_list.append(times)
        
        worker_times_array = np.array(worker_times_list)
        
        # Calculate load balance: (max - min) / max * 100
        max_times = worker_times_array.max(axis=1)
        min_times = worker_times_array.min(axis=1)
        load_imbalance = ((max_times - min_times) / max_times * 100).mean()
        load_balance = 100 - load_imbalance
        
        load_balance_data.append(load_balance)
        load_balance_labels.append(label)
    
    bars = ax4.bar(load_balance_labels, load_balance_data, 
                   color=[colors[l] for l in load_balance_labels],
                   edgecolor='white', linewidth=2, alpha=0.85)
    ax4.axhline(y=100, color='green', linestyle='--', linewidth=2, alpha=0.5, label='Perfect Balance')
    ax4.set_ylabel('Load Balance (%)', fontsize=11, fontweight='bold')
    ax4.set_title('Worker Load Balance Efficiency', fontsize=13, fontweight='bold')
    ax4.set_ylim(0, 110)
    ax4.legend(fontsize=10)
    for bar, val in zip(bars, load_balance_data):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val:.1f}%', ha='center', fontweight='bold', fontsize=10)
    
    fig.suptitle('Worker Load Distribution Analysis', fontsize=16, fontweight='bold')
    plt.savefig(f'{output_dir}/08_worker_load_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 08_worker_load_distribution.png")

# ============================================================================
# PLOT 9: COMPREHENSIVE DASHBOARD
# ============================================================================

def plot_comprehensive_dashboard(data_dict, output_dir):
    fig = plt.figure(figsize=(20, 14))
    gs = GridSpec(4, 3, figure=fig, hspace=0.35, wspace=0.3)
    colors = ModernPalette.get_worker_colors()
    labels = list(data_dict.keys())
    
    # 1. Epoch Time Distribution
    ax1 = fig.add_subplot(gs[0, 0])
    epoch_times = [data_dict[label]['epoch_time_s'].values for label in labels]
    bp = ax1.boxplot(epoch_times, labels=labels, patch_artist=True)
    for patch, label in zip(bp['boxes'], labels):
        patch.set_facecolor(colors[label])
        patch.set_alpha(0.7)
    ax1.set_ylabel('Time (s)', fontsize=10, fontweight='bold')
    ax1.set_title('Epoch Time Distribution', fontsize=11, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    
    # 2. Mean Throughput
    ax2 = fig.add_subplot(gs[0, 1])
    throughputs = [data_dict[label]['samples_per_s'].mean() for label in labels]
    bars = ax2.bar(labels, throughputs, color=[colors[l] for l in labels],
                   edgecolor='white', linewidth=2, alpha=0.85)
    ax2.set_ylabel('Samples/sec', fontsize=10, fontweight='bold')
    ax2.set_title('Mean Throughput', fontsize=11, fontweight='bold')
    for bar, val in zip(bars, throughputs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000,
                f'{val:.0f}', ha='center', fontweight='bold', fontsize=9)
    
    # 3. CPU Utilization
    ax3 = fig.add_subplot(gs[0, 2])
    cpu_utils = [data_dict[label]['cpu_util_pct'].mean() for label in labels]
    bars = ax3.bar(labels, cpu_utils, color=[colors[l] for l in labels],
                   edgecolor='white', linewidth=2, alpha=0.85)
    ax3.set_ylabel('CPU %', fontsize=10, fontweight='bold')
    ax3.set_title('Mean CPU Utilization', fontsize=11, fontweight='bold')
    ax3.set_ylim(0, 120)
    for bar, val in zip(bars, cpu_utils):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{val:.1f}%', ha='center', fontweight='bold', fontsize=9)
    
    # 4. Memory Usage
    ax4 = fig.add_subplot(gs[1, 0])
    memory_mb = [data_dict[label]['rss_kb'].mean() / 1024 for label in labels]
    bars = ax4.bar(labels, memory_mb, color=[colors[l] for l in labels],
                   edgecolor='white', linewidth=2, alpha=0.85)
    ax4.set_ylabel('Memory (MB)', fontsize=10, fontweight='bold')
    ax4.set_title('Mean Memory Usage', fontsize=11, fontweight='bold')
    for bar, val in zip(bars, memory_mb):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                f'{val:.0f}', ha='center', fontweight='bold', fontsize=9)
    
    # 5. Speedup
    ax5 = fig.add_subplot(gs[1, 1])
    seq_time = data_dict['Sequential']['epoch_time_s'].mean()
    speedups = [1.0]
    for label in labels[1:]:
        speedups.append(seq_time / data_dict[label]['epoch_time_s'].mean())
    bars = ax5.bar(labels, speedups, color=[colors[l] for l in labels],
                   edgecolor='white', linewidth=2, alpha=0.85)
    ax5.set_ylabel('Speedup (x)', fontsize=10, fontweight='bold')
    ax5.set_title('Speedup vs Sequential', fontsize=11, fontweight='bold')
    for bar, val in zip(bars, speedups):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f'{val:.2f}x', ha='center', fontweight='bold', fontsize=9)
    
    # 6. Efficiency
    ax6 = fig.add_subplot(gs[1, 2])
    efficiencies = [100.0]
    for i, label in enumerate(labels[1:], 1):
        speedup = speedups[i]
        num_workers = i + 1
        eff = (speedup / num_workers) * 100
        efficiencies.append(eff)
    bars = ax6.bar(labels, efficiencies, color=[colors[l] for l in labels],
                   edgecolor='white', linewidth=2, alpha=0.85)
    ax6.axhline(y=100, color='red', linestyle='--', linewidth=2, alpha=0.5)
    ax6.set_ylabel('Efficiency (%)', fontsize=10, fontweight='bold')
    ax6.set_title('Parallel Efficiency', fontsize=11, fontweight='bold')
    ax6.set_ylim(0, 120)
    for bar, val in zip(bars, efficiencies):
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{val:.1f}%', ha='center', fontweight='bold', fontsize=9)
    
    # 7-9. Trend lines
    epochs = data_dict['Sequential']['epoch'].values[:30]
    
    ax7 = fig.add_subplot(gs[2, 0])
    for label in labels:
        ax7.plot(epochs, data_dict[label]['epoch_time_s'].values[:30],
                linewidth=2, label=label, color=colors[label], alpha=0.8)
    ax7.set_xlabel('Epoch', fontsize=10, fontweight='bold')
    ax7.set_ylabel('Time (s)', fontsize=10, fontweight='bold')
    ax7.set_title('Epoch Time Trend', fontsize=11, fontweight='bold')
    ax7.legend(fontsize=9)
    ax7.grid(alpha=0.3)
    
    ax8 = fig.add_subplot(gs[2, 1])
    for label in labels:
        ax8.plot(epochs, data_dict[label]['samples_per_s'].values[:30],
                linewidth=2, label=label, color=colors[label], alpha=0.8)
    ax8.set_xlabel('Epoch', fontsize=10, fontweight='bold')
    ax8.set_ylabel('Throughput (samples/s)', fontsize=10, fontweight='bold')
    ax8.set_title('Throughput Trend', fontsize=11, fontweight='bold')
    ax8.legend(fontsize=9)
    ax8.grid(alpha=0.3)
    
    ax9 = fig.add_subplot(gs[2, 2])
    for label in labels:
        ax9.plot(epochs, data_dict[label]['cpu_util_pct'].values[:30],
                linewidth=2, label=label, color=colors[label], alpha=0.8)
    ax9.set_xlabel('Epoch', fontsize=10, fontweight='bold')
    ax9.set_ylabel('CPU %', fontsize=10, fontweight='bold')
    ax9.set_title('CPU Utilization Trend', fontsize=11, fontweight='bold')
    ax9.legend(fontsize=9)
    ax9.grid(alpha=0.3)
    
    # 10-12. Distribution histograms
    ax10 = fig.add_subplot(gs[3, 0])
    for label in labels:
        ax10.hist(data_dict[label]['epoch_time_s'].values, bins=15, 
                 alpha=0.6, label=label, color=colors[label], edgecolor='black')
    ax10.set_xlabel('Epoch Time (s)', fontsize=10, fontweight='bold')
    ax10.set_ylabel('Frequency', fontsize=10, fontweight='bold')
    ax10.set_title('Epoch Time Distribution', fontsize=11, fontweight='bold')
    ax10.legend(fontsize=9)
    ax10.grid(axis='y', alpha=0.3)
    
    ax11 = fig.add_subplot(gs[3, 1])
    for label in labels:
        ax11.hist(data_dict[label]['cpu_util_pct'].values, bins=15, 
                 alpha=0.6, label=label, color=colors[label], edgecolor='black')
    ax11.set_xlabel('CPU Utilization (%)', fontsize=10, fontweight='bold')
    ax11.set_ylabel('Frequency', fontsize=10, fontweight='bold')
    ax11.set_title('CPU Distribution', fontsize=11, fontweight='bold')
    ax11.legend(fontsize=9)
    ax11.grid(axis='y', alpha=0.3)
    
    ax12 = fig.add_subplot(gs[3, 2])
    for label in labels:
        ax12.hist(data_dict[label]['rss_kb'].values / 1024, bins=15, 
                 alpha=0.6, label=label, color=colors[label], edgecolor='black')
    ax12.set_xlabel('Memory (MB)', fontsize=10, fontweight='bold')
    ax12.set_ylabel('Frequency', fontsize=10, fontweight='bold')
    ax12.set_title('Memory Distribution', fontsize=11, fontweight='bold')
    ax12.legend(fontsize=9)
    ax12.grid(axis='y', alpha=0.3)
    
    fig.suptitle('Comprehensive Performance Dashboard', fontsize=18, fontweight='bold', y=0.995)
    plt.savefig(f'{output_dir}/09_comprehensive_dashboard.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 09_comprehensive_dashboard.png")

# ============================================================================
# PLOT 10: THROUGHPUT DISTRIBUTION
# ============================================================================

def plot_throughput_distribution(data_dict, output_dir):
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
    colors = ModernPalette.get_worker_colors()
    labels = list(data_dict.keys())
    
    # 1. Throughput Box Plot
    ax1 = fig.add_subplot(gs[0, 0])
    throughput_data = [data_dict[label]['samples_per_s'].values for label in labels]
    bp = ax1.boxplot(throughput_data, labels=labels, patch_artist=True)
    for patch, label in zip(bp['boxes'], labels):
        patch.set_facecolor(colors[label])
        patch.set_alpha(0.7)
    ax1.set_ylabel('Throughput (samples/s)', fontsize=11, fontweight='bold')
    ax1.set_title('Throughput Distribution', fontsize=13, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    
    # 2. Throughput Histogram
    ax2 = fig.add_subplot(gs[0, 1])
    for label in labels:
        ax2.hist(data_dict[label]['samples_per_s'].values, bins=20, 
                alpha=0.6, label=label, color=colors[label], edgecolor='black')
    ax2.set_xlabel('Throughput (samples/s)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Frequency', fontsize=11, fontweight='bold')
    ax2.set_title('Throughput Distribution Histogram', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(axis='y', alpha=0.3)
    
    # 3. Throughput Statistics
    ax3 = fig.add_subplot(gs[1, 0])
    throughput_means = [data_dict[label]['samples_per_s'].mean() for label in labels]
    throughput_stds = [data_dict[label]['samples_per_s'].std() for label in labels]
    throughput_mins = [data_dict[label]['samples_per_s'].min() for label in labels]
    throughput_maxs = [data_dict[label]['samples_per_s'].max() for label in labels]
    
    x_pos = np.arange(len(labels))
    width = 0.2
    ax3.bar(x_pos - 1.5*width, throughput_mins, width, label='Min', alpha=0.8, color='#90EE90')
    ax3.bar(x_pos - 0.5*width, throughput_means, width, label='Mean', alpha=0.8, color='#FFD700')
    ax3.bar(x_pos + 0.5*width, throughput_maxs, width, label='Max', alpha=0.8, color='#FF6B6B')
    ax3.bar(x_pos + 1.5*width, throughput_stds, width, label='Std Dev', alpha=0.8, color='#87CEEB')
    ax3.set_ylabel('Throughput (samples/s)', fontsize=11, fontweight='bold')
    ax3.set_title('Throughput Statistics', fontsize=13, fontweight='bold')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(labels)
    ax3.legend(fontsize=10)
    ax3.grid(axis='y', alpha=0.3)
    
    # 4. Throughput Violin Plot
    ax4 = fig.add_subplot(gs[1, 1])
    parts = ax4.violinplot(throughput_data, positions=range(len(labels)), 
                           showmeans=True, showmedians=True)
    ax4.set_xticks(range(len(labels)))
    ax4.set_xticklabels(labels)
    ax4.set_ylabel('Throughput (samples/s)', fontsize=11, fontweight='bold')
    ax4.set_title('Throughput Distribution (Violin Plot)', fontsize=13, fontweight='bold')
    ax4.grid(axis='y', alpha=0.3)
    
    fig.suptitle('Throughput Distribution Analysis', fontsize=16, fontweight='bold')
    plt.savefig(f'{output_dir}/10_throughput_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 10_throughput_distribution.png")

# ============================================================================
# PLOT 11: SYSTEM METRICS CORRELATION
# ============================================================================

def plot_system_metrics_correlation(data_dict, output_dir):
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
    colors = ModernPalette.get_worker_colors()
    labels = list(data_dict.keys())
    
    for idx, label in enumerate(labels):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        
        df = data_dict[label]
        
        # Select key metrics for correlation
        metrics = ['epoch_time_s', 'samples_per_s', 'cpu_util_pct', 'rss_kb']
        corr_data = df[metrics].copy()
        corr_data['rss_kb'] = corr_data['rss_kb'] / 1024  # Convert to MB
        corr_data.columns = ['Epoch Time', 'Throughput', 'CPU %', 'Memory (MB)']
        
        corr_matrix = corr_data.corr()
        
        im = ax.imshow(corr_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
        
        ax.set_xticks(np.arange(len(corr_matrix.columns)))
        ax.set_yticks(np.arange(len(corr_matrix.columns)))
        ax.set_xticklabels(corr_matrix.columns, rotation=45, ha='right', fontsize=10)
        ax.set_yticklabels(corr_matrix.columns, fontsize=10)
        
        # Add correlation values
        for i in range(len(corr_matrix)):
            for j in range(len(corr_matrix)):
                text = ax.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                             ha="center", va="center", color="black", fontweight='bold', fontsize=10)
        
        ax.set_title(f'Correlation Matrix - {label}', fontsize=13, fontweight='bold')
        plt.colorbar(im, ax=ax, label='Correlation')
    
    fig.suptitle('System Metrics Correlation Analysis', fontsize=16, fontweight='bold')
    plt.savefig(f'{output_dir}/11_system_metrics_correlation.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 11_system_metrics_correlation.png")

# ============================================================================
# MAIN
# ============================================================================

def main():
    setup_modern_style()
    
    seq_csv = '/home/maw/Desktop/dev_3/data/seq_metrics.csv'
    par_2w_csv = '/home/maw/Desktop/dev_3/data/par_2w_metrics.csv'
    par_3w_csv = '/home/maw/Desktop/dev_3/data/par_3w_metrics.csv'
    par_4w_csv = '/home/maw/Desktop/dev_3/data/par_4w_metrics.csv'
    
    output_dir = '/home/maw/Desktop/dev_3/powerpoint_plots'
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading metrics...")
    data_dict = load_metrics(seq_csv, par_2w_csv, par_3w_csv, par_4w_csv)
    
    print("\nGenerating plots...")
    plot_epoch_time_comparison(data_dict, output_dir)
    plot_throughput_trend(data_dict, output_dir)
    plot_speedup_efficiency(data_dict, output_dir)
    plot_cpu_utilization_analysis(data_dict, output_dir)
    plot_memory_usage_analysis(data_dict, output_dir)
    plot_gradient_analysis(data_dict, output_dir)
    plot_scalability_curve(data_dict, output_dir)
    plot_worker_load_distribution(data_dict, output_dir)
    plot_comprehensive_dashboard(data_dict, output_dir)
    plot_throughput_distribution(data_dict, output_dir)
    plot_system_metrics_correlation(data_dict, output_dir)
    
    print(f"\n✓ All plots saved to: {output_dir}")
    print("\nGenerated plots:")
    print("  01_epoch_time_comparison.png - Epoch time comparison with speedup")
    print("  02_throughput_trend.png - Throughput trends across epochs")
    print("  03_speedup_efficiency.png - Speedup and efficiency analysis")
    print("  04_cpu_utilization_analysis.png - CPU utilization heatmap, distribution, trends")
    print("  05_memory_usage_analysis.png - Memory usage trends, distribution, min/max/mean")
    print("  06_gradient_analysis.png - Gradient norms and weight analysis")
    print("  07_scalability_curve.png - Ideal vs actual scalability")
    print("  08_worker_load_distribution.png - Worker load balance analysis")
    print("  09_comprehensive_dashboard.png - All-in-one performance dashboard")
    print("  10_throughput_distribution.png - Throughput distribution analysis")
    print("  11_system_metrics_correlation.png - Correlation between system metrics")

if __name__ == '__main__':
    main()
