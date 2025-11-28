# Fashion MNIST Parallel Training Benchmark

A comprehensive parallel computing project that implements and analyzes multi-threaded training of a softmax regression classifier on the Fashion MNIST dataset using C++ and Python.

## 🎯 Project Overview

This project demonstrates the implementation and performance analysis of parallel computing techniques for machine learning training. It compares sequential vs parallel execution with 2, 3, and 4 worker threads, providing detailed performance metrics and visualizations.

### Key Features

- **High-performance C++ Implementation**: Optimized softmax regression with threading support
- **Comprehensive Instrumentation**: CPU, memory, and gradient tracking per epoch
- **Multi-worker Analysis**: Parallel execution with 2, 3, and 4 workers
- **Advanced Analytics**: Python-based analysis with statistical comparisons
- **Publication-Ready Visualizations**: 15+ professional plots for performance analysis
- **Scalability Assessment**: Amdahl's law analysis and efficiency metrics

## 📊 Performance Highlights

- **Speedup Analysis**: Real-time speedup calculation vs sequential baseline
- **Efficiency Metrics**: Parallel efficiency and Amdahl's law estimation
- **Resource Monitoring**: CPU utilization, memory usage, and worker load balancing
- **Gradient Tracking**: L2 norm monitoring for convergence analysis

## 🏗️ Project Structure

```
fashion-mnist-parallel-benchmark/
├── README.md                              # This file
├── .gitignore                             # Git ignore rules
├── bashs.sh                              # Main execution pipeline
├── fashion_mnist_instrumented.cpp        # C++ training implementation (1400+ lines)
├── compare_parallel_sequential.py        # Advanced analysis script (900+ lines)
├── powerpoint_plots.py                   # Visualization suite (800+ lines)
├── data/                                 # Training data & metrics
│   ├── par_2w_metrics.csv               # 2-worker parallel metrics
│   ├── par_3w_metrics.csv               # 3-worker parallel metrics
│   ├── par_4w_metrics.csv               # 4-worker parallel metrics
│   ├── seq_metrics.csv                  # Sequential baseline metrics
│   ├── train/train.csv                  # Training dataset (60,000 samples)
│   └── test/test.csv                    # Test dataset (10,000 samples)
├── powerpoint_plots/                     # Generated visualizations (15 plots)
│   ├── 01_epoch_time_comparison.png
│   ├── 02_throughput_trend.png
│   ├── 03_speedup_factor.png
│   ├── 04_real_efficiency.png
│   ├── 05_memory_usage_analysis.png
│   ├── 06_cpu_utilization_analysis.png
│   ├── 07_scalability_curve.png
│   ├── 08_worker_load_distribution.png
│   ├── 09_comprehensive_dashboard.png
│   ├── 10_throughput_distribution.png
│   └── 11_system_metrics_correlation.png
└── results/                              # Runtime-generated analysis reports
```

## 🚀 Getting Started

### Prerequisites

- **C++ Compiler**: g++ with C++17 support
- **Python 3.7+**: With required libraries
- **System**: Linux (tested on Ubuntu/Debian)

### Required Python Libraries

```bash
pip install numpy pandas matplotlib seaborn scipy
```

### Compilation

```bash
g++ -O3 -std=c++17 -pthread fashion_mnist_instrumented.cpp -o fashion_mnist_instrumented -lm
```

### Running the Complete Pipeline

```bash
chmod +x bashs.sh
./bashs.sh
```

This will:
1. Train sequential baseline (50 epochs)
2. Train parallel versions with 2, 3, and 4 workers
3. Generate comprehensive analysis reports
4. Create 15+ visualization plots

## 📈 Analysis Features

### Performance Metrics Tracked

- **Timing**: Epoch time, CPU user/system time
- **Throughput**: Samples per second
- **Resources**: CPU utilization %, RSS memory (KB)
- **Gradients**: Weight and bias gradient L2 norms
- **Worker Stats**: Per-worker execution time, load balance
- **Core Distribution**: CPU core usage histogram

### Generated Visualizations

1. **Epoch Time Comparison**: Bar chart with speedup annotations
2. **Throughput Trend**: Line plots across epochs
3. **Speedup Factor**: Actual vs ideal speedup
4. **Real Efficiency**: Parallel efficiency percentages
5. **Memory Usage Analysis**: Multi-panel memory metrics
6. **CPU Utilization**: Heatmap, distribution, trends
7. **Gradient Analysis**: Weight/bias gradient tracking
8. **Scalability Curve**: Ideal vs actual performance
9. **Worker Load Distribution**: Load balancing analysis
10. **Comprehensive Dashboard**: All-in-one view
11. **Throughput Distribution**: Statistical distributions
12. **System Metrics Correlation**: Correlation matrices

### Analysis Scripts

**compare_parallel_sequential.py**: Advanced comparison with:
- Statistical tests (Wilcoxon, paired t-test)
- Bottleneck detection
- Resource utilization analysis
- Energy efficiency estimation
- PDF report generation

**powerpoint_plots.py**: Publication-ready visualizations with:
- Modern color palettes
- High-resolution output (300 DPI)
- Multiple plot types (line, bar, heatmap, violin, box)
- Comprehensive dashboard views

## 🔬 Technical Implementation

### C++ Features

- **Sparse-Aware Operations**: Optimized for Fashion MNIST sparsity
- **Thread Pinning**: CPU core affinity for consistent performance
- **Aligned Memory**: 64-byte alignment for cache optimization
- **Per-Core Telemetry**: sched_getcpu() tracking
- **Gradient Accumulation**: Cache-friendly memory access patterns

### Parallel Strategy

- **Shard-Based Distribution**: Even data splitting across workers
- **Local Gradient Computation**: Reduced synchronization overhead
- **Reduce Phase**: Efficient gradient aggregation
- **Parameter Update**: Single-threaded for consistency

### Metrics Collection

- **rusage**: CPU time tracking (user + system)
- **/proc/self/statm**: Memory usage (RSS)
- **High-Resolution Clock**: Nanosecond precision timing
- **Per-Epoch CSV**: Structured metrics output

## 📊 Sample Results

Typical performance on 4-core system:

| Configuration | Avg Epoch Time | Speedup | Efficiency |
|--------------|----------------|---------|------------|
| Sequential   | 2.50s          | 1.00x   | 100%       |
| 2 Workers    | 1.35s          | 1.85x   | 92.5%      |
| 3 Workers    | 1.05s          | 2.38x   | 79.3%      |
| 4 Workers    | 0.95s          | 2.63x   | 65.8%      |

## 🎓 Use Cases

- **Educational**: Teaching parallel computing concepts
- **Benchmarking**: System performance evaluation
- **Research**: Scalability analysis and optimization
- **Development**: Testing parallel algorithms

## 📝 Dataset

**Fashion MNIST** by Zalando Research:
- 60,000 training samples
- 10,000 test samples
- 28×28 grayscale images (784 features)
- 10 classes (clothing items)

## 🛠️ Customization

### Adjusting Parameters

Edit `bashs.sh` to modify:
- Number of epochs: `EPOCHS=50`
- Batch size: `BATCH=64`
- Learning rate: `LR=0.2`
- Worker counts: `WORKERS_LIST=(2 3 4)`
- CPU pinning: `PIN=1` (0 to disable)

### Running Individual Components

```bash
# Sequential training only
./fashion_mnist_instrumented data/train/train.csv data/test/test.csv 50 64 0.2 sequential 1 0 0 data/seq_metrics.csv

# Parallel training (4 workers)
./fashion_mnist_instrumented data/train/train.csv data/test/test.csv 50 64 0.2 threaded 4 1 0 data/par_4w_metrics.csv data/seq_metrics.csv

# Generate visualizations
python3 powerpoint_plots.py
```

## 📄 License

This project is provided for educational and research purposes.

## 👤 Author

**Mohammed Abdulwahab**
- GitHub: [@MohammedAbdulwahab3](https://github.com/MohammedAbdulwahab3)

## 🙏 Acknowledgments

- Fashion MNIST dataset by Zalando Research
- Parallel computing concepts from HPC literature
- Visualization inspired by modern data science practices

## 📚 References

- Fashion MNIST: https://github.com/zalandoresearch/fashion-mnist
- Amdahl's Law: https://en.wikipedia.org/wiki/Amdahl%27s_law
- Thread Affinity: https://man7.org/linux/man-pages/man3/pthread_setaffinity_np.3.html

---

**⭐ If you find this project useful, please consider giving it a star!**
