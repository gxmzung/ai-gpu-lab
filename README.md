# AI GPU Optimization Lab

**Version:** v0.1.0  
**Author:** Youngjoon Lee  
**Date:** December 19, 2026  
**Category:** AI Engineering / GPU Performance Engineering

## 1. Overview

An experimental research project investigating GPU computing performance, numerical precision, memory allocation, and measurement repeatability using PyTorch and NVIDIA CUDA.

## 2. Research Objectives

- Compare CPU and GPU matrix multiplication performance.
- Evaluate FP32, FP16, and BF16 computational performance.
- Analyze performance scalability across matrix dimensions.
- Measure GPU tensor memory allocation.
- Improve benchmark measurement repeatability.
- Establish a baseline for future AI inference optimization.

## 3. Experimental Environment

| Component | Specification |
|---|---|
| CPU | AMD Ryzen 5 5600 |
| GPU | NVIDIA GeForce RTX 4060 |
| VRAM | 8 GiB |
| RAM | 16 GB |
| Operating System | Windows 11 / WSL2 |
| Linux | Ubuntu 24.04 |
| Python | 3.12.3 |
| PyTorch | 2.11.0+cu128 |
| CUDA Runtime | 12.8 |

## 4. Experimental Results

| Metric | Result |
|---|---|
| Initial CPU-to-GPU speedup | 19.22x |
| FP16 speedup at matrix size 4096 | 3.77x |
| FP16 tensor memory reduction | 50% |
| FP16 relative numerical error at size 4096 | 0.0360% |
| Large-matrix repeatability acceptance | 6/6 conditions |

## 5. Performance Visualization

### Computational Performance

![Latency](results/figures/01_latency.png)

### Measurement Repeatability

![Repeatability](results/figures/02_reproducibility.png)

### GPU Memory Allocation

![Memory](results/figures/03_memory.png)

### Computational Throughput

![Throughput](results/figures/04_throughput.png)

## 6. Experimental Limitations

- Small-matrix benchmarks exhibit substantial measurement variability.
- Initial and improved benchmarks use different timing methodologies.
- GPU temperature and clock frequency were not continuously monitored.
- Matrix multiplication performance does not directly represent end-to-end AI inference performance.
- The numerical error reference is FP32 rather than an independently validated high-precision reference.
- PyTorch allocator statistics do not represent total GPU memory consumption.

## 7. Execution

Install the required PyTorch CUDA build and Python dependencies in an isolated Python environment.

Run the benchmark scripts:

`env -u PYTHONPATH python benchmark_precision.py`

`env -u PYTHONPATH python benchmark_scalability.py`

`env -u PYTHONPATH python benchmark_memory.py`

`env -u PYTHONPATH python benchmark_stable.py`

`env -u PYTHONPATH python visualize_results.py`

The visualization script requires the archived memory benchmark data under the results directory.

## 8. Future Work

- AI model inference benchmarking
- FP16 and INT8 model optimization
- ONNX and TensorRT deployment
- Real-time video processing
- Vision-language model inference
- Model fine-tuning
- Edge AI deployment

## 9. Project Status

Version v0.1.0 establishes a preliminary GPU performance baseline. Large-matrix measurements satisfy the project's provisional repeatability threshold, while small-matrix measurements require further investigation.

This is an independent experimental learning project, not a novel GPU optimization algorithm.
