| Model | Runtime | Test acc | Δ acc (pp) | Non-zero params | File | File, zlib | Latency b=1 p50 | Latency b=1 p95 | Throughput b=256 |
|---|---|---|---|---|---|---|---|---|---|
| baseline | PyTorch | 92.46% | -0.00 | 997,434 | 3,899 KB | 3,624 KB | 1.263 ms | 3.106 ms | 2,464 img/s |
| pruned, global unstructured 95% | PyTorch | 92.31% | -0.15 | 50,231 | 3,899 KB | 455 KB | 1.306 ms | 2.050 ms | 2,531 img/s |
| pruned, structured 50% filters (16-32-64) | PyTorch | 92.43% | -0.03 | 476,474 | 1,864 KB | 1,736 KB | 0.665 ms | 0.846 ms | 5,663 img/s |
| distilled student | PyTorch | 90.83% | -1.63 | 105,866 | 416 KB | 386 KB | 0.498 ms | 0.623 ms | 6,733 img/s |
| baseline + dynamic int8 | PyTorch | 92.50% | +0.04 | 997,434 | 1,250 KB | 959 KB | 1.529 ms | 2.080 ms | 2,399 img/s |
| baseline + static int8 | PyTorch | 92.61% | +0.15 | 997,434 | 991 KB | 876 KB | 1.266 ms | 1.692 ms | 5,843 img/s |
| pruned, global unstructured 95% + static int8 | PyTorch | 92.26% | -0.20 | 50,231 | 991 KB | 107 KB | 1.488 ms | 1.814 ms | 6,753 img/s |
| pruned, structured 50% filters (16-32-64) + static int8 | PyTorch | 92.48% | +0.02 | 476,474 | 480 KB | 430 KB | 1.407 ms | 1.605 ms | 9,803 img/s |
| distilled + dynamic int8 | PyTorch | 90.74% | -1.72 | 105,866 | 122 KB | 92 KB | 0.945 ms | 1.965 ms | 6,459 img/s |
| distilled + static int8 | PyTorch | 90.88% | -1.58 | 105,866 | 114 KB | 97 KB | 0.967 ms | 1.488 ms | 11,658 img/s |
| baseline, ONNX fp32 | ONNX Runtime | 92.46% | -0.00 | 997,434 | 3,898 KB | - | 0.248 ms | 1.417 ms | 6,795 img/s |
| baseline, ONNX int8 (ORT static, QDQ) | ONNX Runtime | 91.32% | -1.14 | 997,434 | 988 KB | - | 0.196 ms | 0.345 ms | 10,124 img/s |
| baseline, ONNX int8 (ORT static, QDQ, reduce_range) | ONNX Runtime | 92.43% | -0.03 | 997,434 | 988 KB | - | 0.268 ms | 0.320 ms | 8,165 img/s |
| distilled student, ONNX fp32 | ONNX Runtime | 90.83% | -1.63 | 105,866 | 415 KB | - | 0.076 ms | 0.110 ms | 34,965 img/s |
| distilled student, ONNX int8 (ORT static, QDQ) | ONNX Runtime | 89.74% | -2.72 | 105,866 | 112 KB | - | 0.154 ms | 0.190 ms | 16,659 img/s |
| distilled student, ONNX int8 (ORT static, QDQ, reduce_range) | ONNX Runtime | 90.77% | -1.69 | 105,866 | 112 KB | - | 0.144 ms | 0.173 ms | 18,694 img/s |
