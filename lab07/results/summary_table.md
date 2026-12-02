| Model | Test acc | **Data**: samples seen | **Data**: also needs | **Model**: non-zero params | **Model**: dense file | **Model**: best file | **Compute**: MACs/img (dense) | **Compute**: MACs/img (non-zero) | **Compute**: latency b=1 p50 | **Compute**: throughput b=256 | **Energy**: training (cumulative) | **Energy**: inference / 1000 img |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline BigCNN (teacher) | 92.46% | 550k | - | 997,434 | 3,899 KB | 3,624 KB | 8.36 M | 8.36 M | 1.759 ms | 1,680 img/s | 7.5 kJ (16.0 min) | 4.58 J |
| Global unstructured 95% sparse | 92.31% | 715k | trained baseline | 50,231 | 3,899 KB | 302 KB | 8.36 M | 1.42 M | 1.781 ms | 1,726 img/s | 9.2 kJ (19.7 min) | 4.65 J |
| Structured, 50% filters removed (16-32-64) | 92.43% | 715k | trained baseline | 476,474 | 1,864 KB | 1,736 KB | 2.37 M | 2.37 M | 1.224 ms | 3,902 img/s | 8.5 kJ (18.3 min) | 2.03 J |
| Student, plain CE | 91.02% | 550k | - | 105,866 | 416 KB | 416 KB | 1.12 M | 1.12 M | 1.189 ms | 4,484 img/s | 2.3 kJ (4.8 min) | 1.78 J |
| Student, distilled (T=4, a=0.5) | 90.81% | 550k | trained teacher + 550,000 teacher passes | 105,866 | 416 KB | 416 KB | 1.12 M | 1.12 M | 1.189 ms | 4,484 img/s | 12.3 kJ (26.3 min) | 1.78 J |
