**Deployment pick (mobile): `structured_onnx_int8`** — macro-F1 0.8885 (+0.0000 vs best), size 4.17 MB (4.0x smaller than baseline), p50 0.367 ms (4.1x faster than baseline), RSS 455 MB.

Rule: smallest & fastest variant whose macro-F1 stays within 0.02 of the best (0.8885).  This variant is also the quality-max — it Pareto-dominates the others.