# Evaluation over 10 simulated plants

True risk now (no action): 69% in the next 60 min.

| Metric | CausalTwin | Normal ML baseline |
|---|---|---|
| Causal graph F1 vs truth | 0.92 (P 0.97, R 0.87) | n/a (no graph) |
| Decoy (bearing temp / coolant) correctly rejected | 100% | - |
| What-if risk error (MAE, pts) | 3.1 | 23.9 |
| Intervention effect error (MAE, pts) | 1.8 | 21.4 |
| True value inside 90% interval | 83% | no interval |
| Recommended fix: TRUE risk after (target 20%) | 21.4% | 60.2% |
| Fix really works (true risk <= 22.5%) | 60% | 10% |
