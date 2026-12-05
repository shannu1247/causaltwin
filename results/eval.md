# Evaluation over 5 simulated plants

True risk now (no action): 69% in the next 60 min.

| Metric | CausalTwin | Normal ML baseline |
|---|---|---|
| Causal graph F1 vs truth | 0.94 (P 1.00, R 0.89) | n/a (no graph) |
| Decoy (bearing temp / coolant) correctly rejected | 100% | - |
| What-if risk error (MAE, pts) | 2.6 | 21.2 |
| Intervention effect error (MAE, pts) | 1.4 | 21.6 |
| True value inside 90% interval | 87% | no interval |
| Recommended fix: TRUE risk after (target 20%) | 20.0% | 52.5% |
| Fix really works (true risk <= 22.5%) | 80% | 20% |
