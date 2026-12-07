| EXP-S5-03 | 5.5 | iforest vs amount baseline | default 100/256 | P@50 0.1293 | -0.0337 | 1 | below amount |
| EXP-S5-03 | 5.5 | mahalanobis vs amount baseline | ridge 1e-3 | P@50 0.1314 | -0.0316 | 1 | below amount; ties iforest |
| EXP-S5-03 | 5.5 | pca5 vs amount baseline | with / without log_amt | P@50 0.0590 / 0.0867 | -0.1040 / -0.0763 | 1 | dropped |
| EXP-S5-04 | 5.6 | iforest 200/1024 seed spread | seeds 42/43/44 | P@50 0.1499 / 0.1459 / 0.1487 | -0.0131 / -0.0171 / -0.0143 vs amount | 3 | spread 0.004; below amount |
| EXP-S5-04 | 5.6 | iforest 400/4096 seed spread | seeds 42/43/44 | P@50 0.1588 / 0.1659 / 0.1788 | -0.0042 / +0.0029 / +0.0158 vs amount | 3 | mean 0.1678, range 0.0200; not separated from amount |
| EXP-S5-05 | 5.8 | mahalanobis ridge grid | ridge 0.01 to 1.0 | P@50 0.1378 to 0.1551 | -0.0079 vs amount at ridge 1.0 | 1 | monotone, at edge: extend |
| EXP-S5-05 | 5.8 | iforest grid extended | 400 trees, max_samples 4096 | P@50 0.1588 | -0.0042 vs amount | 1 | edge; gain +0.009 over 200/1024, within CI |
| EXP-S5-05 | 5.8 | mahalanobis ridge 1 to 100 | ridge 100 | P@50 0.1607 | -0.0023 vs amount | 1 | plateau; stop |
