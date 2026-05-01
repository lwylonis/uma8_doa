# UMA-8 DOA Benchmark

Minimal repo for the UMA-8 direction-of-arrival benchmark.

## Files

- `doa_2d_core.py`: shared geometry, estimators, and audio helpers
- `collect_doa_2d_experiment.py`: records labeled angle sweeps
- `analyze_doa_2d_experiments.py`: computes benchmark metrics and plots
- `analyze_doa_2d_postfilters.py`: evaluates static-scene offline post-filters
- `test_uma8_mics.py`: quick hardware sanity check

## Notes

- Generated analysis output is written to `doa_2d_analysis/` and ignored.
- The repo keeps source only, not captured datasets, reports, or temporary build files.
