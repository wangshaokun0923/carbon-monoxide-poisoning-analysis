# M-prior: Cross-hospital Domain-aware Probability Fusion Framework

Reference implementation of the cross-hospital prior-guided, domain-aware
probability-fusion framework for delayed neuropsychological sequelae (DNS) risk
prediction after acute carbon monoxide poisoning, as described in the
accompanying manuscript.

![Framework overview](assets/framework_overview.png)

## Algorithm

The framework combines two prediction paths.

**Local path.** A hospital-specific model is trained on the full target-site
structured feature set augmented with BGE-base-zh-v1.5 text embeddings (PCA,
64 dimensions), producing *p*<sub>Local</sub>.

**Teacher path.** A cross-hospital prior model is trained on pooled source-site
data in the 13-feature shared structured space (also augmented with text
embeddings), producing *p*<sub>Teacher</sub>.

**Fusion (main analysis — domain-aware adaptive).**

```
p_final = (1 − λ) · p_Local + λ · p_Teacher
```

λ is estimated from the squared maximum mean discrepancy (MMD²) between the
target-site and source-site feature distributions: larger domain shift yields a
smaller λ, down-weighting the Teacher prior. Grid-search and calibration
variants are available as optional branches (see `configs/default.yaml`).

## Requirements

- Python 3.10; dependencies in `requirements.txt`.
- Text encoder `BAAI/bge-base-zh-v1.5` is downloaded automatically by
  `sentence-transformers` on first use.

## Quick verification

```bash
pip install -r requirements.txt
python examples/smoke_test.py
```

## Running on de-identified data

Set the CSV file names in `configs/default.yaml`, then:

```bash
python scripts/run_prediction.py \
    --config configs/default.yaml \
    --hospital A \
    --output output/site_A
```

`--hospital` accepts `A`, `B`, or `C` as defined in the configuration.

## License

MIT (see `LICENSE`).
