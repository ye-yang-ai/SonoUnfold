# SonoUnfold

Open-source benchmark and evaluation toolkit for non-cardiac ultrasound video visual question answering.

[🏠 GitHub](https://github.com/ye-yang-ai/SonoUnfold) · [🤗 Hugging Face](https://huggingface.co/datasets/YoungYee04/SonoUnfold)

## 🔔 News

- **[2026-12-22]** SonoUnfold has been open-sourced. The repository includes the benchmark configuration, evaluation toolkit, dataset-processing utilities, model-provider adapters, and automated tests.
- **[2026-12-22]** The SonoUnfold dataset is now available on Hugging Face. The project paper link will be added after publication.

## Scope

SonoUnfold provides reusable Python modules, dataset-processing utilities, evaluation logic, model-provider adapters, benchmark configuration schemas, and tests. Datasets, model weights, generated outputs, experiment logs, paper materials, and private evaluation records are kept outside this repository.

## Installation

Requires Python 3.10 or newer.

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Testing

```bash
python -m pytest -q
```

## Repository layout

- `src/usvqa/` contains the reusable package.
- `scripts/` contains dataset and evaluation utilities.
- `configs/` contains public schemas and benchmark configuration.
- `tests/` contains automated tests.

Runtime data and model locations should be supplied through local configuration or environment variables. No dataset, checkpoint, generated result, or secret is included in this repository.

## License

MIT License. See `LICENSE`.
