# SonoUnfold

Open-source benchmark and evaluation toolkit for non-cardiac ultrasound video visual question answering.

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