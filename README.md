<table>
<tr>
<td width="118" align="center" valign="middle">
  <img src="assets/logo.png" alt="SonoUnfold logo" width="96">
</td>
<td valign="middle">
  <h1>SonoUnfold: Benchmarking Ultrasound Video Understanding as Evidence Unfolds</h1>
  <p>Evidence-grounded evaluation of ultrasound video understanding as scan evidence unfolds.</p>
</td>
</tr>
</table>

**Ye Yang**, **Jiansong Zhang**, **Shubing Huang**, **Shaozheng He**, and **Linlin Shen**  
¹ Shenzhen University (szu.edu.cn), CN  
² Fujian Medical University (fjmu.edu.cn), CN

<p>
  <a href="https://github.com/ye-yang-ai/SonoUnfold"><img src="https://img.shields.io/badge/Project-SonoUnfold-2563EB?style=flat-square" alt="Project SonoUnfold"></a>
  <a href="https://github.com/ye-yang-ai/SonoUnfold"><img src="https://img.shields.io/badge/Benchmark-Ultrasound%20Video%20VQA-DC2626?style=flat-square" alt="Ultrasound video VQA benchmark"></a>
  <a href="https://huggingface.co/datasets/YoungYee04/SonoUnfold"><img src="https://img.shields.io/badge/Data-Hugging%20Face-F59E0B?style=flat-square" alt="Hugging Face dataset"></a>
  <img src="https://img.shields.io/badge/License-MIT-16A34A?style=flat-square" alt="MIT License">
</p>

[GitHub](https://github.com/ye-yang-ai/SonoUnfold) · [Hugging Face Dataset](https://huggingface.co/datasets/YoungYee04/SonoUnfold)

## 🔍 Overview

**SonoUnfold** is an evidence-grounded benchmark for evaluating ultrasound video understanding. It covers retrospective recognition, online evidence use, fine-grained triggering, and short-horizon anticipation across non-cardiac ultrasound domains.

SonoUnfold is built from seven public datasets spanning five non-cardiac ultrasound domains. The benchmark contains **27,919 QA nodes across 2,041 videos**, with controlled observation boundaries for each evaluation protocol.

<p align="center">
  <img src="assets/figures/figure1.png" alt="SonoUnfold benchmark overview" width="100%">
</p>

The benchmark separates four capabilities:

- **P1 · Offline Full-Video Assessment** evaluates questions from a completed scan.
- **P2 · Coarse-Grained Online Assessment** evaluates fixed causal histories at predefined checkpoints.
- **P3 · Fine-Grained Online Triggering** asks when sufficient evidence first appears and then evaluates downstream questions from the triggered prefix.
- **P★ · Short-Horizon World Modeling** evaluates whether, when, and what predictions from a fixed visible history with future frames withheld.

## 🧩 Benchmark Construction

SonoUnfold organizes source media and annotations into temporal, spatial, and semantic evidence registries. These registries support protocol-specific question construction, review, frozen splits, and evaluation under explicit observation boundaries.

<p align="center">
  <img src="assets/figures/figure2.png" alt="SonoUnfold benchmark construction" width="100%">
</p>

## 🎯 Evaluation Protocols

The protocol-to-capability map shows how each task exposes a different level of evidence access and prediction horizon.

<p align="center">
  <img src="assets/figures/figure3.png" alt="SonoUnfold protocol-to-capability map" width="72%">
</p>

## 🗂️ Repository Layout

- `src/usvqa/` contains reusable benchmark and evaluation modules.
- `scripts/` contains dataset-processing and evaluation utilities.
- `configs/` contains public schemas and benchmark configuration.
- `tests/` contains automated tests.
- `data/` contains repository-level data interfaces and metadata.
- `checkpoints/` and `outputs/` provide local locations for user-managed model files and generated results.
- `assets/figures/` contains the public README and paper figures.

Datasets, model weights, generated outputs, experiment logs, and private evaluation records are not bundled with the repository. Their locations should be managed locally according to the relevant dataset and model licenses.

## 📦 Data and Release

The dataset release is available through the [SonoUnfold Hugging Face dataset](https://huggingface.co/datasets/YoungYee04/SonoUnfold). The repository provides the public code, configuration schemas, processing utilities, and evaluation toolkit needed to organize and inspect benchmark experiments.

## 🌐 Project Page

For additional information, please visit:

[SonoUnfold Project Page](https://ye-yang-ai.github.io/SonoUnfold-website/)

## 📄 License

This project is released under the MIT License. See [LICENSE](LICENSE).

## 📚 Citation

If you find SonoUnfold useful in your research, please cite:

```bibtex
@misc{yang2026sonounfold,
  title        = {SonoUnfold: Benchmarking Ultrasound Video Understanding as Evidence Unfolds},
  author       = {Yang, Ye and Zhang, Jiansong and Huang, Shubing and He, Shaozheng and Shen, Linlin},
  year         = {2026},
  note         = {Manuscript under review}
}
```

## ✉️ Contact

- **Linlin Shen:** [llshen@szu.edu.cn](mailto:llshen@szu.edu.cn)
- **Ye Yang:** [2600671012@mails.szu.edu.cn](mailto:2600671012@mails.szu.edu.cn)
