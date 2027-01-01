# DrugGen-SAC

### Reinforcement Learning-Based Molecular Generation for Drug Discovery

## Overview

DrugGen-SAC is a thesis research project investigating the application of Soft Actor-Critic (SAC) reinforcement learning to target-conditioned de novo molecular design.

The primary objective of this research is to develop and evaluate a molecular generation framework that explores the trade-offs between predicted binding affinity, chemical diversity, novelty, molecular validity, and drug-likeness.

Building upon the DrugGen framework, this project investigates SAC as an alternative reinforcement learning approach to Proximal Policy Optimization (PPO) for molecular generation.

## Research Objectives

- Develop a discrete SAC framework for autoregressive molecular generation.
- Investigate actor–critic learning mechanisms and training stability.
- Evaluate the effects of reward formulation and hyperparameter selection.
- Compare SAC and PPO under controlled experimental conditions.
- Investigate the generalization of the trained model to additional protein targets.
- Identify potential molecular candidates through computational screening and structural analysis.

## Research Methodology

The research follows a multi-stage computational workflow:

1. **Baseline Evaluation:** Assessment of pretrained and reinforcement learning-based molecular generation models.
2. **SAC Development:** Implementation and progressive refinement of the SAC architecture for molecular generation.
3. **Reward Optimization:** Investigation of alternative reward formulations and molecular property trade-offs.
4. **Model Evaluation:** Hyperparameter sensitivity analysis, independent training runs, and critic ablation studies.
5. **Molecular Screening:** Large-scale molecular generation, chemical property evaluation, and ADMET prediction.
6. **Molecular Docking:** Structure-based evaluation and selection of promising molecular candidates.
7. **Molecular Dynamics:** Investigation of protein–ligand structural behavior and interactions over time.
8. **Generalization and Reliability:** Cross-target evaluation, data leakage assessment, and overfitting analysis.

## Protein Targets

Angiotensin-converting enzyme (ACE) was used as the primary target for model development and optimization. Cross-target generalization was subsequently investigated using three additional proteins.

| Target | UniProt ID |
|---|---|
| Angiotensin-converting enzyme (ACE) | P12821 |
| Fatty acid-binding protein 5 (FABP5) | Q01469 |
| Galactose mutarotase (GALM) | Q96C23 |
| Nicotinamide phosphoribosyltransferase (NAMPT) | P43490 |

## Molecular Evaluation

Generated molecules were evaluated using complementary computational criteria:

- Molecular validity and uniqueness
- Structural diversity and novelty
- Quantitative Estimate of Drug-likeness (QED)
- PLAPT-predicted binding affinity
- Physicochemical properties
- ADMET predictions
- Molecular docking scores
- Molecular dynamics and protein–ligand interaction analysis

## Technologies and Tools

- Python
- PyTorch
- Hugging Face Transformers
- RDKit
- PLAPT
- ADMET-AI
- AutoDock Vina and AutoDock4Zn
- AmberTools
- OpenMM
- Google Colab

## Repository

This repository contains the research notebooks and supporting Python scripts developed and used throughout the thesis.

The notebooks are organized thematically to reflect the progression of the research, from initial model evaluation and reinforcement learning development to molecular screening, structural analysis, and methodological validation.

Some experiments require external model checkpoints, datasets, computational resources, and simulation inputs that are not included in this repository.

## Research Context

This project was conducted as part of an academic thesis investigating reinforcement learning-based molecular generation for drug discovery.

The generated molecules and computational predictions are intended for research purposes and do not constitute experimentally validated drug candidates.

## Author

Zahra Rajabi
