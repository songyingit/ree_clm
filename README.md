# Novel Ligand Discovery for Rare Earth Element Separation Using Chemical Language Models

<p align="center">
  <img src="./figure/workflow.png" alt="Graphical Abstract"/>
</p>

<p align="center">
  <a href="./figures/SongYin_AICHE_2025_REE.pdf">Poster (Preliminary Results)</a> | <a href="">Paper</a> | <a href="">Data Repository</a> | <a href="">Code Repository</a>
</p>

## Table of Contents
- [Abstract](#abstract)
- [Dataset](#dataset)
- [Predictor Development](#predictor-development)
- [Interpretable Machine Learning](#interpretable-machine-learning)
- [Virtual Screening](#virtual-screening)
- [Generative Design](#generative-design)
- [Active Learning](#active-learning)
- [License](#license)

## Abstract

Rare earth elements (REEs) are critical for modern technologies but face significant separation challenges due to their similar chemical properties. Liquid-liquid extraction (LLE) remains the primary industrial method, yet suffers from weak ligand binding affinity and selectivity. Current machine learning approaches for LLE ligand discovery face three key bottlenecks: (1) limited and rarely public datasets, (2) poor generalization to novel ligands, and (3) lack of generative frameworks for de novo design.

This work combines state-of-the-art chemical language models (CLMs) with high-throughput experiments to design novel REE separation ligands. We leveraged pre-trained CLMs to predict ligand-REE binding affinity, screened large molecular libraries, generated novel ligands, and validated candidates through HTS. Through active learning cycles of prediction, validation, and refinement, we continuously improved model performance while discovering ligands with superior binding affinity and selectivity.

## Dataset

Compiled 2,425 experimental REE distribution coefficients (Log D) between REEs and 104 ligands from literature sources. Distribution coefficient is defined as Log D = log([REE]<sub>org</sub>/[REE]<sub>aq</sub>).

## Predictor Development

### Featurization
Three feature categories were used:
- **Ligand features:** MoLFormer embeddings (768), MolT5 embeddings (1024), ChemBERTa embeddings (1024), ECFP fingerprints (1024), RDKit descriptors (208)
- **REE features:** Atomic properties (14)
- **Experimental features:** pH, temperature, solvent properties (18)

**Sample Code:** [`featurization.py`](https://github.com/songyingit/ree_clm/blob/main/clm_predictor/featurization.py)

### Model Training
Employed 5-fold nested cross-validation for robust evaluation given limited data. Compared traditional ML models and MLP.

**Sample Code:** [`hypopt_nested_cv_ml_models.py`](https://github.com/songyingit/ree_clm/blob/main/clm_predictor/hypopt_nested_cv_ml_models.py), [`hypopt_nested_cv_mlp.py`](https://github.com/songyingit/ree_clm/blob/main/clm_predictor/hypopt_nested_cv_mlp.py)

### Performance and Benchmark

Overall, MoLFormer embeddings with XGBoost downstream model showed the best performance (R<sup>2</sup>). 

<p align="center">
  <img src="./figure/CLM_comparison.png" alt="Model Performance" width="600"/>
</p>

Our model achieves superior performance with simpler architecture and reduced training effort compared to recent literature models.

<p align="center">
  <img src="./figure/benchmark.png" alt="Model Benchmark" width="600"/>
</p>

## Interpretable Machine Learning

### SHAP Analysis
Identified key predictive features: solution pH, REE descriptors, and specific MoLFormer embedding dimensions showed highest SHAP values.

**Sample Code:** [`shap_analysis.py`](https://github.com/songyingit/ree_clm/blob/main/interpretable_ml/shap_analysis.py)

<p align="center">
  <img src="./figure/SHAP.png" alt="SHAP Analysis" width="600"/>
</p>

### Structure-Activity Relationship (SAR)
Correlated SHAP-identified critical MoLFormer dimensions with functional group counts to reveal encoded chemical features and structure-activity relationships.

**Sample Code:** [`sar_analysis.py`](https://github.com/songyingit/ree_clm/blob/main/interpretable_ml/sar_analysis.py)

<p align="center">
  <img src="./figure/SAR.png" alt="SAR Analysis" width="600"/>
</p>

## Virtual Screening

Trained 5 ensemble models using optimal hyperparameters from nested cross-validation. Screened large chemical libraries including UIUC HTSF, Enamine, and ZINC (cLogP > 5) databases for promising candidates.

**Sample Code:** [`train_ensemble_models.py`](https://github.com/songyingit/ree_clm/blob/main/virtual_screen/train_ensemble_models.py), [`virtual_screen.py`](https://github.com/songyingit/ree_clm/blob/main/virtual_screen/virtual_screen.py)

## Generative Design

Applied MolGen generative model to produce both training-similar ligands (exploitation) and novel structures beyond training chemical space (exploration), demonstrating effective sampling diversity.

**Sample Code:** [`molgen.py`](https://github.com/songyingit/ree_clm/blob/main/generative/molgen.py)

<p align="center">
  <img src="./figure/molgen.png" alt="Generative Design" width="600"/>
</p>

## Active Learning

Implemented iterative cycles where predicted candidates (selected by Acquisition Function, Upper Confidence Bound) undergo experimental validation, with results reincorporated into training data to continuously improve model accuracy and extrapolative capabilities.

<p align="center">
  <img src="./figure/active_learning.png" alt="Active Learning Workflow" width="600"/>
</p>

## License

**© 2025 Song Yin. All Rights Reserved.**

This code is made available for viewing purposes only. No permission is granted to use, copy, modify, or distribute this code for any purpose.