# Novel Ligand Discovery for Rare Earth Element Separation Using Chemical Language Model and High-Throughput Experiments (Ongoing)

<p align="center">
  <img src="./figure/workflow.png" alt="Graphical Abstract"/>
</p>

<p align="center">
  <a href="./figures/SongYin_AICHE_2025_REE.pdf">Poster (Preliminary Results)</a> | <a href="">Paper</a> | <a href="">Data Repository</a> | <a href="">Code Repository</a>
</p>

## Table of Contents
- [Abstract](#abstract)

## Abstract

Rare earth elements are critical for modern technologies but face significant challenges in mining and separation due to supply chain vulnerabilities and their similar chemical properties. Liquid-Liquid Extraction (LLE) remains the primary industrial method for REE recovery but suffers from relatively weak ligand binding affinity and selectivity for target REEs.

Current Machine Learning (ML) approaches face three critical bottlenecks:
(1) Data scarcity – datasets are limited in size and rarely publicly accessible.
(2) Poor Generalization – trained models struggle to predict for novel ligands.
(3) Lack of Generative Approaches – Rare frameworks for de novo design of ligand

In this work, we aim to leverage state-of-the-art AI and ML methods combined with high-throughput experimental techniques to design novel ligands for efficient REE separation. Summarizing data from previous literature, we first fine-tuned pre-trained CLMs to obtain a ligand-REE binding affinity predictor. We then applied this trained predictor to screen a large molecule set and identify novel ligands with potentially enhanced REE binding affinity. These candidate ligands underwent high-throughput experimental validation, significantly increasing available experimental data. This newly validated data was reincorporated into the training dataset, enhancing model accuracy and extrapolative capabilities through an active learning cycle. This iterative cycle of prediction, validation, and refinement continuously improved model performance, ultimately producing a robust REE-binding affinity predictor and facilitating the discovery of novel ligands with superior binding affinity and selectivity.

## Data Explaination
We compiled and post-processed ta total of 2425 experimental REE distribution coefficients Log D (Label: Distribution Coefficient Log D = Log ([REE]org/[REE]aq)) between REEs and 104 ligands from previous literature. 

## Predictor Training and Benchmark

**Featurization** Ligand features (), REE features (14), Experimental Features(18),[here could make a table to note the dimension of all kinds of ligand features (molformer, molt5, chemberta, ECFP, RDKit descriptor)], 

  - **Sample Code:** [`featurization.py`]()

**Nested Cross Validation:** Employ 5-fold Nested Cross Validation instead of a single test set split to achieve more robust model evaluation given limited data availability.

  - **Sample Code:** [`hypopt_nested_cv_ml_models.py`]()

  - **Sample Code:** [`hypopt_nested_cv_mlp.py`]()

**Model Performance:** 

<p align="center">
  <img src="./figure/CLM_comparison.png" alt="Model Performance" width=600 />
</p>


**Model Benchmark:** Our model demonstrates superior performance with a simpler architecture and reduced training effort compared to recently developed models in the literature.

<p align="center">
  <img src="./figure/benchmark.png" alt="Model Benchmark" width=600 />
</p>


## Interpretable Machine Learning

**SHAP Analysis:** Experimental features especially solution pH, REE descriptors, and certain dimension of ligand embeddings showed the higher SHAP values, indicating these are critical predictors of separation performance.

  - **Sample Code:** [`shap_analysis.py`]()

<p align="center">
  <img src="./figure/SHAP.png" alt="SHAP" width=600 />
</p>


**Structure-Activity Relationship (SAR) analysis:** Correlated SHAP-identified critical MoLFormer embedding channels with functional group counts in training molecules to reveal which chemical features each dimension encodes and underlying structure-activity relationships.

  - **Sample Code:** [`sar_analysis.py`]()

<p align="center">
  <img src="./figure/SAR.png" alt="SAR" width=600 />
</p>

## Virtual Screening

**Ensemble Model Training:** Train 5 ensemble model using the hyperparameters from 5-fold Nested Cross Validation. 

  - **Sample Code:** [`train_ensemble_models.py`]()

**Virtual Screening:** Screen UIUC HTSF, Enamine, ZINC (logp > 5)
  
  - **Sample Code:** [`virtual_screen.py`]()


## Generative Model

**Ligands Generation:** Molgen, Generative model Molgen produces both training-similar ligands (exploitation) and novel structures beyond the training chemical latent space (exploration), demonstrating effective sampling diversity.

  - **Sample Code:** [`molgen.py`]()

<p align="center">
  <img src="./figure/molgen.png" alt="molgen" width=600 />
</p>

## Active Learning (Ongoing)

<p align="center">
  <img src="./figure/active_learning.png" alt="Active Learning" width=600 />
</p>


## License

**© 2025 Song Yin. All Rights Reserved.**

This code is made available for viewing purposes only. No permission is granted to use, copy, modify, or distribute this code for any purpose.