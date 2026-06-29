# Composition-Based Stacking Ensemble for High-Entropy Alloy Hardness Prediction

<p align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5+-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Ensemble-006400)
![TensorFlow](https://img.shields.io/badge/TensorFlow-ANN-FF6F00?logo=tensorflow&logoColor=white)
![Status](https://img.shields.io/badge/Research-Under_Review-yellow)

</p>

A machine learning framework for predicting the **Vickers hardness (HV)** of vacuum-arc melted (VAM) high-entropy alloys directly from their nominal elemental compositions using stacking ensemble learning.

<p align="center">
  <img src="graphicalAbstract.png" width="50%">
</p>

---

## Overview

High-entropy alloys (HEAs) possess exceptional mechanical properties but present an enormous compositional design space. Experimental synthesis and first-principles calculations are often too costly to exhaustively explore possible compositions.

This repository implements a **composition-only stacking ensemble machine learning framework** for predicting HEA hardness.

The workflow includes:

- Composition preprocessing
- Training of individual regression models
- Construction of stacking ensemble models
- Cross-validation and performance evaluation
- Model interpretation using PFI and SHAP

---

## Dataset

The dataset consists of:

- **120 experimentally reported HEAs**
- Produced through **Vacuum Arc Melting (VAM)**
- **15 alloying elements**

```
Re  Ru  Al  Si  Ti
Cr  Fe  Co  Ni  Zr
Nb  Mo  Hf  Ta  W
```

---

## Machine Learning Models

The repository implements four standalone regressors:

- K-Nearest Neighbors (KNN)
- Support Vector Regression (SVR)
- Extreme Gradient Boosting (XGBoost)
- Artificial Neural Network (ANN)

These models are further combined using stacking ensemble strategies.

## Acknowledgements

The experimental data compiled in this work originate from previously published studies on vacuum arc-melted high-entropy alloys. We gratefully acknowledge the original authors whose data enabled this research.