# 🚗 nuScenes Object Detection — Radar Only & Radar+Camera Fusion

[![Kaggle Notebook](https://img.shields.io/badge/Kaggle-Notebook-blue?logo=kaggle)](https://www.kaggle.com/code/ahmedelshamy1/cv-project)
[![nuScenes Mini Dataset](https://img.shields.io/badge/Dataset-nuScenes--mini-green?logo=kaggle)](https://www.kaggle.com/datasets/aadimator/nuscenes-mini)

This repository contains a Jupyter Notebook (`cv-project.ipynb`) that implements object detection on the nuScenes dataset using radar data. 

## 📋 Project Overview

The project explores two main approaches to 3D object detection:
1. **Radar-Only Approach**
   * Utilizes DBSCAN clustering.
   * Performs extensive feature engineering on radar points (e.g., Doppler velocity, Radar Cross Section).
   * Employs an XGBoost classifier for predicting object classes.
2. **Radar + Camera Fusion Approach**
   * Projects radar points onto camera images.
   * Extracts patch features using a pre-trained ResNet18 model.
   * Fuses image features with radar features to improve detection accuracy.

### Why Radar?
While LiDAR is commonly used for 3D object detection, radar offers several distinct advantages in this context:
* **Doppler Velocity:** Provides `vx_comp` and `vy_comp`, offering huge discriminative power for moving objects.
* **Radar Cross Section (RCS):** Correlates well with the physical size of the object.
* **Weather Robustness:** Functions effectively in adverse conditions like rain, fog, and night-time.
* **Coverage:** The nuScenes dataset includes 5 radar sensors, providing full 360° coverage around the ego vehicle.

## 🎯 Target Classes
The model is trained to detect the following classes:
* Pedestrian
* Car
* Motorcycle
* Bicycle
* Bus
* Background

## 🚀 Key Methodologies

* **Data Preprocessing:** Transforming fine-grained nuScenes categories into the 5 target classes. Loading and merging radar point clouds from all 5 sensors into the EGO vehicle frame.
* **Feature Extraction:** Computing fixed-length feature vectors from radar points inside ground truth bounding boxes. Features include point counts, spatial distributions, ego-compensated velocities, RCS statistics, and dynamic properties.
* **Class Balancing:** The dataset is heavily imbalanced (e.g., cars outnumber bicycles significantly). **SMOTE** (Synthetic Minority Over-sampling Technique) is applied to generate synthetic samples for minority classes to create a balanced training set.
* **Modeling:** Training an XGBoost classifier with sample weights to handle any residual imbalance. 
* **Evaluation:** Analyzing model performance using classification reports, balanced accuracy scores, and normalized confusion matrices.

## 🛠️ Requirements & Setup
The notebook is designed to run in a Kaggle environment or locally with GPU support. Key dependencies include:
* `nuscenes-devkit`
* `xgboost`
* `imbalanced-learn`
* `PyTorch` & `torchvision`
* `scikit-learn`
* `pandas`, `numpy`, `matplotlib`, `seaborn`

To run locally, ensure you have the [nuScenes-mini dataset](https://www.kaggle.com/datasets/aadimator/nuscenes-mini) downloaded and update the `DATAROOT` path in the notebook accordingly.
