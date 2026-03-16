# Code for *Data-Driven KNN Modeling for Mixed Data: An Optimized Weighted Distance Approach*

This repository contains the code, and datasets for the paper *Data-Driven KNN Modeling for Mixed Data: An Optimized Weighted Distance Approach*.

## Repository Contents

- **Case_study_main.ipynb**  
  Main notebook for running the case studies and reproducing the experimental results reported in the paper.

- **Datasets/**  
  Input datasets used in the experiments, including both classification and regression tasks.

- **r2_AllMethods.py**  
  Core implementation file containing the compared KNN methods, evaluation pipeline, and utility functions used in the experiments.

- **results/**  
  Generated outputs will be stored in this folder, including tidy results, summary tables, statistical.

## Notes

- The notebook evaluates multiple KNN-based methods under repeated random train/test splits.
- The number of neighbors \(k\) is varied over a predefined range, with internal validation used for model selection.