# lab_3-23MID0381-predictive-analysis

# Spambase Classification & LLM Drafting Pipeline

![Python](https://img.shields.io/badge/Python-3.12.13-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-orange.svg)
![pandas](https://img.shields.io/badge/pandas-2.2.2-green.svg)
![Status](https://img.shields.io/badge/Status-Completed-success.svg)

> **Advanced Predictive Analytics (Lab Assignment)**  
> An end-to-end, reproducible, and leakage-safe machine learning workflow for email spam classification and automated response drafting using classical classifiers and a local Hugging Face LLM (`google/flan-t5-base`).

---

## Table of Contents

1. [Overview](#overview)
2. [Datasets](#datasets)
3. [Project Workflow](#project-workflow)
4. [Models Evaluated](#models-evaluated)
5. [Key Results](#key-results)
6. [Repository Structure](#repository-structure)
7. [How to Run](#how-to-run)
8. [Outputs Generated](#outputs-generated)
9. [Reproducibility](#reproducibility)
10. [License](#license)

---

## Overview

This repository contains the implementation, exploratory data analysis, and technical prediction report for intelligent email triage and automated response drafting. The project progresses from a Dummy baseline to TF-IDF pipelines utilizing Multinomial Naive Bayes, Complement Naive Bayes, Logistic Regression, and LinearSVC, integrated with a local Hugging Face LLM.

Special emphasis is placed on:
- Multi-class email intent and spam classification.
- Prevention of data leakage via strict pipeline enclosures.
- Decision threshold routing rules (suppressing spam drafts and flagging low-margin or urgent items).
- Responsible AI practices and educational disclaimers.
- Model reproducibility.

---

## Datasets

To satisfy multi-dataset diagnostic and robustness requirements, two datasets were utilized.

### Business Email Intent Dataset (Primary / D1)
* **Samples:** 120 rows
* **Classes:** 6 intent categories (request, meeting, complaint, information, urgent_action, spam)
* **Features:** Anonymized email text with subject and body

### Enron-Spam Corpus (Secondary / D2)
* **Samples:** 120 rows
* **Classes:** Binary spam vs. legitimate labels
* **Purpose:** Used for binary spam classification and cross-dataset testing.

---

## Project Workflow

The project follows an industry-standard predictive analytics pipeline:
* Fixed random seed (`RANDOM_STATE = 42`) for reproducibility.
* Performed a strict $80/20$ stratified train-test split before modeling[cite: 2].
* Imputed missing text with empty strings and generated a split manifest to lock test IDs[cite: 2].
* Built TF-IDF vectorizer pipelines fitted strictly within cross-validation folds to prevent data leakage[cite: 2].
* Trained multiple classification models and selected the best model based on Macro F1 scores[cite: 2].
* Implemented routing and prompt safeguards (regex PII redaction, suppression of spam drafts, and mandatory review flags)[cite: 2].

---

## Models Evaluated

The following machine learning models were implemented and evaluated using **5-Fold Stratified Cross-Validation**[cite: 2]:
* Dummy Classifier (Baseline)[cite: 2]
* Multinomial Naive Bayes[cite: 2]
* Complement Naive Bayes[cite: 2]
* Logistic Regression[cite: 2]
* LinearSVC[cite: 2]

---

## Key Results

**Multinomial Naive Bayes** achieved the highest cross-validated Macro F1 score among the classical classifiers[cite: 2].

### Final Test Performance Summary
* **Selected Model:** Multinomial Naive Bayes[cite: 2]
* **Accuracy:** 0.208[cite: 2]
* **Macro Precision:** 0.119[cite: 2]
* **Macro Recall:** 0.208[cite: 2]
* **Macro F1:** 0.151[cite: 2]
* **Weighted F1:** 0.151[cite: 2]

### Major Findings
* Multinomial Naive Bayes outperformed other classifiers during 5-fold cross-validation[cite: 2].
* LLM integration successfully generated context-aware draft responses conditioned on predicted classes[cite: 2].
* Routing logic correctly suppressed spam drafts to prevent unnecessary API compute costs[cite: 2].
* Failure analysis highlighted edge cases involving generation looping, hallucinations, and prompt injection resilience[cite: 2].

---

## Repository Structure

```text
lab_3-23MID0381-predictive-analysis/
│
├── predictive DA-3_2.pdf
└── README.md
```
## Reproducibility
The workflow is fully reproducible because it:
- Uses a fixed random seed (`RANDOM_STATE = 42`)
- Performs an 80/20 stratified train-test split before model selection
- Prevents vocabulary and IDF leakage using Scikit-learn Pipelines
- Employs Stratified 5-Fold Cross-Validation
- Documents preprocessing, evaluation, and reporting steps
- Uses deterministic preprocessing for repeatable experiments

## License
This repository is intended solely for educational and research purposes as part of the **Advanced Predictive Analytics Laboratory** coursework.
