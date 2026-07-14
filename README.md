# ElephantSense — Valparai HEC Operational Console

This repository contains the backend predictive models, analytical code, and visualizations for the Human-Elephant Conflict (HEC) mitigation system in the Valparai region.

---

## 1. Project Background & Objective
Valparai is a fragmented landscape of tea plantations and forest patches in the Western Ghats of India. High concentrations of human settlements and seasonal elephant migrations lead to frequent Human-Elephant Conflicts (HEC). 

**ElephantSense** is designed as a Forest Ranger Operational Console to:
1. **Assess Conflict Risk**: Predict the probability of a conflict event given a location, time, month, and herd identity.
2. **Predict Trajectories**: Model which geographic zone a herd is expected to migrate to next.
3. **Trigger Protocols**: Display early-warning response protocols for ranger teams based on predicted threat levels.

---

## 2. Exploratory Data Analysis & Features
The core dataset consists of **10,240 records** documenting elephant sightings and encounters across Valparai.

* **Severe Class Imbalance**: Out of 10,240 entries, only **482 (4.71%)** represent active conflict events, while **9,758 (95.29%)** are peaceful sightings or stays. 
* **Spatial Fragmentation**: Sightings are spread across 75 distinct tea estates and forest locations. Coordinates map the exact paths of the named herds.
* **Temporal Patterns**: Conflict frequency spikes significantly during nighttime hours and post-monsoon months (specifically November and December) when crop maturity and migrations peak.

---

## 3. Conflict Prediction Model (XGBoost Binary Classifier)
To address the severe class imbalance and catch conflicts before they occur, we built a weighted binary classifier.

### Model Setup
* **Algorithm**: XGBoost Binary Classifier.
* **Imbalance Handling**: Class weights configured via `scale_pos_weight = 20.2` (ratio of safe sightings to conflict events).
* **Feature Engineering**:
  * **Cyclic Month Encoding**: $\sin$ and $\cos$ transformation to capture seasonal continuity.
  * **Diurnal Night Flag**: Binary indicator for Daytime vs. Nighttime.
  * **Estate Conflict Rate**: A leak-safe historical conflict rate per estate using Leave-One-Out (LOO) mean.
  * **High-Risk Herds**: Binary flag mapping named herds with aggressive histories (e.g., Monica Herd, Ig, Tusker, Stepear).
* **Validation**: 5-fold Stratified Cross-Validation.

### Performance Metrics (Out-of-Fold)
* **ROC-AUC**: **0.9988**
* **PR-AUC (Precision-Recall)**: **0.9850** (the primary metric of integrity for highly imbalanced labels).
* **Accuracy**: **99.0%** at tuned decision threshold `0.35`.

#### Confusion Matrix:
| Predicted \ Actual | Safe Sighting (0) | Conflict Event (1) |
| :--- | :---: | :---: |
| **Safe Sighting (0)** | **9,692** (True Negatives) | **13** (False Negatives / Misses) |
| **Conflict Event (1)** | **66** (False Positives) | **469** (True Positives / Caught) |

* *F1-Score for Conflict class*: **0.92** (Precision: 88%, Recall: 97%).

### Demo Predictions
* **Thaimudi | Nov | Night | Monica Herd** → Prob: **99.3%** (Risk: HIGH)
* **Thaimudi | Nov | Day | Monica Herd** → Prob: **16.4%** (Risk: MEDIUM)
* **Velonie | June | Day | Unknown** → Prob: **0.0%** (Risk: VERY LOW)
* **Cinchona | Sept | Night | Ig** → Prob: **99.8%** (Risk: HIGH)

---

## 4. Movement Trajectory Models (ML vs. Markov Chain)
We modeled herd migration between **8 geographic zones** (defined via KMeans clustering on estate coordinates).
Evaluated on **3,800 transition rows** (random baseline accuracy: **12.5%**):

### Model A: XGBoost Multi-Class Classifier
Uses 15 features including current estate coordinates, previous-previous regions, month, time, and historical estate conflict rates.
* **Top-1 Accuracy**: **42.1%** (3.4x better than random baseline)
* **Top-3 Accuracy**: **77.5%**
* **Top-5 Accuracy**: **92.2%**

### Model B: Individual-Herd Markov Chains
Builds individual probability transition matrices based strictly on sequence chains for each named elephant herd.
* **Top-1 Accuracy**: **51.6%**
* **Top-3 Accuracy**: **86.7%**
* **Top-5 Accuracy**: **96.2%**

### Joint Cross-Validation & Agreement
* **Both Correct**: **30.5%** of transitions.
* **XGBoost Only Correct**: **11.5%** (cases where environmental, temporal, or herd factors overrode pure transition history).
* **Markov Chain Only Correct**: **21.1%** (cases where the historical sequence path strongly dominated).
* **Agreement (Both predicted same zone)**: **49.8%** of the time. This is used by rangers as a high-confidence indicator.

---

## 5. Key Anomalies & Scientific Observations

### I. The "0.0%" Markov Chain Probability
Rangers noted that the Markov Chain model occasionally returns `0.0%` probability for a path that the XGBoost model ranks highly.
* **Sparsity**: Because individual herds have small historical pathways, if a herd has never walked from Zone A to Zone B historically, the MC model assigns exactly `0.0%`.
* **Generalization**: The XGBoost model uses coordinate proximity and seasonal features. It can predict that a zone is likely because similar ecological factors align, even if that specific herd has never taken that exact path before.

### II. Top-5 Agreement Ranks
Both models agree on likely destination zones, but they may rank them differently (e.g., ML Rank 4 vs. MC Rank 5). The console defines "Model Agreement" using **set intersection** (both models placing the zone in their Top-5 lists) rather than matching exact rank numbers, capturing wider migration paths.

---

## 6. Interactive Frontend Console & Visualization
We deployed these backend ML frameworks into a responsive dashboard loaded with ranger-friendly features:
* **Interactive Leaflet Map**: Fully zoomable map loaded with CartoDB Dark Matter tiles.
* **Canvas Rendering**: Uses Leaflet's HTML5 Canvas renderer to draw thousands of background historical sightings smoothly at $60\text{ fps}$.
* **Deterministic Spiral Jitter**: Solves the overlap of sightings sharing identical estate centroids by spreading coordinates in a mathematical spiral.
* **"All Herds" Overview**: Added a global "All Herds" option in the scenario controls.
* **Professional Typography**: Cleaned up the recommended ranger protocols ensuring high-visibility, clean, text-based instructions.
