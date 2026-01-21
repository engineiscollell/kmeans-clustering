# COVID Patient Clustering with k-means

## Project Overview

This project implements an end-to-end **unsupervised clustering pipeline** on a COVID-related medical dataset. The objective is to identify **patient profiles** based on clinical, demographic, and economic variables using **k-means clustering**.

The project is structured into four tasks (*tasca_1* to *tasca_4*), each corresponding to a specific stage of the data processing and analysis pipeline. A strong emphasis is placed on **data preprocessing, imputation, and interpretability**, which are critical when applying distance-based algorithms to heterogeneous medical data.

| Stage | Task | Purpose |
|------|------|---------|
| Preprocessing | Tasca 1 | Convert mixed medical data to numeric |
| Imputation | Tasca 2 | Remove missing values safely |
| Clustering | Tasca 3 | Base k-means segmentation |
| Variations | Tasca 4 | Objective-driven clustering |

All methodological choices and results are derived from the accompanying project report :contentReference[oaicite:0]{index=0}.

---

## Motivation and Context

K-means clustering relies on **Euclidean distance**, which imposes several constraints:

- All features must be numerical
- Variables must be on comparable scales
- Missing or poorly encoded values can severely distort results

Medical datasets typically violate all of these constraints. This project addresses these issues explicitly by:

- Converting mixed-type medical data into a consistent numerical representation
- Applying variable-specific imputation strategies
- Evaluating how clustering outcomes change depending on the analytical objective

The goal is not only to cluster patients, but to **understand why clusters form and what drives them**.

---

## Repository Structure
```
├── assets/
│ └── figures, PCA projections and plots
│
├── src/
│ ├── tasca_1/ # Data loading and categorical-to-numeric transformation
│ ├── tasca_2/ # Missing value imputation
│ ├── tasca_3/ # Base k-means clustering (k=3)
│ └── tasca_4/ # Alternative clustering objectives and variations
│
├── data/
│ ├── dades_covid/ # Original raw dataset
│ ├── dades_covid_numeric/ # Fully numeric dataset (pre-imputation)
│ └── dades_covid_modificat/ # Final dataset after imputation
│
└── README.md
```

---

## Data Preprocessing

### Tasca 1 – Data Loading and Numerical Encoding

Because `scikit-learn`'s implementation of k-means only supports **numerical features**, all categorical and boolean variables were explicitly transformed.

#### Encoding strategies

- **Sex**
  - `male → 0`, `female → 1`

- **Binary variables**  
  (`INTUBED`, `PNEUMONIA`, `DIABETES`, `COPD`, `ASTHMA`, `INMSUPR`,
  `HIPERTENSION`, `OTHER_DISEASE`, `CARDIOVASCULAR`, `OBESITY`,
  `RENAL_CHRONIC`, `TOBACCO`, `ICU`, `PREGNANT`, `paid`)
  - `true → 1`, `false → 0`

- **Region**
  - `northwest → 0`
  - `southwest → 1`
  - `northeast → 2`
  - `southeast → 3`

- **DATE_DIED**
  - Converted to a binary variable:
    - `1` if a death date exists
    - `0` otherwise

- **CLASIFFICATION_FINAL**
  - Mapped to ordered integer categories representing COVID confirmation status

- **Decimal correction (`bmi`, `charges`)**
  - Comma replaced by dot
  - Cast to `float`
  - Invalid entries coerced to `NaN`

After this step, the dataset is fully numeric but still contains missing values.

---

### Tasca 2 – Missing Value Imputation

The following variables contained missing values:
- `PREGNANT`
- `region`
- `charges`

A **variable-specific imputation strategy** was applied, based on statistical properties and semantic meaning.

#### Applied strategies

- **region**
  - Low cardinality, weak dependency on other variables
  - Imputed using the **mode**

- **charges**
  - Continuous variable with wide dispersion
  - Imputed using the **mean**

- **PREGNANT**
  - Highly imbalanced and dependent on other variables
  - Imputed using a **DecisionTreeClassifier**, trained on:
    - `AGE`, `bmi`, `charges`, `SEX`, `USMER`

Post-imputation validation ensured:
- no impossible cases (e.g. pregnant males),
- preserved class proportions,
- zero remaining missing values.

The resulting dataset contains **99,999 complete records**.

#### Resume of Tasca 1 and 2

| Variable type | Examples | Encoding |
|--------------|----------|----------|
| Binary | ICU, DIABETES, COPD | false → 0, true → 1 |
| Categorical | SEX | male → 0, female → 1 |
| Categorical | region | northwest → 0, … |
| Date | DATE_DIED | present → 1, missing → 0 |
| Numeric text | bmi, charges | ',' → '.', cast to float |

---

## Clustering Models

### Tasca 3 – Base k-means Clustering (k = 3)

A baseline k-means model was trained using:
- `AGE`
- `bmi`
- `charges`

#### Preprocessing
- All variables were scaled using **StandardScaler**.

#### Cluster centers (original scale)

| Cluster | AGE | BMI | Charges |
|-------|-----|-----|---------|
| 0 | ~28 | ~23 | ~2,300 |
| 1 | ~51 | ~27 | ~10,800 |
| 2 | ~73 | ~28 | ~34,800 |

#### Interpretation
- Cluster 0: young patients with low medical cost
- Cluster 1: middle-aged patients with moderate cost
- Cluster 2: elderly patients with high BMI and very high cost

`AGE` and `charges` dominate cluster formation; `bmi` has a secondary effect.

PCA projections, scatter plots, and boxplots confirm coherent and well-separated clusters.

![PCA 2D – k-means clustering (k=3)](assets/PCA_2D.jpg)

---

### Tasca 4 – Alternative Clustering Objectives

#### Objective A – Clinical Severity

Variables:
- `AGE`, `ICU`, `INTUBED`, `DATE_DIED`
- `DIABETES`, `COPD`, `RENAL_CHRONIC`

Results (k = 3):
- Mild: no ICU, no intubation
- Moderate: comorbidities without aggressive intervention
- Severe: ICU, intubation, high mortality

Key drivers: `AGE`, `ICU`, `DATE_DIED`.

---

#### Objective B – Economic Profile

Variables:
- `AGE`, `bmi`, `charges`, `paid`, `children`, `region`

Weights applied:
- `AGE × 2`
- `charges × 3`

Results (k = 4):
- Young, low cost, no dependents
- Middle-aged, moderate cost
- Adults with family burden and higher costs
- Elderly with extreme costs and payment issues

Variable selection and weighting had a stronger impact than the number of clusters.

---

## Conclusions

- K-means requires strict preprocessing to be meaningful on medical data
- Encoding and imputation decisions directly affect clustering results
- Scaling is mandatory; weighting must be justified
- Clustering must be objective-driven to remain interpretable
- The same dataset can yield clinically or economically relevant segmentations

---

## Bibliography and Tools

- pandas
- numpy
- scikit-learn (`KMeans`, `StandardScaler`, `PCA`, `DecisionTreeClassifier`)
- matplotlib

Methodological references and full details are provided in the original report :contentReference[oaicite:1]{index=1}.
