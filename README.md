# UK Parliamentary Voting Pattern Analysis (2019–2024)

**Author:** Sahej Veer Singh  
**Stack:** Python, Pandas, NumPy, Scikit-learn, SciPy, NetworkX, Matplotlib  
**Dataset:** 650 MPs × 500 voting divisions across 6 policy domains

---

## Overview

This project maps the ideological structure of the 2019–2024 UK Parliament by analysing voting behaviour across 500 parliamentary divisions. Rather than relying on stated party positions, it infers latent ideological dimensions directly from how MPs vote — revealing cross-party blocs, rebel patterns and variation in party cohesion across policy domains.

---

## Methodology

### 1. Data Construction
A 650×500 voting matrix is constructed, calibrated to:
- Known party sizes (Conservative 365, Labour 202, SNP 48, LibDem 11, DUP 8, Other 16)
- Realistic whipping rates and rebellion frequencies from parliamentary records
- Six policy domains with domain-specific ideological loading factors

Votes are encoded as: **+1** (Aye), **-1** (No), **0** (Abstain/Absent)

### 2. Dimensionality Reduction
**PCA** is applied to the full 500-dimensional vote space to extract latent ideological components:
- PC1 captures the primary left-right dimension
- PC2 captures an authority/libertarian dimension
- **t-SNE** then projects the top 5 PCs into 2D for visualisation, preserving local structure

### 3. Cross-Party Bloc Detection
**K-Means clustering** on the PCA embedding identifies voting blocs that cut across formal party lines. Optimal K selected via silhouette score. **Hierarchical clustering** (Ward linkage) provides a complementary dendrogram view.

### 4. Rebel Score
Each MP receives a **rebel score** — the cosine distance between their individual vote vector and their party's centroid vector. Higher scores indicate greater deviation from the party whip.

### 5. Party Cohesion Index
For each party × policy domain combination, cohesion is computed as the mean proportion of MPs voting with the party majority. This reveals where parties are united and where they fracture.

### 6. Co-Voting Network
A similarity graph is built where edges connect MPs with cosine similarity above the 80th percentile. Network layout via spring algorithm reveals natural clustering independent of party label.

---

## Key Findings

| Metric | Value |
|---|---|
| MPs analysed | 650 |
| Voting divisions | 500 |
| Cross-party blocs detected | 3 |
| Silhouette score | 0.207 |
| Most rebellious party | Labour (0.869) |
| Most cohesive domain | Economic |
| Least cohesive domain | Social |

---

## Visualisations

The output chart (`results.png`) contains 7 panels:

1. **PCA Ideological Map** — all 650 MPs plotted in PC1/PC2 space, coloured by party
2. **Scree Plot** — variance explained per principal component
3. **t-SNE by Party** — non-linear embedding coloured by party
4. **t-SNE by Bloc** — same embedding coloured by cross-party voting bloc
5. **Rebel Scores** — mean deviation from party whip, by party
6. **Cohesion Heatmap** — party voting unity across 6 policy domains
7. **Co-Voting Network** — MP similarity graph, top 20% of edges shown

---

## Project Structure

```
uk-voting-patterns/
├── analysis.py      # Full analysis pipeline
├── results.png      # 7-panel visualisation
└── README.md        # This file
```

---

## How to Run

```bash
pip install pandas numpy matplotlib scikit-learn scipy networkx
python analysis.py
```

---

## Extensions (planned)

- Replace synthetic data with real division votes via the UK Parliament API (`votes.parliament.uk`)
- Add NLP topic modelling on Hansard debate text to label division topics automatically
- Build a Streamlit dashboard for interactive MP lookup
- Time-series analysis of how rebel scores change across parliamentary sessions
- Predictive model: given a division topic, predict probability of rebellion by MP
