# ReviewGraph + VeriDyne

Detecting coordinated fake-review groups on Yelp with a Graph Convolutional Network (GCN), and a website that turns the results into a restaurant trust check.

- **ReviewGraph** is the machine-learning project (Python notebook).
- **VeriDyne** is the website built on top of it (HTML, CSS, JavaScript).

Author: Aaron Atul Adhav, B.Tech CSE (AI/ML), Ramrao Adik Institute of Technology, D. Y. Patil Deemed to be University.

---

## The idea

A restaurant's star rating can be inflated by groups of accounts that review together. Looking at each review alone misses this. ReviewGraph connects related reviews into a graph and lets a GCN learn from a review's neighbours, then groups similar reviews to surface candidate spam rings. VeriDyne turns the output into a trust score per restaurant.

```
YelpChi data -> review graph -> GCN -> embeddings -> DBSCAN groups -> trust score -> website
```

## Repository contents

| File | What it is |
|---|---|
| `ReviewGraph_YelpChi.ipynb` | Main notebook: loads YelpChi, trains the GCN and a no-graph MLP baseline, finds spam groups, exports `site_data.json` |
| `veridyne.html` | The whole website in one file (Search, Compare and Methodology pages) |
| `site_data.json` | Created by the notebook's last cell. Paste its contents into the block marked `SITE_DATA_START` / `SITE_DATA_END` in `veridyne.html` |
| `BE_proj_3rd_draf_Aaron_fixed.ipynb` | Earlier notebook on the original CSV data, kept for reference |

## How it works

1. **Data.** YelpChi: about 46,000 reviews, 32 numeric features per review, about 14.5% labelled spam, and three relation graphs (same reviewer, same restaurant and star rating, same restaurant and month). It contains no review text and no restaurant or reviewer names.
2. **Graph.** The notebook builds the review graph from one relation (default: same reviewer, `net_rur`). Change `RELATION` in the loading cell to use another, or all three combined.
3. **Split.** Stratified 40% train / 20% validation / 40% test. The scaler is fit on training rows only.
4. **Models.**
   - A 2-layer GCN (PyTorch Geometric `GCNConv`) with dropout, weight decay, class weights and early stopping on validation AUC.
   - A no-graph MLP baseline with the same settings, so you can see whether the graph helps.
5. **Spam groups.** DBSCAN clusters the GCN embeddings. A cluster counts as suspicious when at least half of its reviews are flagged by the model.
6. **Trust score.** For each restaurant:

   ```
   trust = 100 x (1 - suspicious reviews / total reviews)
   ```

   A review is suspicious if the model flags it or it sits in a suspicious group. Grades: **A** 85 and above, **B** 70-84, **C** 50-69, **D** below 50.
7. **Restaurants.** YelpChi has no restaurant IDs, so restaurants are derived: reviews linked by the same-restaurant graphs form one connected component, treated as one restaurant and named "Restaurant #N".

## The website (VeriDyne)

- **Search:** type a restaurant and see its table (trust score, grade, review counts, suspicious share, spam groups found).
- **Compare:** pick two restaurants side by side. A verdict banner explains the result in one line, and bars show where each restaurant's reviews come from.
- **Methodology:** an interactive five-step walkthrough on a small made-up example (dots, links, GCN message passing, DBSCAN with an adjustable `eps` slider, trust score), plus flip cards for the features, the grade scale and a "what this can't tell you" box.

Built with plain **HTML, CSS and JavaScript**, with no framework or build step. Drawings are SVG. It supports light and dark themes and works on phones.

The Compare logic is rule-based. It applies the trust-score formula and threshold rules (for example, trust scores within 5 points count as "close"). The machine learning runs offline in the notebook.

## Run it

**Notebook (Google Colab, GPU recommended)**

1. Upload `ReviewGraph_YelpChi.ipynb` to Colab and set the runtime to a T4 GPU.
2. Run all cells from the top. The first data cell downloads YelpChi through Kaggle. If that fails, upload `YelpChi.mat` yourself and set `mat_path`.
3. The last cell writes and downloads `site_data.json`. The notebook also prints the test AUC, macro-F1 and training time for both models.

**Website**

1. Open `veridyne.html` in a browser. No server is needed.
2. To use real results, replace the `SITE` object between `SITE_DATA_START` and `SITE_DATA_END` with the contents of `site_data.json` (as `const SITE = {...};`, with `"demo": false`).
3. When no restaurant has star ratings, as with YelpChi, the page hides the rating rows and compares on trust only.

## Results

Fill this in after running the notebook. Do not copy numbers from an earlier or placeholder run.

| Model | Test AUC | Test macro-F1 | Training time |
|---|---|---|---|
| MLP (no graph) | | | |
| GCN | | | |

Graph used: `net_rur` (change if you switch). Number of candidate spam groups: ____.

## Current status

- The notebook, export and all three website pages are finished and tested on mock data.
- The website currently shows generated sample data, and says so on the page. It will show real results once `site_data.json` is pasted in.
- The Methodology page's figures (review count, accuracy, group count) are hard-coded from an earlier run and need updating after the YelpChi run.

## Limitations

- Flagged is not proof. The labels come from the dataset's own spam filter, so the model learns to imitate it.
- YelpChi has no review text or names, so the model reads numeric features and graph structure only. Restaurants are derived, not real names.
- A GCN trained on one relation graph sees only that relation. Results change with the graph you pick.
- Spam groups are candidates found by clustering, not confirmed collusion.
- A low trust score means the review pattern looks coordinated. It does not prove that a restaurant did anything wrong.

## Possible next steps

- Compare against stronger graph models, and use all three relations.
- Add review-text features.
- Run the model in the browser or behind a small API so the site can score new reviews.

## Tech stack

Python, PyTorch, PyTorch Geometric, scikit-learn, SciPy, NumPy, pandas, HTML, CSS, JavaScript (SVG).

## Dataset

YelpChi, a Yelp spam-review benchmark from the review-fraud research literature, downloaded from Kaggle. Please check its licence and cite the original authors if you publish the project.
