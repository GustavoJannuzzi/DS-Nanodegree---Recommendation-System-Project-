# Recommendations with IBM — Udacity Data Scientist Nanodegree

This project is the final assignment of the *Unsupervised Machine Learning and
Recommendation Systems* module of Udacity's Data Scientist Nanodegree. It
analyses real interactions between users and articles on the **IBM Watson
Studio** platform and builds several recommendation strategies that can be
combined into a hybrid recommender.

## Project goal

Given a dataset of user-article interactions (no explicit ratings, only the
fact that a user opened an article), the project builds and compares
**five complementary recommendation methods**:

1. **Exploratory Data Analysis** — descriptive statistics about users,
   articles and interactions.
2. **Rank-based recommendations** — most popular articles, used as the
   fallback for new users (cold start).
3. **User-User collaborative filtering** — recommends articles consumed by
   the most similar users (cosine similarity over the user-item matrix),
   with a refined version that breaks ties by user activity and article
   popularity.
4. **Content-based recommendations** — TF-IDF on article titles, reduced
   with Truncated SVD (LSA) and clustered with KMeans (k = 50). Recommends
   articles in the same cluster, ranked by popularity.
5. **Matrix factorisation (SVD)** — Truncated SVD on the user-item matrix
   to discover latent features, with article-article similarity computed
   via cosine similarity in the latent space (k = 200 latent features).

## Repository layout

```
.
├── README.md
├── LICENSE.txt
├── CODEOWNERS
└── starter/
    ├── Recommendations_with_IBM.ipynb   # main notebook (all answers)
    ├── Recommendations_with_IBM.html    # rendered notebook for submission
    ├── project_tests.py                 # test helpers provided by Udacity
    ├── top_5.p / top_10.p / top_20.p    # pickled expected solutions
    └── data/
        └── user-item-interactions.csv   # raw interaction log
```

## How to run

The notebook was developed and executed with **Python 3.11**. The required
packages are:

- `pandas`
- `numpy`
- `matplotlib`
- `scikit-learn`
- `nbconvert` (only needed to regenerate the HTML)

From inside the `starter/` directory:

```bash
python -m nbconvert --to notebook --execute Recommendations_with_IBM.ipynb \
    --output Recommendations_with_IBM.ipynb
python -m nbconvert --to html Recommendations_with_IBM.ipynb
```

Opening the notebook in Jupyter / VS Code and running every cell from the
top also works.

## Results

All Udacity tests in the notebook pass:

- `t.sol_1_test(sol_1_dict)` — descriptive statistics
- `t.sol_2_test(get_top_articles)` — top-N rank-based articles
- user-item matrix shape and per-user counts
- `get_user_articles` / `get_article_names` / `get_ranked_article_unique_counts`
- `t.sol_5_test(sol_5_dict)` — refined collaborative filtering
- new-user recommendations (rank-based fallback)
- SVD article-article similarity for `article_id = 4`

## Discussion

The notebook itself contains the full discussion of the trade-offs between
the five strategies, the reasoning behind the chosen number of latent
features (k = 200), and how the recommender could be evaluated in practice
through a temporal hold-out (precision@k, recall@k, NDCG@k) and an online
A/B test (CTR, dwell time, return rate).

## License

Distributed under the terms of the `LICENSE.txt` file included in the
repository.
