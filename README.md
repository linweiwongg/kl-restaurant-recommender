# Personalized Restaurant Recommendation – Kuala Lumpur

**Live app:** https://kl-restaurant-finder.streamlit.app

WIH3001 Data Science Project, Universiti Malaya\
**Name:** Wong Lin Wei\
**Supervisor:** Prof. Ts. Dr. Sri Devi Ravana

## About the project

Choosing a restaurant can be difficult because people care about different things. Some care most about food, while others care more about price, service or the dining environment. Most review apps rank restaurants only by their overall rating.

This project turns online restaurant reviews into scores for **food quality, price, service and dining environment**, and lets users decide how important each one is. Restaurants are then ranked according to each user's own preferences.

## How it works

1. **Data:** 71,351 English reviews of 787 restaurants in Kuala Lumpur, from the Malaysia Restaurant Review Datasets on Kaggle (after cleaning).
2. **Finding opinions:** each review is split into sentences, and sentences about each attribute are found using keyword lists, including Malaysian food terms and ringgit prices.
3. **Sentiment:** a pre-trained aspect-based sentiment analysis (ABSA) model (`yangheng/deberta-v3-base-absa-v1.1`) judges whether each sentence is positive or negative about that attribute. A lexicon-based method (VADER) was used as a baseline.
4. **Conversion to 1–5 stars:** the sentiment score and the review's overall rating are combined into a 1–5 score, using a formula fitted on the CEBaB dataset.
5. **Restaurant scores:** review scores are combined using an adjusted average, so restaurants with only a few reviews are pulled towards the overall average. An attribute needs at least 5 mentions to get a score.
6. **Personalized ranking:** the user's weights are combined with the attribute scores. If a restaurant has no score for an attribute, that weight is shared among its other attributes.

## Validation

| Check | Dataset | Result |
|---|---|---|
| Sentiment direction | SemEval-2014 restaurants (test set) | Accuracy 0.841, Macro-F1 0.698 (pairs with a keyword) |
| 1–5 scores vs customer ratings | CEBaB (test set) | MAE 0.45 |
| Transfer to Kuala Lumpur | 200 manually labelled KL reviews | MAE 0.60 (copying the overall rating: 0.67) |
| Label consistency | 30 re-labelled reviews | Cohen's kappa 0.86 |
| Personalized vs rating-only ranking | 786 KL restaurants | Kendall's tau 0.69–0.86 across four user profiles |

## Repository contents

| File / folder | What it is |
|---|---|
| `app.py` | The Streamlit web application |
| `restaurant_scores.csv` | Restaurant attribute scores used by the app |
| `requirements.txt` | Python packages needed to run the app |
| `.streamlit/config.toml` | App colour theme |
| `notebooks/` | Google Colab notebooks for each step (data loading, cleaning, EDA, labelling, validation, ABSA, evaluation, scoring and ranking) |
| `src/absa_utils.py` | Shared functions for sentence splitting, keyword matching and sentiment scoring |

## Run the app on your own computer

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

- Scores come from what reviewers wrote, not from separate customer ratings for each attribute.
- Opinions written without an attribute word (e.g. "we waited 40 minutes") may be missed.
- Only English reviews are used, and location is not considered.
- The manual labels were made by one person.
