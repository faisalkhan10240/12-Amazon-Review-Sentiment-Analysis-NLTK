# Amazon Customer Review Sentiment Analysis - NLTK VADER vs. RoBERTa

## Situation & Task
E-commerce platforms receive massive volumes of customer product reviews where star ratings alone can miss nuanced feedback or sarcastic praise. The goal of this NLP project was to analyze customer reviews from the **Amazon Fine Food Reviews** dataset (`Reviews.csv`; **568,454 total records**, sampled to the **first 500 reviews** for efficient inference) and benchmark a rule-based lexicon model (**NLTK VADER**) against a pretrained transformer model (**RoBERTa**).

## Action (Tech Stack & Workflow)
* **Tools Used:** Python (Pandas, NumPy, Matplotlib, Seaborn), NLTK (`VADER`, `POS Tagger`, `NE Chunker`), Hugging Face Transformers (`cardiffnlp/twitter-roberta-base-sentiment`, `pipeline`), SciPy, PyTorch
* **Exploratory Text & Rating Analysis:**
  * Checked star-rating distribution across the 500-review subset (**339** 5-star, **70** 4-star, **37** 3-star, **36** 1-star, and **18** 2-star reviews) and performed tokenization, Part-of-Speech (POS) tagging, and Named Entity Recognition (NER) on sample review text.
* **Dual-Model Sentiment Scoring:**
  * **NLTK VADER:** Computed `neg`, `neu`, `pos`, and `compound` polarity scores across all **500 reviews** (`1,273.02 it/s`).
  * **RoBERTa Transformer:** Applied `cardiffnlp/twitter-roberta-base-sentiment` with `softmax` probability scaling to extract `roberta_neg`, `roberta_neu`, and `roberta_pos` scores across the dataset (handling sequence-length exceptions on IDs `83` and `187`), alongside a quick `distilbert-base-uncased-finetuned-sst-2-english` sentiment pipeline check.
* **Comparative Visualization:** Built Seaborn bar plots and multi-variable pairplots comparing VADER and RoBERTa sentiment distributions against actual `1–5` star ratings.

## Result & Key Insights
* **Rating-to-Sentiment Alignment:** VADER `compound` and `pos` scores scaled monotonically with customer star ratings—averaging **~-0.13** for 1-star reviews up to **~+0.77** for 5-star reviews—while `neg` scores declined steadily from **~0.11** (1-star) to **~0.03** (5-star).
* **Lexicon vs. Transformer Nuance:** On negative food feedback (*"This oatmeal is not good. Its mushy, soft..."*), VADER assigned a predominantly neutral score (`neu: 0.78`, `neg: 0.22`, `compound: -0.5448`), whereas RoBERTa identified the negative intent with **97.64% confidence** (`roberta_neg: 0.9764`), highlighting stronger contextual sensitivity on nuanced or mixed-tone reviews.

## Repository Structure
* `Sentimentl_Analysis.ipynb` - Complete Jupyter Notebook covering rating EDA, NLTK POS/NER tagging, VADER scoring, RoBERTa transformer inference, and comparative Seaborn visualizations
