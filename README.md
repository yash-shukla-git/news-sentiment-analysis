# Target-Dependent Sentiment Analysis of News

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/yashshukla864/final-major-project)

Comparison of three kinds of text representation for target-dependent sentiment classification on news: sparse TF-IDF features, static Word2Vec embeddings, and fine-tuned BERT and RoBERTa. 20 models are trained and scored on the same split of the NewsMTSC dataset.

Built as a B.Tech major project at the Department of Information Technology, IIIT Bhopal.

![Pipeline](figures/pipeline.png)

## Task

Given a sentence and a target mention in it, predict whether the sentence is **negative**, **neutral** or **positive** toward that target. News is written to sound objective, so sentiment is usually implied through word choice and framing, and one sentence can carry different sentiment for different targets.

> *The senator praised the mayor, but the auditor criticised the mayor's budget.*
> Target "senator": neutral. Target "mayor": positive.

## Models

| Tier | Models | Count |
|---|---|---|
| Sparse | TF-IDF (10,000 features, unigrams and bigrams) with Naive Bayes, Logistic Regression and linear SVM | 3 |
| Static | Word2Vec (CBOW and Skip-gram) with mean or IDF-weighted pooling into Naive Bayes, Logistic Regression and SVM | 12 |
| Static + CNN | Word2Vec (CBOW and Skip-gram) frozen embeddings in a Kim-style CNN | 2 |
| Contextual | BERT, RoBERTa-base and RoBERTa-large, fine-tuned end to end | 3 |

## Results

Test set: the class-balanced real-world split of NewsMTSC, 786 examples (262 per class).

| Representation | Best model of its kind | Accuracy (%) | Macro-F1 (%) | 95% CI (± points) |
|---|---|---|---|---|
| Sparse | TF-IDF + Logistic Regression | 57.5 | 57.4 | ±3.5 |
| Static | Skip-gram, IDF-weighted pooling + SVM | 63.7 | 63.7 | ±3.4 |
| Static | Skip-gram + Kim-style CNN | 66.5 | 66.6 | ±3.3 |
| Contextual | BERT (bert-base-uncased) | 81.2 | 81.1 | ±2.7 |
| Contextual | RoBERTa-base | 84.4 | 84.4 | ±2.5 |
| Contextual | RoBERTa-large | 86.5 | 86.5 | ±2.4 |

Intervals are 95% binomial intervals on accuracy. Every neural model was trained once, so differences smaller than the interval should not be read as real. The complete table of all 20 models is below and in [`results/results.csv`](results/results.csv).

![Accuracy by tier](figures/accuracy_by_tier.png)

### Observations

- **Static embeddings give a modest gain over TF-IDF.** The best Word2Vec model is about 6 to 9 points above the best TF-IDF model. Differences between CBOW and Skip-gram, or between mean and IDF-weighted pooling, are within the confidence interval.
- **Contextual models give a much larger gain.** Fine-tuned BERT and RoBERTa score 81 to 86.5%, roughly 15 to 20 points above the static models.
- **RoBERTa-base and RoBERTa-large cannot be separated.** An exact McNemar test gives p = 0.114 for that pair. Both are significantly better than BERT (p = 0.027 and p = 0.00016).
- **The Neutral class is a weakness mainly of the strongest models.** Averaged over each tier, the gap is about zero for TF-IDF (-0.001) and pooled Word2Vec (0.000) and small for the CNNs (-0.006), but -0.052 for the transformers. For RoBERTa-base and RoBERTa-large the 95% bootstrap interval excludes zero, while for BERT it does not.

![Neutral F1 gap](figures/neutral_gap.png)

The Neutral gap is Neutral F1 minus the mean of Negative and Positive F1. A negative value means Neutral is handled worse than the polar classes.

### Bootstrap intervals for the transformers (2,000 resamples)

| Model | Accuracy | 95% bootstrap CI | Neutral gap | 95% bootstrap CI |
|---|---|---|---|---|
| BERT | 81.2% | 78.4 to 83.8 | -0.023 | -0.057 to +0.012 |
| RoBERTa-base | 84.4% | 81.7 to 86.9 | -0.064 | -0.097 to -0.034 |
| RoBERTa-large | 86.5% | 84.0 to 88.9 | -0.070 | -0.097 to -0.042 |

### Exact McNemar tests between transformers

| Model A | Model B | Only A correct | Only B correct | p-value |
|---|---|---|---|---|
| BERT | RoBERTa-base | 47 | 72 | 0.0274 |
| BERT | RoBERTa-large | 39 | 81 | 0.0002 |
| RoBERTa-base | RoBERTa-large | 43 | 60 | 0.1145 |

### Transformer training cost

| Model | Parameters | Epochs run (best) | Training time |
|---|---|---|---|
| BERT | 109M | 4 (2) | 9 min |
| RoBERTa-base | 125M | 4 (2) | 9 min |
| RoBERTa-large | 355M | 5 (3) | 28 min |

Trained on Kaggle GPUs. Training stops after 2 epochs without an improvement in validation loss and the weights of the best epoch are restored.

<details>
<summary>All 20 models</summary>

| Model | Accuracy (%) | Macro-F1 (%) | F1 neg | F1 neu | F1 pos |
|---|---|---|---|---|---|
| RoBERTa-large | 86.5 | 86.5 | 90.3 | 81.8 | 87.4 |
| RoBERTa-base | 84.4 | 84.4 | 89.3 | 80.1 | 83.8 |
| BERT | 81.2 | 81.1 | 84.4 | 79.6 | 79.3 |
| Word2Vec-CNN (Skip-gram) | 66.5 | 66.6 | 66.9 | 66.3 | 66.4 |
| Word2Vec[SkipGram-tfidf] + SVM | 63.7 | 63.7 | 65.9 | 63.1 | 62.1 |
| Word2Vec[SkipGram-avg] + Logistic Regression | 63.5 | 63.5 | 65.0 | 62.8 | 62.7 |
| Word2Vec-CNN (CBOW) | 63.4 | 63.4 | 66.4 | 62.8 | 60.9 |
| Word2Vec[CBOW-tfidf] + SVM | 63.4 | 63.4 | 62.5 | 63.4 | 64.2 |
| Word2Vec[SkipGram-avg] + SVM | 62.7 | 62.7 | 65.0 | 60.9 | 62.3 |
| Word2Vec[SkipGram-tfidf] + Logistic Regression | 62.6 | 62.6 | 63.6 | 62.2 | 62.0 |
| Word2Vec[CBOW-avg] + SVM | 62.0 | 61.9 | 63.8 | 62.1 | 59.9 |
| Word2Vec[CBOW-avg] + Logistic Regression | 61.8 | 61.8 | 64.5 | 61.4 | 59.5 |
| Word2Vec[CBOW-tfidf] + Logistic Regression | 61.7 | 61.7 | 61.2 | 62.4 | 61.5 |
| TF-IDF + Logistic Regression | 57.5 | 57.4 | 58.0 | 59.8 | 54.4 |
| TF-IDF + Naive Bayes | 56.2 | 56.3 | 57.8 | 52.4 | 58.5 |
| TF-IDF + SVM | 54.2 | 54.1 | 55.2 | 55.4 | 51.7 |
| Word2Vec[SkipGram-avg] + Naive Bayes (Gaussian) | 54.2 | 54.1 | 56.4 | 50.6 | 55.5 |
| Word2Vec[SkipGram-tfidf] + Naive Bayes (Gaussian) | 52.7 | 52.7 | 55.1 | 50.5 | 52.5 |
| Word2Vec[CBOW-tfidf] + Naive Bayes (Gaussian) | 48.1 | 47.5 | 50.1 | 52.0 | 40.4 |
| Word2Vec[CBOW-avg] + Naive Bayes (Gaussian) | 47.6 | 46.9 | 51.0 | 51.7 | 38.0 |

</details>

More figures: [per-class F1](figures/per_class_f1.png), [training curves](figures/training_curves.png), [confusion matrices](figures/confusion_matrices.png).

## Method

**Data.** Every (sentence, target) pair is one example. Polarity values 2, 4 and 6 become negative, neutral and positive. Each split is down-sampled to its smallest class, giving 7,185 training and 786 test examples. TF-IDF and pooled Word2Vec models use all 7,185 training examples. The CNN and the transformers hold out 10% (719 examples) for validation and train on the remaining 6,466.

**Word2Vec.** Pre-trained Word2Vec exists only as Skip-gram, so CBOW and Skip-gram are both trained from scratch for a fair comparison. Both use the first 300,000 articles of All the News 2.1, with the same settings (300 dimensions, window 5, minimum count 5, 5 epochs). Only the training objective differs.

**Target handling.** The target mention is encoded separately from the sentence in every tier. For pooled-vector classifiers the mention and sentence vectors are pooled separately and concatenated. In the CNN the mean-pooled mention vector is joined to the convolution output before the output layer. For the transformers the mention and sentence are passed to the tokenizer as a sentence pair.

**CNN.** Kim-style: filter widths 3, 4 and 5 with 100 filters each over frozen Word2Vec vectors, max-over-time pooling, dropout 0.5, Adam with learning rate 1e-3, early stopping on validation loss (patience 3).

**Transformers.** `bert-base-uncased`, `roberta-base` and `roberta-large`, maximum sequence length 128, at most 5 epochs, early stopping with patience 2, best validation-loss weights restored, test set scored once. Learning rate 2e-5 with batch size 16 for BERT and RoBERTa-base, 1e-5 with batch size 32 and label smoothing of 0.1 for RoBERTa-large. No hyperparameter search was run.

**Evaluation.** Accuracy, macro-F1 and per-class F1 on the test split. 95% binomial intervals for accuracy, 2,000-resample bootstrap intervals and exact McNemar tests for the transformers. Seed 42 throughout.

**Limitations.** One run per neural model, one test split of 786 examples, one language and domain (English political news), and no hyperparameter tuning. The three tiers differ in several ways at once (sparse versus dense, context-free versus context-aware, and amount of pre-training), so the comparison shows where accuracy changes and does not isolate a single cause.

## Repository layout

```
notebooks/major_project.ipynb   full pipeline, from data loading to saved results
results/                        outputs written by the notebook
  results.csv                   accuracy, macro-F1, per-class F1 for all 20 models
  bootstrap_ci.csv              bootstrap intervals for the transformers
  mcnemar.csv                   pairwise McNemar tests
  confusion_matrices.json       confusion matrices for the CNNs and transformers
  history.json                  per-epoch training logs, parameter counts and timings
  preds.json                    test-set predictions of every model
figures/                        pipeline diagram and result plots
data/README.md                  where to get the datasets (no data is stored here)
requirements.txt
```

## Running it

The notebook was run on Kaggle, which is the simplest way to reproduce it.

1. Open the [Kaggle notebook](https://www.kaggle.com/code/yashshukla864/final-major-project) (or create one from `notebooks/major_project.ipynb`) and turn on a GPU and internet access.
2. Add two datasets: the NewsMTSC files (`train.jsonl`, `devtest_rw.jsonl`) and `all-the-news-2-1.csv`. See [`data/README.md`](data/README.md).
3. Run all cells. The three transformers take the longest, RoBERTa-large most of all.
4. Outputs are written to `/kaggle/working/outputs` and zipped at the end.

To run locally, install the requirements, download the datasets, then change the data paths and the `OUT` directory in the notebook. The transformer cells need a GPU.

```
pip install -r requirements.txt
```

The saved notebook shows cell outputs up to the CNN stage. Results of the full run, including the transformers, are in `results/`.

Library versions used for the reported run: Python 3.13, PyTorch 2.11, transformers 5.16, scikit-learn 1.6.1, pandas 2.3.

## References

- Hamborg, F. and Donnay, K. *NewsMTSC: A Dataset for (Multi-)Target-dependent Sentiment Classification in Political News Articles.* EACL 2021.
- Kim, Y. *Convolutional Neural Networks for Sentence Classification.* EMNLP 2014.
- Mikolov, T. et al. *Efficient Estimation of Word Representations in Vector Space.* 2013.
- Devlin, J. et al. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL 2019.
- Liu, Y. et al. *RoBERTa: A Robustly Optimized BERT Pretraining Approach.* 2019.
