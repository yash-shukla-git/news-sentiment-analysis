# Data

No data files are stored in this repository. The notebook needs two datasets.

## NewsMTSC (labelled data)

Target-dependent sentiment dataset for news, by Hamborg and Donnay (EACL 2021).
Source and licence: https://github.com/fhamborg/NewsMTSC

Files used:

- `train.jsonl` for training
- `devtest_rw.jsonl` for the real-world test split (786 examples after class balancing)

Each line holds one sentence with its targets. Every (sentence, target) pair becomes one example, and the polarity values 2, 4 and 6 map to negative, neutral and positive.

## All the News 2.1 (unlabelled text for Word2Vec)

News articles used only to train the Word2Vec embeddings. The first 300,000 rows are read.
Kaggle: https://www.kaggle.com/datasets/davidmckinley/all-the-news-dataset (`all-the-news-2-1.csv`)

## Layout expected by the notebook

The notebook reads from Kaggle input paths (`/kaggle/input/...`). To run it elsewhere, change the path variables in the data cells (`ALL_THE_NEWS_PATH` and the NewsMTSC paths) and the `OUT` directory in the setup cell.
