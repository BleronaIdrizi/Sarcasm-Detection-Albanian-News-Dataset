# Sarcasm Detection in Albanian News

Code for the master's thesis *"Detektimi i sarkazmës dhe klasifikimi i artikujve të lajmeve sipas kategorive në 'Albanian News Dataset' duke përdorur Transformer Models"* (Blerona Idrizi, University of Prishtina, Faculty of Electrical and Computer Engineering, 2026) and for the follow-up work on the same data.

The repository covers two tasks on Albanian-language news:

1. **Topic (category) classification** of news articles.
2. **Sarcasm detection**, with two versions of the dataset:
   - **v1** is the thesis pipeline: news articles labeled by an OpenAI model, plus snippets from historical newspapers labeled by keyword.
   - **v2** is a rebuilt dataset: a random sample of news articles and full-text historical passages, all labeled with one Claude prompt, balanced within each source, with a held-out test set at the natural sarcasm rate.

Both pipelines are kept side by side. Files that end in `_v2` belong to the rebuilt pipeline; files without a suffix are the thesis pipeline.

## Results at a glance

| Task | Evaluation data | Best model | Score |
| --- | --- | --- | --- |
| Topic classification, 181 primary categories | 1,454,658 articles, 5-fold CV | TF-IDF + LinearSVC | accuracy 0.7237, weighted F1 0.6994 |
| Sarcasm v1 | 2,732 texts, balanced, 5-fold CV | TF-IDF + LinearSVC | macro F1 0.8303 ± 0.0048 |
| Sarcasm v2 | 16,640 texts, balanced per source, 5-fold CV | TF-IDF + Logistic Regression | macro F1 0.7514 ± 0.0062 |
| Sarcasm v2 | 27,087 held-out texts, natural sarcasm rate 0.0769 | TF-IDF + Logistic Regression | sarcastic class: precision 0.2336, recall 0.7459, F1 0.3558 |

The v1 and v2 scores are not directly comparable: the data, the labels and the balancing differ (see [Why there are two versions](#why-there-are-two-versions)). In both versions, every TF-IDF linear model has a higher cross-validated macro F1 than the fine-tuned multilingual DistilBERT.

## Repository layout

| Path | Contents |
| --- | --- |
| `scripts/download_dataset.ipynb` | Downloads the Kosovo News Articles Dataset from Kaggle into `data/kosovo_news.csv`. |
| `notebooks/00_preprocess.ipynb` | Cleans the raw corpus and writes `data/preprocessed_kosovo_news.csv`. |
| `notebooks/01_category_detection.ipynb` | Topic classification: TF-IDF baselines and XLM-RoBERTa. |
| `notebooks/03_sarcasm_with_annotation/` | Sarcasm pipelines v1 and v2 (see the tables below). |
| `scripts/03b_flossk_historical_sources_utils.py` | v1: keyword search in the FLOSSK newspaper archive. |
| `scripts/flossk_fulltext_v2.py` | v2: samples newspaper issues, downloads the PDFs and rebuilds full-text passages. |
| `scripts/label_sarcasm_claude.py` | v2: annotation prompt, JSON schema and labeling loop for the Claude API. |
| `scripts/label_sarcasm_claude_subscription.py` | v2: the same prompt and schema through Claude Code headless mode (`claude -p`). |
| `scripts/run_labeling_subscription.sh`, `scripts/labeling_status.sh` | v2: restart wrapper and status check for long labeling runs. |
| `scripts/leaderboard.py` | Results table shown in the modeling notebooks. |
| `data/` | The labeled sarcasm datasets and the human validation labels (see [Data](#data)), stored with Git LFS. |
| `document/` | The thesis document (Albanian), stored with Git LFS. |
| `requirements.txt`, `.env.example` | Python dependencies and the names of the settings the code reads. |
| `LICENSE` | MIT License for the code. |

`models/` and every other file under `data/` are created locally and are not part of the repository.

## Pipelines

### Shared steps

| Order | Notebook | What it does | Output |
| --- | --- | --- | --- |
| 1 | `scripts/download_dataset.ipynb` | Downloads the corpus with `kagglehub` | `data/kosovo_news.csv` |
| 2 | `notebooks/00_preprocess.ipynb` | Drops rows with missing values and exact duplicates, removes unused columns, builds `text` from title and content, lowercases, removes URLs, collapses whitespace | `data/preprocessed_kosovo_news.csv` |
| 3 | `notebooks/01_category_detection.ipynb` | Topic classification experiments | results in the notebook |

### Sarcasm v1 (thesis)

| Order | Notebook | What it does | Output in `data/` |
| --- | --- | --- | --- |
| 1 | `03a_sarcasm_prepare_dataset.ipynb` | Labels news articles with an OpenAI model (set by `OPENAI_MODEL`, code default `gpt-4.1-nano`). Resume-friendly. | `preprocessed_kosovo_news_with_is_sarcasm_v1.csv` |
| 2 | `03b_flossk_historical_sources_sync.ipynb` | Searches the FLOSSK newspaper archive for irony-related words and for neutral topic words; a snippet found by an irony word is labeled sarcastic | `sarcasm_flossk_historic_bootstrap.csv`, `flossk_books_catalog.csv` |
| 3 | `03c_merge_and_rebalance_dataset.ipynb` | Merges both sources, removes duplicate texts, balances the classes 50/50 | `preprocessed_kosovo_news_with_is_sarcasm.csv` |
| 4 | `03d_sarcasm_models_and_evaluation.ipynb` | TF-IDF models and DistilBERT, 5-fold stratified cross-validation | `sarcasm_balanced_predictions_v1.csv` |

### Sarcasm v2 (rebuilt dataset)

The letter in the file name is not the run order. Run the notebooks in this order:

| Order | Notebook | What it does | Output in `data/` |
| --- | --- | --- | --- |
| 1 | `03a_sarcasm_prepare_dataset_v2.ipynb` | Draws a random sample of 120,000 preprocessed articles (seed 42) | `news_sample_v2.csv` |
| 2 | `03b_flossk_fulltext_v2.ipynb` | Samples 100 issues of the newspaper *Bujku* at random, downloads the PDFs and rebuilds passages from the OCR text layer. No keyword search. | `flossk_issues_v2.csv`, `flossk_passages_v2.csv`, `flossk_pdfs_v2/` |
| 3 | `03e_label_with_claude_subscription_v2.ipynb` | Labels the news sample and the FLOSSK passages with the same prompt (Claude Sonnet 5.5, effort `medium`) | `preprocessed_kosovo_news_with_is_sarcasm_v2_claude_subscription.csv`, `flossk_passages_v2_labeled_claude_subscription.csv` |
| 4 | `03c_merge_and_rebalance_dataset_v2.ipynb` | Merges, removes duplicates, holds out the test set, balances within each source | `sarcasm_dataset_v2_balanced.csv`, `sarcasm_dataset_v2_test_natural.csv` |
| 5 | `03d_sarcasm_models_and_evaluation_v2.ipynb` | The v1 models plus two shortcut baselines, 5-fold CV and the held-out test set | `sarcasm_v2_results.json`, `sarcasm_v2_predictions_oof.csv`, `sarcasm_v2_predictions_test.csv` |

Notes on the v2 labeling:

- `03a_sarcasm_prepare_dataset_v2.ipynb` and `03b_flossk_fulltext_v2.ipynb` also contain a labeling cell that calls the Claude API (`scripts/label_sarcasm_claude.py`, needs `ANTHROPIC_API_KEY`). The labels behind the reported v2 numbers were produced in step 3, through Claude Code headless mode on a subscription. Both routes share the prompt and the JSON schema.
- Step 3 needs [Claude Code](https://claude.com/claude-code) installed and logged in. The first code cell of the notebook sets `CLAUDE_CONFIG_DIR` to a second login on the author's machine; change or remove that line for your own setup.
- For long runs, `scripts/run_labeling_subscription.sh` restarts the labeling script after a usage limit or a lost connection, and `scripts/labeling_status.sh` prints the progress.

### Why there are two versions

| | v1 | v2 |
| --- | --- | --- |
| News articles | the first 120,000 rows of the preprocessed file, in file order | a random sample of 120,000 rows, seed 42 |
| News labels | OpenAI model, text truncated | Claude Sonnet 5.5, full text, the sarcastic sentences returned verbatim |
| Historical newspapers | search snippets; a snippet with an irony word is sarcastic | full-text passages from randomly sampled issues, labeled with the same prompt as the news |
| Balancing | 50/50 over the whole set | 50/50 within each news outlet and within FLOSSK |
| Duplicate texts with conflicting labels | one copy kept, as sarcastic | dropped |
| Test set | none (5-fold CV only) | 20% of every group (each news outlet, and FLOSSK) and label, held out before balancing |

In v1, 600 of the 1,366 sarcastic texts but only 7 of the 1,366 non-sarcastic texts come from the historical newspapers, so the source of a text says a lot about its label. v2 balances inside each news outlet and inside FLOSSK, so the source alone no longer predicts the label, and it reports the results on a test set with the natural share of sarcasm.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Open the notebooks with Jupyter or VS Code and select the `.venv` interpreter as the kernel. Keep the working directory at the notebook's own folder (the default in both tools): several notebooks build their paths relative to it.

Settings and API keys are read from a `.env` file in the repository root. Copy `.env.example` to `.env` and fill in what you need. Never commit `.env`.

| Variable | Needed for |
| --- | --- |
| `OPENAI_API_KEY` | v1 labeling (`03a_sarcasm_prepare_dataset.ipynb`) |
| `ANTHROPIC_API_KEY` | v2 labeling through the API (`scripts/label_sarcasm_claude.py`); not needed for the subscription route |
| `HF_TOKEN` | optional; `01_category_detection.ipynb` passes it to Hugging Face when it downloads XLM-RoBERTa |

The thesis document and the data files are stored with [Git LFS](https://git-lfs.com/). Install Git LFS before cloning if you need them.

## Data

### Files in this repository

The labeled sarcasm datasets are in `data/`:

| File | Contents | Rows |
| --- | --- | ---: |
| `sarcasm_dataset_v2_balanced.csv` | v2 balanced set used for cross-validation, 8,320 texts per class | 16,640 |
| `sarcasm_dataset_v2_test_natural.csv` | v2 held-out test set at the natural sarcasm rate | 27,087 |
| `preprocessed_kosovo_news_with_is_sarcasm_v2_claude_subscription.csv` | v2: every labeled news article, with the sentences the model marked as sarcastic | 120,000 |
| `flossk_passages_v2_labeled_claude_subscription.csv` | v2: every labeled FLOSSK passage, with its PDF file and page | 15,522 |
| `preprocessed_kosovo_news_with_is_sarcasm.csv` | v1 (thesis) final dataset, 1,366 texts per class | 2,732 |

The two v2 dataset files are built from the two labeled v2 files by `03c_merge_and_rebalance_dataset_v2.ipynb`. The `uid` column links them: `news:<article_id>` or `flossk:<passage_id>`.

`data/human_validation/` holds human labels for a sample of the v2 test set. The `uid` column matches the test set.

| File | Contents | Texts |
| --- | --- | ---: |
| `human_labels_v2.csv` | first annotator (the author); the model label was hidden until the human label was set | 200 |
| `human_labels_v2_annotator2.csv` | second annotator (a volunteer); no model label was shown | 50 |
| `human_labels_v2_annotator2_review.json` | second annotator, second round with the model label visible | 50 |
| `human_labels_v2_annotator3.csv` | third volunteer, who labeled together with the first annotator with the model label visible; not an independent judgment | 50 |

The second and the third annotator labeled the same 50 texts, drawn from the 200.

### Sources and how to rebuild the rest

The raw corpus, the preprocessed corpus and the FLOSSK PDF files are not included.

| Source | Used for | How to get it |
| --- | --- | --- |
| [Kosovo News Articles Dataset](https://www.kaggle.com/datasets/gentrexha/kosovo-news-articles-dataset) (Kaggle, `gentrexha`) | topic classification, sarcasm v1 and v2 | `scripts/download_dataset.ipynb` |
| [FLOSSK digitized newspaper archive](https://books.flossk.org/gazetat/) (*Rilindja*, *Bujku*) | sarcasm v1 (search snippets) and v2 (full-text passages) | `03b_flossk_historical_sources_sync.ipynb`, `03b_flossk_fulltext_v2.ipynb` |

Two releases of the Kaggle corpus were used:

| Release | Raw rows | After preprocessing | Used for |
| --- | ---: | ---: | --- |
| 4 | 2,593,450 | 1,455,862 | thesis: topic classification and sarcasm v1 |
| 6 | 5,283,840 | 4,162,257 | sarcasm v2 |

`scripts/download_dataset.ipynb` downloads the latest release. For release 4, set `DATASET_ID` in that notebook to `gentrexha/kosovo-news-articles-dataset/versions/4`.

`notebooks/00_preprocess.ipynb` in the current revision shows the run on release 6 and writes the columns `category`, `source` and `text`. The run on release 4 produced the thesis numbers and kept the `content` column that `03a_sarcasm_prepare_dataset.ipynb` reads. It is in the Git history:

```bash
git show 9acbe5f:notebooks/00_preprocess.ipynb > 00_preprocess_release4.ipynb
```

When v2 was built, the search form of the FLOSSK archive that v1 relied on no longer returned results (see `03b_flossk_fulltext_v2.ipynb`).

## Results

### Topic classification

Release 4 of the corpus: 1,455,862 articles after preprocessing. Two label settings, each keeping the classes with at least 50 examples:

| Setting | Classes before | Classes after | Rows |
| --- | ---: | ---: | ---: |
| Multi-category (each category combination is one class) | 1,235 | 274 | 1,449,457 |
| Primary category (one category per article) | 252 | 181 | 1,454,658 |

The classical models use TF-IDF features (10,000 features, unigrams and bigrams) and 5-fold stratified cross-validation. XLM-RoBERTa (`xlm-roberta-base`) was trained once on a subset of 50,000 training and 10,000 validation examples, so its row is not a like-for-like comparison.

| Setting | Model | Accuracy | Weighted F1 |
| --- | --- | ---: | ---: |
| Primary (181 classes) | LinearSVC | **0.7237** | **0.6994** |
| Primary (181 classes) | SGD logistic regression | 0.6558 | 0.6044 |
| Primary (181 classes) | XLM-RoBERTa (subset) | 0.6061 | 0.5570 |
| Primary (181 classes) | MultinomialNB | 0.5407 | 0.5229 |
| Multi (274 classes) | LinearSVC | **0.6975** | **0.6682** |
| Multi (274 classes) | SGD logistic regression | 0.6258 | 0.5681 |
| Multi (274 classes) | XLM-RoBERTa (subset) | 0.5619 | 0.4970 |
| Multi (274 classes) | MultinomialNB | 0.5210 | 0.4912 |

### Sarcasm v1

Dataset: 120,000 news articles labeled by the OpenAI model (766 sarcastic, 119,234 not) and 1,200 FLOSSK snippets (600 per label). After merging, removing duplicates and balancing: 2,732 texts, 1,366 per class.

5-fold stratified cross-validation, the same folds for every model, TF-IDF fitted on the training folds only. Mean ± standard deviation over the folds:

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| LinearSVC | **0.8305 ± 0.0048** | **0.8325 ± 0.0044** | **0.8305 ± 0.0047** | **0.8303 ± 0.0048** |
| MultinomialNB | 0.8133 ± 0.0070 | 0.8137 ± 0.0073 | 0.8133 ± 0.0070 | 0.8133 ± 0.0070 |
| LogisticRegression | 0.8130 ± 0.0058 | 0.8171 ± 0.0054 | 0.8130 ± 0.0057 | 0.8123 ± 0.0059 |
| DistilBERT multilingual | 0.7972 ± 0.0074 | 0.7986 ± 0.0081 | 0.7972 ± 0.0074 | 0.7970 ± 0.0073 |

### Sarcasm v2

Dataset: 120,000 news articles from 16 outlets (9,091 labeled sarcastic) and 15,522 FLOSSK passages (1,339 labeled sarcastic). After removing duplicates, 27,087 texts were held out as the test set (sarcasm rate 0.0769). The balanced set built from the rest has 16,640 texts, 8,320 per class.

5-fold cross-validation on the balanced set, folds stratified by source and label. Mean ± standard deviation over the folds:

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| LogisticRegression | **0.7515 ± 0.0061** | **0.7518 ± 0.0061** | **0.7515 ± 0.0061** | **0.7514 ± 0.0062** |
| LinearSVC | 0.7285 ± 0.0041 | 0.7286 ± 0.0040 | 0.7285 ± 0.0041 | 0.7285 ± 0.0041 |
| MultinomialNB | 0.7273 ± 0.0049 | 0.7281 ± 0.0051 | 0.7273 ± 0.0049 | 0.7271 ± 0.0048 |
| DistilBERT multilingual | 0.7071 ± 0.0077 | 0.7091 ± 0.0078 | 0.7071 ± 0.0077 | 0.7064 ± 0.0078 |
| Length only (baseline) | 0.6011 ± 0.0050 | 0.6013 ± 0.0051 | 0.6011 ± 0.0050 | 0.6009 ± 0.0050 |
| Irony keyword rule (baseline) | 0.5429 ± 0.0031 | 0.7061 ± 0.0154 | 0.5429 ± 0.0032 | 0.4301 ± 0.0050 |

Held-out test set at the natural rate (27,087 texts, 2,082 sarcastic). Scores are for the sarcastic class; AP is average precision:

| Model | Precision | Recall | F1 | AP |
| --- | ---: | ---: | ---: | ---: |
| LogisticRegression | 0.2336 | 0.7459 | **0.3558** | **0.4174** |
| LinearSVC | 0.2092 | 0.7387 | 0.3261 | 0.3863 |
| MultinomialNB | 0.1854 | 0.7469 | 0.2971 | 0.3538 |
| DistilBERT multilingual | 0.1992 | 0.6854 | 0.3086 | 0.2624 |
| Length only (baseline) | 0.1240 | 0.6047 | 0.2057 | 0.1604 |
| Irony keyword rule (baseline) | 0.4355 | 0.0989 | 0.1613 | 0.1123 |

The keyword rule gives a 0/1 score, so its AP is not comparable with the other rows. All numbers, including the confusion matrices, the results per source and the McNemar tests, are saved by `03d_sarcasm_models_and_evaluation_v2.ipynb` and shown in its output cells.

## Limitations

- All sarcasm labels used for training and evaluation come from language models (v1: OpenAI, v2: Claude). Human labels exist only for a sample of 200 texts of the v2 test set (`data/human_validation/`); they were collected to check the model labels.
- The v1 labels of the historical snippets are keyword heuristics, not annotations.
- No hyperparameter search was run; every model uses library defaults or one fixed setting.
- XLM-RoBERTa was trained on a subset with a single split, while the classical topic models use the full data with 5-fold cross-validation.
- On the v2 test set, the best model reaches a precision of 0.2336 for the sarcastic class: most of the texts it flags are not labeled sarcastic.

## Citation

This repository accompanies the master's thesis:

> Blerona Idrizi, *"Detektimi i sarkazmës dhe klasifikimi i artikujve të lajmeve sipas kategorive në 'Albanian News Dataset' duke përdorur Transformer Models"* (Sarcasm Detection and News Article Category Classification in the Albanian News Dataset using Transformer Models), Master's thesis, Faculty of Electrical and Computer Engineering, University of Prishtina, 2026.

```bibtex
@mastersthesis{idrizi2026sarcasm,
  author = {Idrizi, Blerona},
  title  = {Detektimi i sarkazm{\"e}s dhe klasifikimi i artikujve t{\"e} lajmeve sipas kategorive n{\"e} "Albanian News Dataset" duke p{\"e}rdorur Transformer Models},
  school = {University of Prishtina, Faculty of Electrical and Computer Engineering},
  year   = {2026}
}
```

## Licence

The code in this repository (notebooks and scripts) is released under the MIT License, see [LICENSE](LICENSE).

The MIT License does not cover the thesis document under `document/` or the files under `data/`.

The files under `data/` contain text from two sources:

- news articles from the [Kosovo News Articles Dataset](https://www.kaggle.com/datasets/gentrexha/kosovo-news-articles-dataset) by Gent Rexha (its current title on Kaggle is "Albanian News Articles Dataset"), shared on Kaggle under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/);
- passages from the [FLOSSK digitized newspaper archive](https://books.flossk.org/gazetat/), whose website is marked [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

The selection, the preprocessing and the labels in these files are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Rights holders who want a text removed can open an issue in this repository.

## Acknowledgements

- [Kosovo News Articles Dataset](https://www.kaggle.com/datasets/gentrexha/kosovo-news-articles-dataset) by Gent Rexha (Kaggle).
- [FLOSSK](https://flossk.org/) for the digitized archive of historical Albanian-language newspapers.
