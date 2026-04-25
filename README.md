# implicit-hate-project

This repository contains the code and data used for a CMPU366 course project on implicit hate speech classification and reasoning. The goal is to evaluate how different models handle high-level hate categories (Stage 1) and whether they generalize to context-dependent forms such as irony (Stage 2).

-----------------------------

This folder includes:

* `project_implicit_hate.py`  
  The main script implementing:
  * Data loading for Stage 1 and Stage 2 posts  
  * Label encoding for `explicit_hate`, `implicit_hate`, and `not_hate`  
  * A small end-to-end demo pipeline  
  * TF-IDF + Logistic Regression baseline  
  * Transformer fine-tuning (BERT, RoBERTa, XLNet)  
  * Stage-2 irony diagnostic evaluation  
  * Optional LIME explanations

* `implicit-hate-corpus/`  
  This directory contains the dataset used in the project:

  * `implicit_hate_v1_stg1_posts.tsv`  
    High-level annotations with:
    * `post`: the text of the tweet  
    * `class`: {`explicit_hate`, `implicit_hate`, `not_hate`}  

  * `implicit_hate_v1_stg2_posts.tsv`  
    Fine-grained implicit hate annotations with:
    * `post`  
    * `implicit_class`: {`white_grievance`, `incitement`, `inferiority`, `irony`, `stereotypical`, `threatening`, `other`}  
    * `extra_implicit_class`: same set as above or **None**  
    Only entries labeled `irony` are used for the diagnostic subset.

-----------------------------

You can read each file using pandas as follows:

```python
import pandas as pd
df = pd.read_csv("implicit-hate-corpus/implicit_hate_v1_stg1_posts.tsv", delimiter="\t")