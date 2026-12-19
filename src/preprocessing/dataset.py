"""Data preprocessing / dataset pipeline (from the experiment notebook).

Converts the public datasets (AG News, MPQA-I, MPQA-P) into the (X, y) format
used by the generative FLAN-T5 classifier, and defines the class label spaces.

Verbatim from the notebook's data-preparation cells so preprocessing is
identical to the reported configuration. See data/README.md for where to place the CSVs.

LABEL VERSIONING (important for reproducibility)
------------------------------------------------
The distributed MPQA-I CSVs use the hyphenated forms ``low-medium`` /
``medium-high``, while the original notebook's ``INTENSITY_CLASSES`` uses the
space-separated forms ``low medium`` / ``medium high``. The original notebook
therefore left 32.5% of training rows unmapped.

Two explicit preprocessing versions are provided; **no experiment result is
silently re-labelled**:

  * ``original_mapping``    (default) - byte-for-byte the original notebook behaviour.
    This is the version used by every reported MPQA-I result, including RASA,
    Uniform treatment and the zero-entropy fallback. Keep it as the
    default so historical numbers remain reproducible.
  * ``normalized_mapping`` - applies ``normalize_intensity_label`` (hyphen ->
    space, lowercase, whitespace collapse) before mapping. This is a separate
    preprocessing version that is not used by any reported result. It must not
    be merged with or reported as a replication of default runs.

See DATA.md and docs/experiments.md for the per-experiment version mapping.
"""
import functools, random, time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ---- configuration (mirrors notebook cell 0; override at runtime) ----
DATASET_NAME = "MPQA-I"
AFL_APPROACH = "FINE-TUNING"
SEED = 0
TYPE_IDS = ['agreement', 'argue', 'intention', 'sentiment']
POLARITY_IDS = ['negative', 'positive']
INTENSITY_IDS = ['slight', 'low', 'medium', 'high', 'extreme']
AGNEWS_IDS = ['world', 'sports', 'business', 'science']
AMZN_IDS = ['1', '2', '3', '4', '5']

# Dataset paths: set these to where you placed the CSVs (see data/README.md).
mpqa_t_train_link = "data/MPQA-T/train.csv"
mpqa_t_val_link   = "data/MPQA-T/val.csv"
mpqa_t_test_link  = "data/MPQA-T/test.csv"
mpqa_p_train_link = "data/MPQA-P/train.csv"
mpqa_p_val_link   = "data/MPQA-P/val.csv"
mpqa_p_test_link  = "data/MPQA-P/test.csv"
mpqa_i_train_link = "data/MPQA-I/train.csv"
mpqa_i_val_link   = "data/MPQA-I/val.csv"
mpqa_i_test_link  = "data/MPQA-I/test.csv"
agnews_trainval_link = "data/AGNEWS/train.csv"
agnews_test_link     = "data/AGNEWS/test.csv"
amzn_train_link = "data/AMAZON_REVIEWS/train.csv"
amzn_val_link   = "data/AMAZON_REVIEWS/val.csv"
amzn_test_link  = "data/AMAZON_REVIEWS/test.csv"


@functools.cache
def pd_read_csv(link):
    if link.startswith("http://") or link.startswith("https://"):
        t = 15
        while True:
            try:
                return pd.read_csv(link)
            except Exception as e:
                print("Unsuccessful attempt to download %s. Waiting for %ss." % (link, t))
                time.sleep(t)
                t = int(t * (random.random() + 1))
    return pd.read_csv(link)


TYPE_CLASSES = ['agreement', 'arguing', 'intention', 'sentiment']
POLARITY_CLASSES = ['negative', 'positive']
INTENSITY_CLASSES = ['low', 'low medium', 'medium', 'medium high', 'high']
AGNEWS_CLASSES = [1, 2, 3, 4]
AMZN_CLASSES = [1, 2, 3, 4, 5]

# 'original_mapping' = original notebook behaviour (default, used by the reported runs).
# 'normalized_mapping' = canonicalised label mapping (alternative preprocessing).
MPQA_I_LABEL_VERSION = "original_mapping"
VALID_MPQA_I_LABEL_VERSIONS = ("original_mapping", "normalized_mapping")


def normalize_intensity_label(label):
    """Canonicalise an MPQA-I class string: hyphen -> space, lower, collapse ws."""
    return " ".join(str(label).strip().lower().replace("-", " ").split())


def set_mpqa_i_label_version(version):
    """Select the preprocessing version explicitly; returns the selected value."""
    if version not in VALID_MPQA_I_LABEL_VERSIONS:
        raise ValueError("Unknown MPQA-I label version: %r" % version)
    global MPQA_I_LABEL_VERSION
    MPQA_I_LABEL_VERSION = version
    return MPQA_I_LABEL_VERSION


NUM_TYPE_CLASSES = len(TYPE_CLASSES)
NUM_POLARITY_CLASSES = len(POLARITY_CLASSES)
NUM_INTENSITY_CLASSES = 5
NUM_INTENSITY_UNITS = 3
NUM_AGNEWS_CLASSES = len(AGNEWS_CLASSES)
NUM_AMZN_CLASSES = len(AMZN_CLASSES)

if DATASET_NAME == 'MPQA-T':
    CLASSES = TYPE_CLASSES
    NUM_CLASSES = NUM_TYPE_CLASSES
    CLASS_IDS = TYPE_IDS
elif DATASET_NAME == 'MPQA-P':
    CLASSES = POLARITY_CLASSES
    NUM_CLASSES = NUM_POLARITY_CLASSES
    CLASS_IDS = POLARITY_IDS
elif DATASET_NAME == 'MPQA-I':
    CLASSES = INTENSITY_CLASSES
    NUM_CLASSES = NUM_INTENSITY_CLASSES
    CLASS_IDS = INTENSITY_IDS
elif DATASET_NAME == 'AGNEWS':
    CLASSES = AGNEWS_CLASSES
    NUM_CLASSES = NUM_AGNEWS_CLASSES
    CLASS_IDS = AGNEWS_IDS
elif DATASET_NAME.startswith('AMZN'):
    CLASSES = AMZN_CLASSES
    NUM_CLASSES = NUM_AMZN_CLASSES
    CLASS_IDS = AMZN_IDS
else:
    CLASSES = []
    NUM_CLASSES = 0
    CLASS_IDS = []

type_classname2classindex = {
    'agreement': 0,
    'arguing':   1,
    'intention': 2,
    'sentiment': 3,
}
type_classname2classid = {
    'agreement': TYPE_IDS[0],
    'arguing':   TYPE_IDS[1],
    'intention': TYPE_IDS[2],
    'sentiment': TYPE_IDS[3],
}
type_classid2classname = {v:k for k, v in type_classname2classid.items()}
type_classid2classindex = {type_classname2classid[k]:v for k, v in type_classname2classindex.items()}

polarity_classname2classindex = {
    'negative': 0,
    'positive': 1,
}
polarity_classname2classid = {
    'negative': POLARITY_IDS[0],
    'positive': POLARITY_IDS[1],
}
polarity_classid2classname = {v:k for k, v in polarity_classname2classid.items()}
polarity_classid2classindex = {polarity_classname2classid[k]:v for k, v in polarity_classname2classindex.items()}

intensity_classname2classindices = {
    'low':        [0],
    'low medium': [0, 1],
    'medium':        [1],
    'medium high':   [1, 2],
    'high':             [2],
}
intensity_classname2classid = {
    'low':         INTENSITY_IDS[0],
    'low medium':  INTENSITY_IDS[1],
    'medium':      INTENSITY_IDS[2],
    'medium high': INTENSITY_IDS[3],
    'high':        INTENSITY_IDS[4],
}
intensity_classid2classname = {v:k for k, v in intensity_classname2classid.items()}
intensity_classid2classindices = {intensity_classname2classid[k]:v for k, v in intensity_classname2classindices.items()}

agnews_classname2classindex = {
    1: 0,
    2: 1,
    3: 2,
    4: 3,
}         # class name -> integer index
agnews_classname2classid = {
    1: AGNEWS_IDS[0],
    2: AGNEWS_IDS[1],
    3: AGNEWS_IDS[2],
    4: AGNEWS_IDS[3],
}         # class name -> text label
agnews_classid2classname = {v:k for k, v in agnews_classname2classid.items()}
agnews_classid2classindex = {agnews_classname2classid[k]:v for k, v in agnews_classname2classindex.items()}

amzn_classname2classindex = {
    1: 0,
    2: 1,
    3: 2,
    4: 3,
    5: 4,
}
amzn_classname2classid = {
    1: AMZN_IDS[0],
    2: AMZN_IDS[1],
    3: AMZN_IDS[2],
    4: AMZN_IDS[3],
    5: AMZN_IDS[4],
}
amzn_classid2classname = {v:k for k, v in amzn_classname2classid.items()}
amzn_classid2classindex = {amzn_classname2classid[k]:v for k, v in amzn_classname2classindex.items()}

def count_labels(Y=None, Y_train=None, Y_val=None, Y_test=None):

    if Y==None:

        count_dict = {}
        for y in Y_train:
            count_dict[y] = count_dict.get(y, 0) + 1
        print('Train Labels distribution:', count_dict)

        count_dict = {}
        for y in Y_val:
            count_dict[y] = count_dict.get(y, 0) + 1
        print('Validation Labels distribution:', count_dict)

        count_dict = {}
        for y in Y_test:
            count_dict[y] = count_dict.get(y, 0) + 1
        print('Test Labels distribution:', count_dict)

        Y = Y_train + Y_val + Y_test

    count_dict = {}
    for y in Y:
        count_dict[y] = count_dict.get(y, 0) + 1
    print('Labels distribution:', count_dict)

def decompose_mpqa(dataset, label_version=None):
    """Convert an MPQA dataframe to (X, y) using an explicit label version.

    ``label_version=None`` uses the module-level ``MPQA_I_LABEL_VERSION``
    (default ``original_mapping``). This branch is the original notebook code,
    preserved verbatim; the normalized_mapping branch ONLY adds label canonicalisation.
    """
    version = MPQA_I_LABEL_VERSION if label_version is None else label_version
    if version not in VALID_MPQA_I_LABEL_VERSIONS:
        raise ValueError("Unknown MPQA-I label version: %r" % version)
    if AFL_APPROACH == "FINE-TUNING":
        X = [str(i).replace('\n', ' ').replace('\r', ' ').strip().strip('"').strip("'").strip() for i in dataset.input]
    elif AFL_APPROACH == "IN-CONTEXT":
        cleaned_inputs = [str(i).replace('\n', ' ').replace('\r', ' ').strip().strip('"').strip("'").strip() for i in dataset.input]
        X = ['{ ' + f'{" ".join(x.splitlines())}' + ' } :' for x in cleaned_inputs]

    if DATASET_NAME == 'MPQA-T':
        y = [i.replace(TYPE_CLASSES[0], TYPE_IDS[0]) \
              .replace(TYPE_CLASSES[1], TYPE_IDS[1]) \
              .replace(TYPE_CLASSES[2], TYPE_IDS[2]) \
              .replace(TYPE_CLASSES[3], TYPE_IDS[3]) for i in dataset.output]
    elif DATASET_NAME == 'MPQA-P':
        y = [i.replace(POLARITY_CLASSES[0], POLARITY_IDS[0]) \
              .replace(POLARITY_CLASSES[1], POLARITY_IDS[1]) for i in dataset.output]
    elif DATASET_NAME == 'MPQA-I':
        if version == 'original_mapping':
            # Original notebook behaviour; DO NOT change. Hyphenated compound
            # labels remain unmapped (a documented limitation of reported runs).
            y = [('!'+str(i)+'!').replace('!'+INTENSITY_CLASSES[0]+'!', INTENSITY_IDS[0]) \
                            .replace('!'+INTENSITY_CLASSES[1]+'!', INTENSITY_IDS[1]) \
                            .replace('!'+INTENSITY_CLASSES[2]+'!', INTENSITY_IDS[2]) \
                            .replace('!'+INTENSITY_CLASSES[3]+'!', INTENSITY_IDS[3]) \
                            .replace('!'+INTENSITY_CLASSES[4]+'!', INTENSITY_IDS[4]) for i in dataset.output]
        else:
            # Canonicalise first, then map. This is an alternative to the
            # reported experiment; results from this branch are not comparable
            # with the original numbers without a fresh run.
            mapped = {
                normalize_intensity_label(name): INTENSITY_IDS[k]
                for k, name in enumerate(INTENSITY_CLASSES)
            }
            y = [mapped.get(normalize_intensity_label(i), str(i)) for i in dataset.output]
    return X, y

def decompose_agnews(dataset):
    X = []

    for title, desc in zip(dataset.Title, dataset.Description):
        title = "" if pd.isna(title) else str(title).strip()
        desc = "" if pd.isna(desc) else str(desc).strip()

        if title:
            text = f"{title} | {desc}"
        else:
            text = desc

        if AFL_APPROACH == "FINE-TUNING":
            X.append(text)
        elif AFL_APPROACH == "IN-CONTEXT":
            X.append("{ " + " ".join(text.splitlines()) + " } :")

    y = [AGNEWS_IDS[i-1] for i in dataset['Class Index']]
    return X, y

def decompose_amzn(dataset, filter_lang='en'):
    X = []
    y = []
    for title, body, lang, stars in zip(dataset.review_title, dataset.review_body, dataset.language, dataset.stars):
        if lang == filter_lang:
            if AFL_APPROACH == "FINE-TUNING":
                X = X + [f'{title} | {body}'[:900]]   # cap text at 900 chars to avoid OOM
            elif AFL_APPROACH == "IN-CONTEXT":
                X = X + ['{ ' + f'{" ".join(title.splitlines())} | {" ".join(body.splitlines())}'[:900] + ' } :']
            y = y + [AMZN_IDS[stars-1]]    # map star rating to class ID
    return X, y

def fetch_dataset(dataset_name=DATASET_NAME, fold=0, show_counter=False, label_version=None):

    if dataset_name.startswith('MPQA-'):

        if dataset_name == 'MPQA-T':
            trainset = pd_read_csv(mpqa_t_train_link)
            valset   = pd_read_csv(mpqa_t_val_link)
            testset  = pd_read_csv(mpqa_t_test_link)
        elif dataset_name == 'MPQA-P':
            trainset = pd_read_csv(mpqa_p_train_link)
            valset   = pd_read_csv(mpqa_p_val_link)
            testset  = pd_read_csv(mpqa_p_test_link)
        elif dataset_name == 'MPQA-I':
            trainset = pd_read_csv(mpqa_i_train_link)
            valset   = pd_read_csv(mpqa_i_val_link)
            testset  = pd_read_csv(mpqa_i_test_link)

        X_train, y_train = decompose_mpqa(trainset, label_version=label_version)
        X_val,   y_val   = decompose_mpqa(valset, label_version=label_version)
        X_test,  y_test  = decompose_mpqa(testset, label_version=label_version)

        if show_counter == True:
            count_labels(Y_train=y_train, Y_val=y_val, Y_test=y_test)

    elif dataset_name == 'AGNEWS':

        trainvalset = pd_read_csv(agnews_trainval_link)
        testset     = pd_read_csv(agnews_test_link)

        X_train_val, y_train_val = decompose_agnews(trainvalset)
        X_test,      y_test      = decompose_agnews(testset)

        X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=1200, shuffle=True, stratify=y_train_val, random_state=SEED)

        if show_counter == True:
            count_labels(Y_train=y_train, Y_val=y_val, Y_test=y_test)

    elif dataset_name.startswith('AMZN'):

        filter_lang = dataset_name[-2:].lower()

        trainset = pd_read_csv(amzn_train_link)
        valset   = pd_read_csv(amzn_val_link)
        testset  = pd_read_csv(amzn_test_link)

        X_train, y_train = decompose_amzn(trainset, filter_lang)
        X_val,   y_val   = decompose_amzn(valset,   filter_lang)
        X_test,  y_test  = decompose_amzn(testset,  filter_lang)

        if len(X_val) > 1200:
           _, X_val, _, y_val = train_test_split(
               X_val,
               y_val,
               test_size=1200,
               shuffle=True,
               stratify=y_val,
               random_state=SEED
         )
        elif len(X_val) < 1200:
            raise ValueError(
                f"Amazon validation set has only {len(X_val)} rows, fewer than the 1200 required by the study"
        )
        if show_counter == True:
            count_labels(Y_train=y_train, Y_val=y_val, Y_test=y_test)

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)
