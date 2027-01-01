from pathlib import Path
import json

ROOT_DIR=Path(__file__).parent.parent

RAW_DIR=ROOT_DIR/'data'/'raw'

PROCESSED_DIR=ROOT_DIR/'data'/'processed'
PRETRAINED_DIR=ROOT_DIR/'pretrained'
BERT_DIR=PRETRAINED_DIR/'bert-base-chinese'
MODEL_DIR=ROOT_DIR/'model'
MODEL_DIR.mkdir(parents=True, exist_ok=True)


PARAMS_FILE=Path(__file__).parent/'params.json'
with open(PARAMS_FILE,'r',encoding='utf-8') as f:
    PARAMS=json.load(f)

SEQ_LEN=PARAMS['seq_len']
BATCH_SIZE=PARAMS['batch_size']
LEARNING_RATE=PARAMS['learning_rate']
DROPOUT=PARAMS['dropout']
NUM_LABELS=PARAMS['num_labels']
EPOCHS=PARAMS['epochs']
WEIGHT_DECAY=PARAMS['weight_decay']
SEED=PARAMS['seed']
WARMUP_RATIO=PARAMS['warmup_ratio']
PATIENCE=PARAMS['patience']

LABEL2ID = {
    100: 0,   # news_story
    101: 1,   # news_culture
    102: 2,   # news_entertainment
    103: 3,   # news_sports
    104: 4,   # news_finance
    106: 5,   # news_house
    107: 6,   # news_car
    108: 7,   # news_edu
    109: 8,   # news_tech
    110: 9,   # news_military
    112: 10,  # news_travel
    113: 11,  # news_world
    114: 12,  # stock
    115: 13,  # news_agriculture
    116: 14,  # news_game
}
CLASS_NAMES = [
    'news_story',          # 0  100
    'news_culture',        # 1  101
    'news_entertainment',  # 2  102
    'news_sports',         # 3  103
    'news_finance',        # 4  104
    'news_house',          # 5  106
    'news_car',            # 6  107
    'news_edu',            # 7  108
    'news_tech',           # 8  109
    'news_military',       # 9  110
    'news_travel',         # 10 112
    'news_world',          # 11 113
    'stock',               # 12 114
    'news_agriculture',    # 13 115
    'news_game',           # 14 116
]
