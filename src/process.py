from datasets import load_dataset, ClassLabel, DatasetDict, Dataset
from transformers import AutoTokenizer,AutoModel
import config

SEP="_!_"

def read_file(path):
    texts,labels=[],[]
    with open(path,encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line:
                continue

            parts = line.split(SEP,4)
            if len(line)<4:
                continue

            code=parts[1].strip()
            text=parts[3].strip()

            if not code.isdigit() or not text:
                continue

            code=int(code)
            if code not in config.LABEL2ID:
                continue
            texts.append(text)
            labels.append(config.LABEL2ID[code])
    return texts,labels

def process():
    train_texts, train_labels = read_file(config.RAW_DIR / 'train_3k.txt')
    dev_texts, dev_labels = read_file(config.RAW_DIR / 'dev_1k.txt')
    test_texts, test_labels = read_file(config.RAW_DIR / 'test_1k.txt')

    dataset_dict = DatasetDict({"train": Dataset.from_dict({"texts": train_texts, "labels": train_labels}),
                                "validation": Dataset.from_dict({"texts": dev_texts, "labels": dev_labels}),
                                "test": Dataset.from_dict({"texts": test_texts, "labels": test_labels}),
                                })
    print(dataset_dict)

    tokenizer=AutoTokenizer.from_pretrained(config.PRETRAINED_DIR/'bert-base-chinese')
    def batch_encode(batch):
        inputs=tokenizer(batch['texts'],padding='max_length',truncation=True,max_length=config.SEQ_LEN)
        return inputs

    dataset_dict=dataset_dict.map(batch_encode, batched=True,remove_columns=['texts'])
    print(dataset_dict)
    dataset_dict.save_to_disk(config.PROCESSED_DIR)
    print("数据处理完成")

if __name__ == "__main__":
    process()






