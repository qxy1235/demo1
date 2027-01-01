import torch
from torch.utils.data import DataLoader
from datasets import load_from_disk
from transformers import AutoTokenizer, DataCollatorWithPadding
import config

tokenizer = AutoTokenizer.from_pretrained(config.BERT_DIR)


def get_dataloader(split='train', seed=config.SEED):
    path = str(config.PROCESSED_DIR / split)
    dataset = load_from_disk(path)

    # 动态 padding：每个 batch 只 pad 到该 batch 内最长样本，而不是全局 max_length
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    g = torch.Generator()
    g.manual_seed(seed)

    return DataLoader(
        dataset=dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=(split == 'train'),
        generator=g,
        collate_fn=collator,
    )


if __name__ == '__main__':
    train_dataloader = get_dataloader(split='train')
    test_dataloader = get_dataloader(split='test')
    valid_dataloader = get_dataloader(split='validation')
    print(train_dataloader)
    print(test_dataloader)
    print(valid_dataloader)
    for batch in train_dataloader:
        for k, v in batch.items():
            print(k, v.shape if hasattr(v, 'shape') else v)
        break
