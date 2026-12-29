import config
from  torch.utils.data  import Dataset, DataLoader
from datasets import load_from_disk

def get_dataloader(split='train'):
    path=str(config.PROCESSED_DIR/split)
    dataset=load_from_disk(path)
    dataset.set_format(type='torch')
    return DataLoader(dataset=dataset,batch_size=config.BATCH_SIZE,shuffle=(split=='train'))

if __name__=='__main__':
    train_dataloader=get_dataloader(split='train')
    test_dataloader=get_dataloader(split='test')
    valid_dataloader=get_dataloader(split='validation')
    print(train_dataloader)
    print(test_dataloader)
    print(valid_dataloader)
    for batch in train_dataloader:
        for k,v in batch.items():
            print(k,v)
        break


