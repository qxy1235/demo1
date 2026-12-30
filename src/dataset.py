import config
from  torch.utils.data  import  DataLoader
from datasets import load_from_disk
import torch

def get_dataloader(split='train',seed=config.SEED):
    path=str(config.PROCESSED_DIR/split)
    dataset=load_from_disk(path)
    dataset.set_format(type='torch')
    g=torch.Generator()
    g.manual_seed(seed)
    return DataLoader(dataset=dataset,batch_size=config.BATCH_SIZE,shuffle=(split=='train'),generator=g)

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


