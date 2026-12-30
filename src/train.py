import random
import numpy as np
import torch
from torch import nn
import swanlab
import config
from model import NewsClassification
from dataset import get_dataloader
from transformers import get_linear_schedule_with_warmup



def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # cudnn确定性，保证GPU计算固定
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False




def train_one_epoch(model,dataloader,loss_fn,optimizer,scheduler,device):
    total_loss = 0
    correct = 0
    total = 0
    model.train()
    for batch in dataloader:
        inputs={k: v.to(device) for k,v in batch.items()}
        labels=inputs.pop("labels")
        optimizer.zero_grad()
        outputs=model(**inputs)
        loss=loss_fn(outputs,labels)

        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()*labels.size(0)
        pred=torch.argmax(outputs,-1)
        correct+=(pred==labels).sum().item()
        total+=labels.size(0)

    return total_loss/total,correct/total
def evaluate(model,dataloader,loss_fn,device):
    with torch.no_grad():
        total_loss = 0
        correct = 0
        total = 0
        model.eval()
        for batch in dataloader:
            inputs={k: v.to(device) for k,v in batch.items()}
            labels=inputs.pop("labels")
            outputs=model(**inputs)
            loss=loss_fn(outputs,labels)
            total_loss += loss.item()*labels.size(0)
            pred=torch.argmax(outputs,-1)
            correct+=(pred==labels).sum().item()
            total+=labels.size(0)
    return total_loss/total,correct/total
def train():
    set_seed(seed=42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run=swanlab.init(
        project="news_cls",
        experiment_name="final_best_lr2e-5_do0.1_bs32",
        mode="online",
        config={
            "learning_rate": config.LEARNING_RATE,
            "batch_size": config.BATCH_SIZE,
            "epochs": config.EPOCHS, "dropout": config.DROPOUT,
            "model": "bert-base-chinese", "seed": 42, "weight_decay": config.WEIGHT_DECAY, "seq_len": config.SEQ_LEN, "warmup_ratio": 0.1, "early_stop_patience": 3,
        },
    )


    train_dataloader=get_dataloader("train")
    valid_dataloader=get_dataloader("validation")
    model=NewsClassification().to(device)
    loss_fn=nn.CrossEntropyLoss()
    optimizer=torch.optim.AdamW(model.parameters(),lr=config.LEARNING_RATE,weight_decay=config.WEIGHT_DECAY)
    total_steps = len(train_dataloader) * config.EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    counter=0
    patience=3

    best_acc=0.0
    for epoch in range(1,config.EPOCHS+1,1):
        print(f'========== Epoch {epoch} ==========')
        train_loss, train_acc=train_one_epoch(model,train_dataloader,loss_fn,optimizer,scheduler,device)
        valid_loss, valid_acc=evaluate(model,valid_dataloader,loss_fn,device)
        print(f'Epoch {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} '
              f'valid_loss={valid_loss:.4f} valid_acc={valid_acc:.4f}')

        run.log({
            "train/loss": train_loss,
            "train/acc": train_acc,
            "valid/loss": valid_loss,
            "valid/acc": valid_acc,
        }, step=epoch)

        if valid_acc > best_acc:
            best_acc=valid_acc
            torch.save(model.state_dict(),config.MODEL_DIR/'best.pt')
            print("保存模型成功")
        else:
            counter+=1
            print(f"正确率没有提升,早停计数器：{counter}/{patience}")
            if counter>=patience:
                print(f"达到patience,触发早停,停止训练!")
                break


    run.finish()

if __name__=="__main__":
    train()

