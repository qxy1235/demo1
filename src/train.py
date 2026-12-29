import schedule
import torch
from torch import nn
import swanlab
import config
from model import NewsClassification
from dataset import get_dataloader
from transformers import get_linear_schedule_with_warmup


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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run=swanlab.init(
        project="news_cls",
        experiment_name="best_warmup",
        mode="online",
        config={
            "learning_rate": config.LEARNING_RATE,
            "batch_size": config.BATCH_SIZE,
            "epochs": config.EPOCHS,
            "dropout": config.DROPOUT,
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

    run.finish()

if __name__=="__main__":
    train()

