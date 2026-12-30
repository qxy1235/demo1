import random
import numpy as np
import torch
from torch import nn
import swanlab
import config
from model import NewsClassification
from dataset import get_dataloader
from transformers import get_linear_schedule_with_warmup
from evaluate import pr_macrof1

def set_seed(seed=config.SEED):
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
    total_loss = 0
    correct = 0
    total = 0
    all_trues=[]
    all_preds=[]
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            inputs={k: v.to(device) for k,v in batch.items()}
            labels=inputs.pop("labels")
            outputs=model(**inputs)
            loss=loss_fn(outputs,labels)
            total_loss += loss.item()*labels.size(0)
            pred=torch.argmax(outputs,-1)
            correct+=(pred==labels).sum().item()
            total+=labels.size(0)
            all_trues.extend(labels.cpu().numpy().tolist())
            all_preds.extend(pred.cpu().numpy().tolist())
    acc=correct/total
    macro_p,macro_r,macro_f1=pr_macrof1(all_trues,all_preds,config.NUM_LABELS)
    return total_loss/total,acc,macro_p,macro_r,macro_f1

def train():
    set_seed(seed=config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run=swanlab.init(
        project="news_cls",
        experiment_name=f"final_lr{config.LEARNING_RATE}_do{config.DROPOUT}_bs{config.BATCH_SIZE}",
        mode="online",
        config={
            "learning_rate": config.LEARNING_RATE,
            "batch_size": config.BATCH_SIZE,
            "epochs": config.EPOCHS, "dropout": config.DROPOUT,
            "model": "bert-base-chinese",
            "seed": config.SEED,
            "weight_decay": config.WEIGHT_DECAY,
            "seq_len": config.SEQ_LEN,
            "warmup_ratio": config.WARMUP_RATIO,
            "early_stop_patience": config.PATIENCE,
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
        num_warmup_steps=int(config.WARMUP_RATIO * total_steps),
        num_training_steps=total_steps,
    )

    counter=0
    patience=config.PATIENCE
    best_epoch=0
    best_valid_acc=0.0
    for epoch in range(1,config.EPOCHS+1,1):
        print(f'========== Epoch {epoch} ==========')
        train_loss, train_acc=train_one_epoch(model,train_dataloader,loss_fn,optimizer,scheduler,device)
        valid_loss, valid_acc, valid_p, valid_r, valid_f1 = evaluate(model,valid_dataloader,loss_fn,device)
        print(f'Epoch {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} '
              f'valid_loss={valid_loss:.4f} valid_acc={valid_acc:.4f} '
              f'macro_p={valid_p:.4f} macro_r={valid_r:.4f} macro_f1={valid_f1:.4f}')
        run.log({
            "train/loss": train_loss,
            "train/acc": train_acc,
            "valid/loss": valid_loss,
            "valid/acc": valid_acc,
            "valid/macro_p": valid_p,
            "valid/macro_r": valid_r,
            "valid/macro_f1": valid_f1,
        }, step=epoch)

        if valid_acc > best_valid_acc:
            best_valid_acc=valid_acc
            best_epoch=epoch
            torch.save(model.state_dict(),config.MODEL_DIR/'best.pt')
            print(f"保存最优模型，epoch:{best_epoch}, acc:{best_valid_acc:.4f}")
            counter=0
        else:
            counter+=1
            print(f"正确率没有提升,早停计数器：{counter}/{patience}")
            if counter>=patience:
                print(f"达到patience,触发早停,停止训练!")
                break


    print("="*50)
    print(f"训练结束，best_valid_acc={best_valid_acc:.4f}，出现在第 {best_epoch} 轮")
    print("="*50)
    run.finish()

if __name__=="__main__":
    train()

