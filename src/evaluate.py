import torch
import config
from model import NewsClassification
from dataset import get_dataloader

def evaluate(model,test_dataloader,device):
    correct=0
    total=0
    model.eval()
    with torch.no_grad():
        for batch in test_dataloader:
            inputs={k:v.to(device) for k,v in batch.items()}
            labels=inputs.pop('labels')
            outputs=model(**inputs)
            pred_id=torch.argmax(outputs,dim=-1)
            correct+=(pred_id==labels).sum().item()
            total+=labels.size(0)
    return correct/total

def run_evaluate():
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_dataloader=get_dataloader('test')
    model=NewsClassification().to(device)
    model.load_state_dict(torch.load(config.MODEL_DIR/'best.pt'))
    print("模型加载成功")
    acc=evaluate(model,test_dataloader,device)
    print(f"正确率：{acc}")

if __name__=="__main__":
    run_evaluate()


