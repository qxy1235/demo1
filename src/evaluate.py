import torch
import config
from model import NewsClassification
from dataset import get_dataloader

def pr_macrof1(y_true,y_pred,num_classes):
    tp=[0]*num_classes
    fp=[0]*num_classes
    fn=[0]*num_classes

    for t,p in zip(y_true,y_pred):
        if p==t:
            tp[p]+=1
        else:
            fp[p]+=1
            fn[t]+=1

    precision_list=[]
    recall_list=[]
    f1_list=[]
    for c in range(num_classes):
        if tp[c]+fp[c]==0:
            prec=0.0
        else:
            prec=tp[c]/(tp[c]+fp[c])
        if fn[c]+tp[c]==0:
            recall=0.0
        else:
            recall=tp[c]/(tp[c]+fn[c])
        if prec+recall==0:
            f1=0.0
        else:
            f1=2*(prec*recall)/(prec+recall)
        precision_list.append(prec)
        recall_list.append(recall)
        f1_list.append(f1)
    macro_precision=sum(precision_list)/num_classes
    macro_recall=sum(recall_list)/num_classes
    macro_f1=sum(f1_list)/num_classes
    return macro_precision,macro_recall,macro_f1


def test_evaluate(model,test_dataloader,device):
    model.eval()
    correct = 0
    total = 0
    all_trues=[]
    all_preds=[]
    with torch.no_grad():
        for batch in test_dataloader:
            inputs={k:v.to(device) for k,v in batch.items()}
            labels=inputs.pop('labels')
            outputs=model(**inputs)
            pred_ids=torch.argmax(outputs,dim=-1)
            correct+=(pred_ids==labels).sum().item()
            total+=labels.size(0)
            all_trues.extend(labels.cpu().numpy().tolist())
            all_preds.extend(pred_ids.cpu().numpy().tolist())
        macro_precision,macro_recall,macro_f1=pr_macrof1(all_trues,all_preds,num_classes=config.NUM_LABELS)
    return correct/total,macro_precision,macro_recall,macro_f1

def run_test_evaluate():
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_dataloader=get_dataloader('test')
    model=NewsClassification().to(device)
    model.load_state_dict(torch.load(config.MODEL_DIR/'best.pt',map_location=device))
    print("模型加载成功")
    acc,macro_p,macro_r,macro_f1=test_evaluate(model,test_dataloader,device)
    print(f"正确率：{acc:.4f},精准率：{macro_p:.4f},召回率：{macro_r:.4f},macro_f1：{macro_f1:.4f}")

if __name__=="__main__":
    run_test_evaluate()


