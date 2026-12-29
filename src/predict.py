import torch
from transformers import AutoTokenizer

import config
from model import NewsClassification
from dataset import get_dataloader
def predict(text,model,tokenizer,device):
    inputs=tokenizer(text,truncation=True,max_length=config.SEQ_LEN,return_tensors='pt')
    inputs={k:v.to(device) for k,v in inputs.items()}
    model.eval()
    with torch.no_grad():
        outputs=model(**inputs)
        result=torch.softmax(outputs,dim=-1)[0]
        pred_id=int(torch.argmax(result).item())

    return pred_id,config.CLASS_NAMES[pred_id],float(result[pred_id])

def run_predict():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_DIR/'bert-base-chinese')

    model = NewsClassification().to(device)
    model.load_state_dict(torch.load(config.MODEL_DIR/'best.pt'))
    print("模型加载成功")

    print("欢迎使用新闻分类模型(按q退出)")

    while True:
        user_input=input()
        if user_input=="q":
            print("欢迎下次再来")
            break
        if user_input.strip()=='':
            print("请输入内容")
            continue
        pred_id,classes,prob=predict(user_input,model,tokenizer,device)
        print(f"预测类别：{classes}(编号：{pred_id},置信度：{prob})")

if __name__=="__main__":
    run_predict()





