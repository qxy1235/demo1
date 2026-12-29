import torch
from torch import nn
from transformers import AutoModel
import config

class NewsClassification(nn.Module):
    def __init__(self):
        super(NewsClassification, self).__init__()
        self.bert=AutoModel.from_pretrained(config.PRETRAINED_DIR/'bert-base-chinese')
        self.linear=nn.Linear(self.bert.config.hidden_size,config.NUM_LABELS)
        self.dropout=nn.Dropout(config.DROPOUT)
    def forward(self,input_ids,attention_mask,token_type_ids):
        outputs=self.bert(input_ids,attention_mask=attention_mask,token_type_ids=token_type_ids)
        last_hidden_state=outputs.last_hidden_state
        cls_hidden_states=self.dropout(last_hidden_state[:,0,:])
        result=self.linear(cls_hidden_states)
        return result



