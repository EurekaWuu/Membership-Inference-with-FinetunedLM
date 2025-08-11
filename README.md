<center>
    
# Membership Inference with Finetuned LM
</center>

The project consists of two phase: model finetuning and MIA. The structure is as follows. <br>
**phase1_finetuning**
| <center>file name | <center>description | <center>notes |
| -------- | -------- | -------- |
| data_raw | The raw data, including CTC and RCT.|Finetuning multiple tasks requires more datasets. |
| data_preprocess_scrip | Data processing script.||
| data_preprocessed | Store Processed data.||
| pretrained_model | General instructions on pretrained model.|Need to download the pretrained model.|
| finetuned_model | General instructions on finetuned model.|The parameters of the finetuned model should be saved.|
| gpt2_Text_Generation_test.ipynb | Test pretrained model.|Not essential.|
| model_structure.ipynb | Test structure of GPT2.|Not essential.|
| train_deploy_gpt2XXX.py | Finetune scripts for different sizes of gpt2.|train|

**phase2_MIA**<br>
...
