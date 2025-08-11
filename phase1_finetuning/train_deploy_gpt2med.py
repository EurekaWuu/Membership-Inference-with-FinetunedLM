import argparse
import json
import logging
import os
import sys 

os.environ["CUDA_VISIBLE_DEVICES"] = '0,1,2,3,4,5,6,7'

#import sagemaker_containers
import torch
import torch.distributed as dist
import pandas as pd
import numpy as np

from torch import nn
from torch.nn import DataParallel
from torch.optim import AdamW
from transformers import GPT2Tokenizer, GPT2Model, get_linear_schedule_with_warmup
from tqdm import tqdm

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.addHandler(logging.StreamHandler(sys.stdout))

device = 'cuda' if torch.cuda.is_available() else 'cpu'
logger.info("Using device: {}".format(device))

logger.info("-------------Component Loading--------------")
# set up GPT2Tokenizer
logger.info('Loading GPT2Tokenizer...')
tokenizer_path = model_path = "/mnt/lustre/GPU5/home/sunqian/GPT2_finetune/pretrained_model/gpt2_medium"
tokenizer = GPT2Tokenizer.from_pretrained(tokenizer_path)
tokenizer.padding_side = 'left'
tokenizer.pad_token = tokenizer.eos_token
logger.info('Loading Finished.')

# labels
labels = {'objective':0, 'background':1, 'conclusions':2, 'results':3, 'methods':4}
labels_reverse = {0:'objective', 1:'background', 2:'conclusions', 3:'results', 4:'methods'}

# Dataset class
class Dataset(torch.utils.data.Dataset):
    def __init__(self, df):
        self.labels = [label for label in df['label']]
        self.texts = [tokenizer(text,
                                padding='max_length',
                                max_length=64,
                                truncation=True,
                                return_tensors="pt") for text in df['text']]
        
    def classes(self):
        return self.labels
    
    def __len__(self):
        return len(self.labels)
    
    def get_batch_labels(self, idx):
        # Get a batch of labels
        return np.array(self.labels[idx])
    
    def get_batch_texts(self, idx):
        # Get a batch of inputs
        return self.texts[idx]
    
    def __getitem__(self, idx):
        batch_texts = self.get_batch_texts(idx)
        batch_y = self.get_batch_labels(idx)
        return batch_texts, batch_y

# train data loader
def _get_train_data_loader(batch_size, train_dir, **kwargs):
    logger.info("Getting Train Data Loader...")
    train_df = pd.read_csv(os.path.join(train_dir, "train.csv"),encoding='utf-8')
    train_dataset = Dataset(train_df)
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        **kwargs
    )
    return train_dataloader

# val data loader
def _get_val_data_loader(batch_size, val_dir, **kwargs):
    logger.info("Getting Val Data Loader...")
    val_df = pd.read_csv(os.path.join(val_dir, "dev.csv"),encoding='utf-8')
    val_dataset = Dataset(val_df)
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        **kwargs
    )
    return val_dataloader

# test data loader
def _get_test_data_loader(batch_size, test_dir, **kwargs):
    logger.info("Getting Test Data Loader...")
    test_df = pd.read_csv(os.path.join(test_dir, "test.csv"),encoding='utf-8')
    test_dataset = Dataset(test_df)
    test_dataloader = torch.utils.data.DataLoader(
        test_dataset, 
        batch_size=batch_size,
        shuffle=False,
        **kwargs
    )
    return test_dataloader


# Classifier model
class SimpleGPT2SequenceClassifier(nn.Module):
    def __init__(self, hidden_size: int, num_classes:int ,max_seq_len:int, gpt_model_name:str):
        super(SimpleGPT2SequenceClassifier,self).__init__()
        self.gpt2model = GPT2Model.from_pretrained(gpt_model_name)
        self.fc1 = nn.Linear(hidden_size*max_seq_len, num_classes)
        
    def forward(self, input_id, mask):
        """
        Args:
                input_id: encoded inputs ids of sent.
        """
        gpt_out, _ = self.gpt2model(input_ids=input_id, attention_mask=mask, return_dict=False)
        batch_size = gpt_out.shape[0]
        linear_output = self.fc1(gpt_out.view(batch_size,-1))
        return linear_output

# train
def train(args):
    kwargs = {"num_workers": 20, "pin_memory": True}
    multi_gpu = False

    # set the seed for generating random numbers
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    # initialize model and parameters
    logger.info("Loading pretrained model -- GPT-2-medium...")
    model = SimpleGPT2SequenceClassifier(hidden_size=args.hidden_size, num_classes=8, max_seq_len=args.max_seq_len, gpt_model_name=model_path).to(device)
    logger.info("Loading Finished.")

    # load train, validation and test data
    train_dir = val_dir = "/mnt/lustre/GPU5/home/sunqian/GPT2_finetune/data_processed/CTC"
    train_loader = _get_train_data_loader(args.batch_size, train_dir, **kwargs)
    # print logging info
    logger.debug(
        "Processes {}/{} ({:.0f}%) of train data.".format(
            len(train_loader.sampler),
            len(train_loader.dataset),
            100.0 * len(train_loader.sampler) / len(train_loader.dataset),
        )
    )
    val_loader = _get_val_data_loader(args.batch_size, val_dir, **kwargs)
    logger.debug(
        "Processes {}/{} ({:.0f}%) of val data.".format(
            len(val_loader.sampler),
            len(val_loader.dataset),
            100.0 * len(val_loader.sampler) / len(val_loader.dataset),
        )
    )
   
    EPOCHS = args.epochs
    LR = args.lr

    # use cross-entropy as the loss function
    criterion = nn.CrossEntropyLoss()

    # use Adam as the optimizer
    optimizer = AdamW(model.parameters(), lr=LR)

    # scheduler of lr
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, 
                                            num_warmup_steps = 0, 
                                            num_training_steps = total_steps)
    # enable GPU training (if using GPU)
    logger.info("-------------Model Training--------------")
    model = model.to(device)
    if torch.cuda.device_count() > 1:
        logger.info("Let's use {} GPUs!".format(torch.cuda.device_count()))
        model = DataParallel(model, device_ids=[0,1,2,3,4,5,6,7])
        multi_gpu = True
    criterion = criterion.to(device)

    # training loop
    loss_lis = []
    for epoch_num in range(EPOCHS):
        total_acc_train = 0
        total_loss_train = 0
        
        for train_input, train_label in tqdm(train_loader):
            train_label = train_label.to(device)
            mask = train_input['attention_mask'].to(device)
            input_id = train_input["input_ids"].squeeze(1).to(device)
            
            model.zero_grad()

            output = model(input_id, mask)
            
            batch_loss = criterion(output, train_label)
            if multi_gpu:
                batch_loss = batch_loss.mean()
            loss_lis.append(batch_loss)
            total_loss_train += batch_loss.item()
            
            acc = (output.argmax(dim=1)==train_label).sum().item()
            total_acc_train += acc

            batch_loss.backward()
            optimizer.step()
            
        total_acc_val = 0
        total_loss_val = 0
        
        # validate model on validation data
        with torch.no_grad():
            for val_input, val_label in tqdm(val_loader):
                val_label = val_label.to(device)
                mask = val_input['attention_mask'].to(device)
                input_id = val_input['input_ids'].squeeze(1).to(device)
                
                output = model(input_id, mask)
                
                batch_loss = criterion(output, val_label)
                total_loss_val += batch_loss.item()
                
                acc = (output.argmax(dim=1)==val_label).sum().item()
                total_acc_val += acc
                
            logger.info(
            f"Epochs: {epoch_num + 1} | Train Loss: {total_loss_train/len(train_loader): .3f} \
            | Train Accuracy: {total_acc_train / len(train_loader.dataset): .3f} \
            | Val Loss: {total_loss_val / len(val_loader): .3f} \
            | Val Accuracy: {total_acc_val / len(val_loader.dataset): .3f}")
    
    '''batch_lis = [i for i in range(len(train_loader)*EPOCHS)]
    loss_dic = {"batch":batch_lis, "loss":loss_lis}
    loss_df = pd.DataFrame(loss_dic)
    sns.lineplot(x='batch', y='loss', data=loss_df)
    plt.show()'''

    # save model
    if not os.path.exists('finetune_model/gpt2_medium_CTC_{}EPOCHS'.format(EPOCHS)):
        os.makedirs('finetune_model/gpt2_medium_CTC_{}EPOCHS'.format(EPOCHS))
    model_dir = "/mnt/lustre/GPU5/home/sunqian/GPT2_finetune/finetune_model/gpt2_medium_CTC_{}EPOCHS".format(EPOCHS)
    save_model(model, model_dir)
    return model

# test
def test(model, test_loader, device):
    model.eval()
        
    # Tracking variables
    predictions_labels = []
    true_labels = []
    
    total_acc_test = 0
    with torch.no_grad():

        for test_input, test_label in tqdm(test_loader):

            test_label = test_label.to(device)
            mask = test_input['attention_mask'].to(device)
            input_id = test_input['input_ids'].squeeze(1).to(device)

            output = model(input_id, mask)

            acc = (output.argmax(dim=1) == test_label).sum().item()
            total_acc_test += acc
            
            # add original labels
            true_labels += test_label.cpu().numpy().flatten().tolist()
            # get predicitons to list
            predictions_labels += output.argmax(dim=1).cpu().numpy().flatten().tolist()

            labels_compared = {"true":true_labels, "predictions":predictions_labels}
            labels_compared_df = pd.DataFrame(labels_compared)
            labels_compared_df.to_csv('/mnt/lustre/GPU5/home/sunqian/lora_finetune/test_labels.csv', index=False)

    logger.info(f'Test Accuracy: {total_acc_test / len(test_loader.dataset): .3f}')

# save model
def save_model(model, model_dir):
    logger.info("Saving the model...")
    path = os.path.join(model_dir, "model.pth")
    torch.save(model.cpu().state_dict(), path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Data and model checkpoints directories
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        metavar="N",
        help="input batch size for training (default: 32)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        metavar="N",
        help="number of epochs to train (default: 1)",
    )
    parser.add_argument(
        "--lr", 
        type=float, 
        default=2e-5, 
        metavar="LR", 
        help="learning rate (default: 2e-5)"
    )
    parser.add_argument(
        "--seed", 
        type=int, 
        default=1, 
        metavar="S", 
        help="random seed (default: 1)"
    )
    parser.add_argument(
        "--hidden-size", 
        type=int, 
        default=1024, 
        metavar="HS", 
        help="hidden size (default: 1024)"
    )
    parser.add_argument(
        "--max-seq-len", 
        type=int, 
        default=64, 
        metavar="MSL", 
        help="max sequence length (default: 64)"
    )

    kwargs = {"num_workers": 20, "pin_memory": True}
    args = parser.parse_args()

    model = train(args).to(device)

    # evaluate model performance on unseen data
    '''logger.info("-------------Model Testing--------------")
    test_dir = "/mnt/lustre/GPU5/home/sunqian/lora_finetune/data_processed/PubMed_20k_RCT"
    test_loader = _get_test_data_loader(args.batch_size, test_dir, **kwargs)
    logger.debug(
        "Processes {}/{} ({:.0f}%) of test data.".format(
            len(test_loader.sampler),
            len(test_loader.dataset),
            100.0 * len(test_loader.sampler) / len(test_loader.dataset),
        )
    )
    test(model, test_loader, device)'''
