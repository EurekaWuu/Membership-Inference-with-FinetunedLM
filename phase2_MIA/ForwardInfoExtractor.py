import torch

class ForwardInfoExtractor():
    def __init__(self, model):
        """Constructor

        Args:
            model: target model.
            batchsize: sample numbers of a batch 
        """
        self.model = model
    
    def get_logits_fc(self, input_id, mask):
        """get logits of the last fc with a given input

        Args:
            input_id: input_ids with tokenized input
            mask: mask with tokenized mask
        
        return:
            logits value of the last fc
        """
        with torch.no_grad():
            batch_fc_logits = self.model(input_id, mask)
        return batch_fc_logits.detach()
    
    def get_logits_gpt2(self, input_id, mask):
        """get logits of the gpt2 layer
        
        Args:
            input_id: input_ids with tokenized input
            mask: mask with tokenized input
        
        return:
            logits value of the gpt2 layer
        """
        with torch.no_grad():
            batch_gpt2_logits,_ = self.model.gpt2model(input_ids=input_id, attention_mask=mask, return_dict=False)
        return batch_gpt2_logits.detach()
    
    def get_embedding_outputs(self, input_id):
        """get output of the embedding layer
        
        Args:
            input_id: input_ids with tokenized input

        return
            output of wte and wpe
        """
        wte_output = self.model.gpt2model.wte(input_id).detach()

        position_ids = torch.arange(0, input_id.size(-1) , dtype=torch.long, device=input_id.device)
        position_ids = position_ids.unsqueeze(0).expand_as(input_id)
        wpe_output = self.model.gpt2model.wpe(position_ids).detach()

        embedding_output = wte_output + wpe_output
        return embedding_output
    
    def get_h_outputs(self, input_id):
        """get output of the hidden block layer
        
        Args:
            input_id: input_ids with tokenized input

        return
            list: output of block*N, block structure
        """
        hidden_states = self.get_embedding_outputs(input_id)
        block = []
        block_output = []
        for h_block in self.model.gpt2model.h:
            block.append(h_block)
            h_block_output = h_block(hidden_states, layer_past=None)
            hidden_states = h_block_output[0]
            block_output.append(hidden_states.detach())
        
        return block_output, block

    def get_attn_outputs(self, input_id):
        """get output of the attention layer with each block
        
        Args:
            input_id: input_ids with tokenized input

        return
            list: output of attn layer
        """
        hidden_states = self.get_embedding_outputs(input_id)
        attn_output = []
        for h_block in self.model.gpt2model.h:
            ln1_output = h_block.ln_1(hidden_states)
            h_attn_output, _ = h_block.attn(ln1_output, layer_past=None)
            attn_output.append(h_attn_output.detach())

            hidden_states = hidden_states + h_attn_output
            
            ln2_output = h_block.ln_2(hidden_states)
            mlp_output = h_block.mlp(ln2_output)
            hidden_states = hidden_states + mlp_output
        
        return attn_output