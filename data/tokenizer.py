import torch


class Tokenizer:

    def __init__(self):

        self.eos_token='<EOS>'
        self.pad_token='<PAD>'
        self.unk_token='<UNK>'

        self.chars = [self.pad_token, self.eos_token, self.unk_token] + \
            list('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!\'\"(),-.:;? ')

        self.char2id={char : i for i,char in enumerate(self.chars)}
        self.id2char={i : char for i,char in enumerate(self.chars)}

        self.eos_token_id=self.char2id[self.eos_token]
        self.pad_token_id=self.char2id[self.pad_token]
        self.unk_token_id=self.char2id[self.unk_token]

    def encode(self,text,return_tensor=True):
        tokens=[self.char2id.get(t,self.unk_token_id) for t in text] + [self.eos_token_id]
        if return_tensor:
            tokens=torch.tensor(tokens,dtype=torch.long)
        return tokens
    
    def decode(self,tokens,include_special=False):
        chars=[]
        if isinstance(tokens,torch.Tensor):
            tokens=tokens.tolist()

        for token in tokens:
            char=self.id2char.get(token,self.unk_token)
            if include_special or char not in [self.eos_token,self.pad_token,self.unk_token]:
                chars.append(char)

        return ''.join(chars)


if __name__ == "__main__":
    tokenizer = Tokenizer()
    tokens = tokenizer.encode(text="Abc")
    print(f"Tokens: {tokens}")
    text = tokenizer.decode(tokens=tokens)
    print(f"Decoded text: '{text}'") 