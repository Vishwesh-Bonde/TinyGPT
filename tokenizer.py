import torch
import sentencepiece as sp

with open ("shakesphere.txt" , "r" , encoding="utf-8") as data:
    text = data.read()
    

sp.SentencePieceTrainer.Train(
    input = "shakesphere.txt",
    model_prefix = "tokenizer",
    vocab_size = 10000,
    model_type = "bpe",
)

spt =  sp.SentencePieceProcessor()
spt.load("tokenizer.model")

ids = spt.encode(text,out_type=int)
tensor = torch.tensor(ids,dtype=torch.long)

print(tensor)
vocab_size = spt.get_piece_size()
print("Vocabulary size:", vocab_size)
print("Total tokens:", len(tensor))
print("First 20 tokens:", tensor[:20])

print("Decoded text:")
print(spt.decode(ids[:50]))
