import torch


sentence = "Hello from Bangkok."

sp = {s:i for i,s in enumerate(sorted(sentence.replace(",", "").split()))}

sentence_int = torch.tensor([sp[s] for s in sentence.replace(',', '').split()])
print(sentence_int)
