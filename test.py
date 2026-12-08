import torch


sentence = "Hello from Bangkok."

sp = {s:i for i,s in enumerate(sorted(sentence.replace(",", "").split()))}

sentence_int = torch.tensor([sp[s] for s in sentence.replace(',', '').split()])

torch.manual_seed(123)

embed = torch.nn.Embedding(6, 16)
embedded_sentence = embed(sentence_int).detach()

print(embedded_sentence)
print(embedded_sentence.shape)
