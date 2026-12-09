import torch
import torch.nn.functional as F


sentence = "Hello from Bangkok."

sp = {s:i for i,s in enumerate(sorted(sentence.replace(",", "").split()))}

sentence_int = torch.tensor([sp[s] for s in sentence.replace(',', '').split()])

torch.manual_seed(123)

embed = torch.nn.Embedding(6, 16)
embedded_sentence = embed(sentence_int).detach()


d = embedded_sentence.shape[1]

d_q, d_k, d_v = 24, 24, 28

W_query = torch.nn.Parameter(torch.rand(d_q, d))
W_key = torch.nn.Parameter(torch.rand(d_k, d))
W_value = torch.nn.Parameter(torch.rand(d_v, d))


queries = W_query.matmul(embedded_sentence.T).T
keys = W_key.matmul(embedded_sentence.T).T
values = W_value.matmul(embedded_sentence.T).T


omegas = queries.matmul(keys.T)

attention_weights = F.softmax(omegas / d_k**0.5, dim=0)

context_vector = attention_weights.matmul(values)
print(context_vector.shape)
print(context_vector)
