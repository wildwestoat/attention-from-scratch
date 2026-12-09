import torch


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

x_1 = embedded_sentence[0]

query_1 = W_query.matmul(x_1)
key_1 = W_key.matmul(x_1)
value_1 = W_value.matmul(x_1)

print(query_1.shape)
