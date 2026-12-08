sentence = "Hello from Bangkok."

dc = {s:i for i,s in enumerate(sorted(sentence.replace(",", "").split()))}
print(dc)
