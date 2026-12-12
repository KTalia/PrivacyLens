from transformers import pipeline

ner = pipeline("token-classification",
               model="dslim/bert-base-NER",
               aggregation_strategy="simple")

sentences = [
    "Hi, I am Ana Petrovska from Skopje. I work at Microsoft.",
    "hi, i am ana petrovska from skopje. i work at microsoft.",
    "Please send the invoice to Marko at 12 Partizanska Street, Bitola.",
]

for text in sentences:
    print("\n" + text)
    for ent in ner(text):
        print(f"  {ent['entity_group']:5} {ent['word']!r:22} "
              f"pos {ent['start']}-{ent['end']}  score {ent['score']:.2f}")