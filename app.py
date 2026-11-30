from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="imah3837/lab09-ticket-sorter",
)

while True:
    text = input("Ticket: ")

    result = classifier(text)

    print(result)