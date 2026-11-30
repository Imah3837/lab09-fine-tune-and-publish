import gradio as gr
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="imah3837/lab09-ticket-sorter",
)


def predict(text):
    result = classifier(text)[0]

    return (
        f"Label: {result['label']}\n"
        f"Score: {result['score']:.4f}"
    )


demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(
        label="Support Ticket"
    ),
    outputs=gr.Textbox(
        label="Prediction"
    ),
    title="Lakeshore Ticket Sorter",
)

demo.launch()