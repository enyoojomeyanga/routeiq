import gradio as gr
from router import train, route

model = train()

def classify(message):
    label, department, score = route(model, message)
    return label, department, round(score, 3)

if __name__ == "__main__":
    gr.Interface(fn=classify, inputs=gr.Textbox(label="Customer message"),
                 outputs=[gr.Textbox(label="Intent"), gr.Textbox(label="Department"),
                          gr.Number(label="Model score")],
                 title="RouteIQ", description="Educational prototype; use synthetic messages only.").launch()
