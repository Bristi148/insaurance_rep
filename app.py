import gradio as gr
import pandas as pd
import pickle
import numpy as np

with open("best_medical_insurance_model.pkl", "rb") as f:
    model = pickle.load(f)

def predict_charges(age, sex, bmi, children, smoker, region):

    
    input_df = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region
    }])

    prediction = model.predict(input_df)[0]

    return f"Estimated Medical Insurance Cost: ${prediction:,.2f}"


app = gr.Interface(
    fn=predict_charges,
    inputs=[
        gr.Number(label="Age", value=30),
        gr.Radio(["male", "female"], label="Sex"),
        gr.Number(label="BMI", value=25.0),
        gr.Slider(0, 5, step=1, label="Number of Children"),
        gr.Radio(["yes", "no"], label="Smoker"),
        gr.Dropdown(
            ["northeast", "northwest", "southeast", "southwest"],
            label="Region"
        )
    ],
    outputs="text",
    title="Medical Insurance Cost Prediction",
    description="Predict medical insurance charges using a trained Machine Learning model."
)

app.launch()
