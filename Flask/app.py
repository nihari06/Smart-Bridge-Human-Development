import numpy as np
import pandas as pd
from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open('HDI.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('home.html')


@app.route('/Prediction')
def prediction():
    return render_template('indexnew.html')


@app.route('/Home')
def my_home():
    return render_template('home.html')


@app.route('/predict', methods=['POST'])
def predict():

    life = float(request.form['life'])
    school = float(request.form['school'])
    income = float(request.form['income'])
    mean_school = float(request.form['mean_school'])

    features = pd.DataFrame([[
        life,
        school,
        income,
        mean_school
    ]], columns=[
        'Life Expectancy at Birth (2021)',
        'Expected Years of Schooling (2021)',
        'Gross National Income Per Capita (2021)',
        'Mean Years of Schooling (2021)'
    ])

    output = model.predict(features)

    hdi = round(output[0][0], 3)

    if hdi >= 0.800:
        category = "Very High HDI"
    elif hdi >= 0.700:
        category = "High HDI"
    elif hdi >= 0.550:
        category = "Medium HDI"
    else:
        category = "Low HDI"

    return render_template(
        'resultnew.html',
        prediction_text=f'{category} : {hdi}'
    )


if __name__ == "__main__":
    app.run(debug=True)