import numpy as np
import pandas as pd
from flask import Flask, request, render_template
import joblib

app = Flask(__name__)

# Load model
model = joblib.load("student_markspredict.pkl")

# DataFrame to store predictions
df = pd.DataFrame()

@app.route('/')
def home():
    return render_template('index.html')
@app.route('/predict', methods=['POST'])
def predict():
    global df
    
    # Get input values from form
    input_features = [int(x) for x in request.form.values()]
    features_value = np.array(input_features)
    
    # Validate study hours
    if features_value[0] < 0 or features_value[0] > 24:
        return render_template('index.html',
                               prediction_text='Please enter valid hours between 1 and 24 if you live on Earth')
    
    # Make prediction
    output = round(float(model.predict([features_value])[0]), 2)

    #output = round(model.predict([features_value])[0], 2)
    
    # Append to DataFrame
    df = pd.concat(
        [df, pd.DataFrame({"Study Hours": [features_value[0]], "Predicted Marks": [output]})],
        ignore_index=True
    )
    
    # Save to CSV
    df.to_csv('smp_data_from_app.csv', index=False)
    
    return render_template(
        'index.html',
        prediction_text=f'You will get [{output}%] marks when you study [{int(features_value[0])}] hours per day'
    )
if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)
    app.run(debug=True)
