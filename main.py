from flask import Flask, render_template, request
import pandas as pd
import pickle

import numpy as np
from custom_model import ThresholdedPipeline
import sys

# IMPORTANT FIX FOR RENDER
sys.modules['__main__'].ThresholdedPipeline = ThresholdedPipeline



app = Flask(__name__)
data=pd.read_csv('Cleaned_data.csv')



    


# Load your trained model
model = pickle.load(open('LRModel.pkl', 'rb'))



@app.route('/')
def home():
     Internets = sorted(data['InternetService'].unique())
     Payments=sorted(data['PaymentMethod'].unique())
     
    
     return render_template('index.html',Internets=Internets,Payments=Payments)
    
    


       
@app.route('/predict', methods=['POST'])
def predict():
    try:
       gender = request.form.get('gender')
       Senior= request.form.get('Senior')
       Partner = request.form.get('Partner')
       Dependents = request.form.get('Dependents')
       tenure= int(request.form.get('tenure'))
       phone= request.form.get('phone')
       MultipleLines=request.form.get('MultipleLines')
       Internet =request.form.get('Internet')
       OnlineSecurity = request.form.get('OnlineSecurity')
       OnlineBackup = request.form.get('OnlineBackup')
       DeviceProtection= request.form.get('DeviceProtection')
       TechSupport= request.form.get('TechSupport')
       StreamingTV=request.form.get('StreamingTV')
       Streaming= request.form.get('Streaming')
       Contract= request.form.get('Contract')
       PaperlessBilling= request.form.get('PaperlessBilling')
       Payment= request.form.get('Payment')
       MonthlyCharges= float(request.form.get('MonthlyCharges'))
       TotalCharges= float(request.form.get('TotalCharges'))
       
       
       
       
       
       

       

       

       features = pd.DataFrame([[
             gender,Senior,Partner, Dependents,tenure,phone,MultipleLines,
       
              Internet,OnlineSecurity,OnlineBackup,DeviceProtection,TechSupport,StreamingTV,Streaming,Contract,PaperlessBilling,
              Payment,MonthlyCharges,TotalCharges
            ]], columns=[
            'gender','SeniorCitizen', 'Partner', 'Dependents', 'tenure',
             'PhoneService','MultipleLines','InternetService','OnlineSecurity','OnlineBackup','DeviceProtection',
             'TechSupport','StreamingTV','StreamingMovies','Contract','PaperlessBilling','PaymentMethod','MonthlyCharges',
             'TotalCharges'
              ])  

       
   

           

      

        # ✅ Do NOT encode manually
       
        # ✅ Let model pipeline handle encoding
       prediction = model.predict(features)[0]

        # Convert prediction to readable result
       if prediction == 0:
            result = "✅ No.Customer will stay"
      
       else:
            result =  "🚨 Yes.customer will quit service"

       return render_template('index.html', prediction=result)

    except Exception as e:
        raise e

       
       

















       


if __name__ == '__main__':
    app.run(debug=True)
