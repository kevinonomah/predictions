import streamlit as st
import pandas as pd
import numpy as np
import pickle
import base64

from features import encode_applicant



app_mode = st.sidebar.selectbox('Select Page',['Home','Prediction'])
if app_mode=='Home':
    st.title('Loan Prediction')
    st.image('loan_image.jpg') 
    st.write('@DSU for learning purposes only') 
   
   
   
elif app_mode =='Prediction':
    
    csv=pd.read_csv("test.csv")
    st.write(csv)

    #st.image('slider-short-3.jpg')

    st.subheader('Fill in the applicant details in the sidebar, then press Predict to get a decision on the loan request.')
    st.sidebar.header("Applicant information")
    Gender = st.sidebar.radio('Gender', ('Male', 'Female'))
    Married = st.sidebar.radio('Married', ('No', 'Yes'))
    Self_Employed = st.sidebar.radio('Self Employed', ('No', 'Yes'))
    Dependents = st.sidebar.radio('Dependents', options=['0', '1', '2', '3+'])
    Education = st.sidebar.radio('Education', ('Graduate', 'Not Graduate'))
    ApplicantIncome = st.sidebar.slider('ApplicantIncome', 0, 10000, 0)
    CoapplicantIncome = st.sidebar.slider('CoapplicantIncome', 0, 10000, 0)
    LoanAmount = st.sidebar.slider('LoanAmount in K$', 9.0, 700.0, 200.0)
    Loan_Amount_Term = st.sidebar.selectbox('Loan_Amount_Term', (12.0, 36.0, 60.0, 84.0, 120.0, 180.0, 240.0, 300.0, 360.0))
    Credit_History = st.sidebar.radio('Credit_History', (0.0, 1.0))
    Property_Area = st.sidebar.radio('Property_Area', ('Rural', 'Urban', 'Semiurban'))

    # Encode exactly as the training notebook did (0/1 one-hot columns, in
    # the model's column order). See features.py.
    single_sample = encode_applicant(
        gender=Gender, married=Married, dependents=Dependents,
        education=Education, self_employed=Self_Employed,
        applicant_income=ApplicantIncome, coapplicant_income=CoapplicantIncome,
        loan_amount=LoanAmount, loan_amount_term=Loan_Amount_Term,
        credit_history=Credit_History, property_area=Property_Area,
    )

    if st.button("Predict"):
        file_ = open("6m-rain.gif", "rb")
        contents = file_.read()
        data_url = base64.b64encode(contents).decode("utf-8")
        file_.close()
   
        file = open("green-cola-no.gif", "rb")
        contents = file.read()
        data_url_no = base64.b64encode(contents).decode("utf-8")
        file.close()
   
   
        loaded_model = pickle.load(open("RF.sav", 'rb'))
        prediction = loaded_model.predict(single_sample)
        if prediction[0] == 0 :
            st.error(
    'According to our Calculations, you will not get the loan from Bank'
    )
            st.markdown(
    f'<img src="data:image/gif;base64,{data_url_no}" alt="result animation">',
    unsafe_allow_html=True,)
        elif prediction[0] == 1 :
            st.success(
    'Congratulations!! you will get the loan from Bank'
    )
            st.markdown(
    f'<img src="data:image/gif;base64,{data_url}" alt="result animation">',
    unsafe_allow_html=True,
    )





