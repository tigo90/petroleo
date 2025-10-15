import streamlit as st
import pandas as pd
from prophet import Prophet
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Function to load and prepare data (assuming the excel file is in the same directory)
@st.cache_data
def load_data():
    df_preco_barril = pd.read_excel('dados_petroleo_atuais.xlsx', sheet_name='preco_do_barril ')
    df_prophet = df_preco_barril.rename(columns={'data': 'ds', 'preco do barril': 'y'})
    return df_prophet

# Function to train the Prophet model
@st.cache_resource
def train_model(df):
    model = Prophet()
    model.fit(df)
    return model

# Load data and train the model
df_prophet = load_data()
model = train_model(df_prophet)

# Function to make prediction
def predict_price(trained_model, prediction_date):
    future = pd.DataFrame({'ds': [prediction_date]})
    forecast = trained_model.predict(future)
    predicted_price = forecast['yhat'].iloc[0]
    yhat_lower = forecast['yhat_lower'].iloc[0]
    yhat_upper = forecast['yhat_upper'].iloc[0]
    return predicted_price, yhat_lower, yhat_upper

st.title('Previsão do Preço do Barril de Petróleo')

st.header('Insira a data para a previsão')

# Date input for user
prediction_date = st.date_input('Selecione a data')

# Button to trigger prediction
if st.button('Obter Previsão'):
    predicted_price, lower_bound, upper_bound = predict_price(model, prediction_date)

    st.write(f'Data selecionada para previsão: {prediction_date}')
    st.info(f'Preço Previsto: ${predicted_price:.2f}')
    st.write(f'Intervalo de Confiança: ${lower_bound:.2f} - ${upper_bound:.2f}')
