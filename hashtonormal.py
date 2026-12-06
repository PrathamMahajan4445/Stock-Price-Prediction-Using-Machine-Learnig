from flask_bcrypt import Bcrypt

# Initialize Bcrypt (this requires a Flask app instance, so we mock it briefly)
class MockApp:
    config = {'SECRET_KEY': 'temporary'}
app = MockApp()
bcrypt = Bcrypt(app)

# The password you want to use
test_password = "admin123"

# Generate the hash
hashed_password = bcrypt.generate_password_hash(test_password).decode('utf-8')

print(f"Original Password: {test_password}")
print(f"Bcrypt Hash to use in DB: {hashed_password}")

# Example usage: check if the password is correct
is_correct = bcrypt.check_password_hash(hashed_password, test_password)
print(f"Verification Check (should be True): {is_correct}")


# import os
# import json
# import numpy as np
# import pandas as pd
# from datetime import datetime, timedelta

# # Flask and Auth
# from flask import Flask, render_template, request, redirect, url_for, session, flash
# from flask_bcrypt import Bcrypt

# # Data Fetching and ML
# import yfinance as yf
# from sklearn.preprocessing import MinMaxScaler
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestRegressor

# # Plotly for Interactive Graphs
# import plotly.graph_objects as go
# from plotly.subplots import make_subplots

# # Database Connector (Mocked for environment portability)
# import mysql.connector

# # --- CONFIGURATION ---
# app = Flask(__name__)
# # A strong secret key is essential for secure sessions
# app.config['SECRET_KEY'] = 'your_strong_and_secret_key_here_for_flask_session'
# bcrypt = Bcrypt(app)

# # --- DATABASE CONNECTION (MOCK/PLACEHOLDER) ---
# # NOTE: Replace these with your actual MySQL credentials for deployment
# DB_CONFIG = {
#     'host': 'localhost',
#     'user': 'root',
#     'password': 'pratham',
#     'database': 'stock_predictor_db'
# }

# def get_db_connection():
#     """Establishes a connection to the MySQL database."""
#     try:
#         conn = mysql.connector.connect(**DB_CONFIG)
#         return conn
#     except mysql.connector.Error as err:
#         # In a real app, you would log this error and handle it gracefully
#         print(f"Database connection error: {err}")
#         return None

# # --- AUTHENTICATION MIDDLEWARE ---

# def login_required(f):
#     """Decorator to protect routes that require user login."""
#     def decorated_function(*args, **kwargs):
#         if 'user_id' not in session:
#             flash('Please log in to access this page.', 'warning')
#             return redirect(url_for('login'))
#         return f(*args, **kwargs)
#     decorated_function.__name__ = f.__name__
#     return decorated_function

# def admin_required(f):
#     """Decorator to protect admin routes (simplistic check)."""
#     def decorated_function(*args, **kwargs):
#         # Simplistic check: assumes admin user_id is 1. Adjust as needed.
#         if session.get('user_id') != 1:
#             flash('Access denied: You need administrative privileges.', 'danger')
#             return redirect(url_for('home'))
#         return f(*args, **kwargs)
#     decorated_function.__name__ = f.__name__
#     return decorated_function

# # --- MACHINE LEARNING FUNCTIONS ---

# def train_and_predict_random_forest(ticker, days=30):
#     """
#     Fetches stock data, trains a Random Forest Regressor, and predicts future prices.
    
#     The model is trained to predict the closing price based on lagged closing prices.
#     """
#     try:
#         # 1. Fetch Data
#         end_date = datetime.now().strftime('%Y-%m-%d')
#         start_date = (datetime.now() - timedelta(days=5*365)).strftime('%Y-%m-%d')
#         stock_data = yf.download(ticker, start=start_date, end=end_date, progress=False)

#         if stock_data.empty:
#             return None, "No data found for the specified ticker."

#         # Use only the Close price for simplicity (can be extended)
#         df = stock_data[['Close']].copy()

#         # 2. Preprocessing & Feature Engineering: Create lagged features
#         lookback_days = 20 # Number of previous days to use as features
#         for i in range(1, lookback_days + 1):
#             df[f'Close_Lag_{i}'] = df['Close'].shift(i)
        
#         # Drop NaN values created by lagging
#         df.dropna(inplace=True)
        
#         # 3. Scaling
#         scaler = MinMaxScaler(feature_range=(0, 1))
#         scaled_data = scaler.fit_transform(df)
        
#         # Define X and y (Features and Target)
#         X = scaled_data[:, 1:] # All lagged features
#         y = scaled_data[:, 0]  # Current Close price (target)

#         # 4. Train Model (Using the entire historical dataset for training robustness)
#         model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
#         model.fit(X, y)

#         # 5. Prediction Preparation
#         # Get the last 'lookback_days' of actual data to seed the prediction loop
#         last_n_days_scaled = scaled_data[-lookback_days:]
#         current_features_scaled = last_n_days_scaled[-1, 1:].reshape(1, -1) 
        
#         future_predictions_scaled = []
#         last_close_price = scaled_data[-1, 0] # Last known scaled close price
        
#         # Iterative Prediction Loop (Predicting day 1, then using that to predict day 2, etc.)
#         for _ in range(days):
#             # The next feature set is the current feature set, shifted, with the last known 
#             # (or predicted) closing price added to the start (the t-1 position).
#             # We construct the new feature set from the last_n_days_scaled array
            
#             # The next input feature vector (t-1, t-2, ... t-20)
#             # t-1 will be the last_close_price, t-2 will be the previous t-1, etc.
#             new_input = np.insert(current_features_scaled[0, :-1], 0, last_close_price).reshape(1, -1)

#             # Predict the next day's price
#             next_day_scaled = model.predict(new_input)[0]
            
#             # Append the prediction
#             future_predictions_scaled.append(next_day_scaled)
            
#             # Update for the next iteration
#             last_close_price = next_day_scaled
#             current_features_scaled = new_input # The new input for the next loop

#         # 6. Inverse Scaling
#         # To invert scale, we need the prediction and the corresponding features used for scaling (which were all 1s and 0s in X)
#         # We must reconstruct a dummy array that matches the shape of the original scaled data (1 + lookback_days columns)
        
#         # Create a dummy array with predictions in the 'Close' column (index 0) and zeros elsewhere
#         dummy_data = np.zeros((days, lookback_days + 1))
#         dummy_data[:, 0] = future_predictions_scaled
        
#         # Inverse transform the entire dummy array
#         future_predictions = scaler.inverse_transform(dummy_data)[:, 0]

#         # 7. Compile Results
#         prediction_dates = [stock_data.index[-1] + timedelta(days=i) for i in range(1, days + 1)]
        
#         future_df = pd.DataFrame(future_predictions, index=prediction_dates, columns=['Predicted_Close'])
        
#         # Historical data for the graph (last 180 days)
#         past_data = stock_data.tail(180)['Close'].reset_index()
#         past_data.columns = ['Date', 'Close']
        
#         # Predicted data
#         predicted_data = future_df.reset_index()
#         predicted_data.columns = ['Date', 'Close']
        
#         # Last predicted price
#         final_predicted_price = predicted_data['Close'].iloc[-1]
        
#         return {
#             'final_price': final_predicted_price,
#             'past_data_json': past_data.to_json(orient='records', date_format='iso'),
#             'predicted_data_json': predicted_data.to_json(orient='records', date_format='iso'),
#             'ticker': ticker,
#             'days': days
#         }, None

#     except Exception as e:
#         print(f"Prediction Error: {e}")
#         return None, f"An error occurred during prediction: {str(e)}"

# # --- PLOTLY GRAPH GENERATION ---

# def create_prediction_plot(past_data_json, predicted_data_json, ticker):
#     """
#     Generates an interactive Plotly graph (Candlestick + Prediction Line).
#     Returns the HTML div string for embedding.
#     """
#     # Load data from JSON strings
#     past_df = pd.read_json(past_data_json, orient='records')
#     predicted_df = pd.read_json(predicted_data_json, orient='records')
    
#     # Ensure 'Date' columns are datetime objects
#     past_df['Date'] = pd.to_datetime(past_df['Date'])
#     predicted_df['Date'] = pd.to_datetime(predicted_df['Date'])

#     fig = go.Figure()

#     # 1. Historical Close Price (Line)
#     fig.add_trace(go.Scatter(
#         x=past_df['Date'], 
#         y=past_df['Close'], 
#         mode='lines',
#         name='Historical Close Price',
#         line=dict(color='#3b82f6', width=2)
#     ))

#     # 2. Predicted Price (Line)
#     fig.add_trace(go.Scatter(
#         x=predicted_df['Date'], 
#         y=predicted_df['Close'], 
#         mode='lines',
#         name='Predicted Price',
#         line=dict(color='#ef4444', width=3, dash='dash')
#     ))

#     # Add a marker for the prediction start point
#     start_date = past_df['Date'].iloc[-1]
#     start_price = past_df['Close'].iloc[-1]
#     fig.add_trace(go.Scatter(
#         x=[start_date],
#         y=[start_price],
#         mode='markers',
#         name='Start of Prediction',
#         marker=dict(size=10, color='black', symbol='circle')
#     ))
    
#     # Add a vertical line to separate past and future
#     fig.add_shape(type="line",
#         x0=start_date, y0=past_df['Close'].min() * 0.98, x1=start_date, y1=past_df['Close'].max() * 1.02,
#         line=dict(color="#6b7280", width=1, dash="dot")
#     )

#     # Update Layout
#     fig.update_layout(
#         title={
#             'text': f"Price Prediction for {ticker}",
#             'y':0.9,
#             'x':0.5,
#             'xanchor': 'center',
#             'yanchor': 'top'
#         },
#         xaxis_title="Date",
#         yaxis_title="Price (INR)",
#         xaxis_rangeslider_visible=False,
#         template="plotly_white",
#         hovermode="x unified",
#         margin=dict(l=40, r=40, t=80, b=40),
#         height=500
#     )

#     return fig.to_html(full_html=False, include_plotlyjs='cdn')

# # --- FLASK ROUTES ---

# # --- Authentication Routes ---

# @app.route('/register', methods=['GET', 'POST'])
# def register():
#     if request.method == 'POST':
#         name = request.form['name']
#         email = request.form['email']
#         password = request.form['password']
        
#         # hashed_password = bcrypt.generate_password_hash(password).decode('utf-8')
#         hashed_password = password

#         conn = get_db_connection()
#         if conn:
#             cursor = conn.cursor()
#             try:
#                 # Insert new user
#                 cursor.execute("INSERT INTO users (name, email, password) VALUES (%s, %s, %s)",
#                                (name, email, hashed_password))
#                 conn.commit()
#                 flash('Account created successfully! Please log in.', 'success')
#                 return redirect(url_for('login'))
#             except mysql.connector.Error as err:
#                 if err.errno == 1062: # Duplicate entry error
#                     flash('That email is already registered.', 'danger')
#                 else:
#                     flash('An error occurred during registration.', 'danger')
#                     print(f"Registration DB Error: {err}")
#             finally:
#                 cursor.close()
#                 conn.close()
#         else:
#             flash('Could not connect to the database.', 'danger')
            
#     return render_template('register.html')

# @app.route('/', methods=['GET', 'POST'])
# @app.route('/login', methods=['GET', 'POST'])
# def login():
#     if request.method == 'POST':
#         email = request.form['email']
#         password = request.form['password']
        
#         conn = get_db_connection()
#         if conn:
#             cursor = conn.cursor(dictionary=True)
#             cursor.execute("SELECT id, password FROM users WHERE email = %s", (email,))
#             user = cursor.fetchone()
#             cursor.close()
#             conn.close()
            
           
#             if user and user['password'] == password:

#                 session['user_id'] = user['id']
#                 flash('Login successful!', 'success')
#                 return redirect(url_for('home'))
#             else:
#                 flash('Login failed. Check email and password.', 'danger')
#         else:
#             flash('Could not connect to the database.', 'danger')
            
#     return render_template('login.html')

# @app.route('/logout')
# @login_required
# def logout():
#     session.clear()
#     flash('You have been logged out.', 'success')
#     return redirect(url_for('login'))

# # --- Main Application Routes ---

# # @app.route('/home', methods=['GET'])
# # @login_required
# # def home():
# #     # Placeholder for popular Indian stock tickers
# #     indian_tickers = [
# #         "TCS.NS", "RELIANCE.NS", "INFY.NS", "HDFCBANK.NS", "ITC.NS", 
# #         "HINDUNILVR.NS", "KOTAKBANK.NS", "BHARTIARTL.NS"
# #     ]
# #     return render_template('home.html', tickers=indian_tickers)
# @app.route('/home', methods=['GET'])
# @login_required
# def home():
#     # Placeholder for popular Indian stock tickers (Updated with more companies)
#     indian_tickers = [
#         # Top Companies (Nifty 50 constituents)
#         "RELIANCE.NS",      # Reliance Industries
#         "TCS.NS",           # Tata Consultancy Services
#         "HDFCBANK.NS",      # HDFC Bank
#         "INFY.NS",          # Infosys
#         "ICICIBANK.NS",     # ICICI Bank  <-- NEW
#         "HINDUNILVR.NS",    # Hindustan Unilever
#         "KOTAKBANK.NS",     # Kotak Mahindra Bank
#         "BHARTIARTL.NS",    # Bharti Airtel
#         "ITC.NS",           # ITC Limited
#         "LT.NS",            # Larsen & Toubro  <-- NEW
#         "SBIN.NS",          # State Bank of India  <-- NEW
#         "BAJFINANCE.NS",    # Bajaj Finance  <-- NEW
#         "ASIANPAINT.NS",    # Asian Paints  <-- NEW
#         "MARUTI.NS",        # Maruti Suzuki India  <-- NEW
#         "SUNPHARMA.NS",     # Sun Pharmaceutical Industries  <-- NEW
#         "NESTLEIND.NS",     # Nestle India  <-- NEW
#         "TITAN.NS",         # Titan Company  <-- NEW
#         "HCLTECH.NS",       # HCL Technologies  <-- NEW
#         "AXISBANK.NS",      # Axis Bank  <-- NEW
#         "ULTRACEMCO.NS"     # UltraTech Cement  <-- NEW
        
#     ]
#     return render_template('home.html', tickers=indian_tickers)

# @app.route('/predict', methods=['POST'])
# @login_required
# def predict():
#     ticker = request.form['ticker'].upper()
#     days = int(request.form['days'])
    
#     if not ticker or days <= 0 or days > 365:
#         flash('Invalid stock ticker or prediction days (must be between 1 and 365).', 'danger')
#         return redirect(url_for('home'))

#     # 1. Run ML Prediction
#     prediction_result, error = train_and_predict_random_forest(ticker, days)
    
#     if error:
#         flash(f'Prediction failed for {ticker}: {error}', 'danger')
#         return redirect(url_for('home'))

#     # 2. Store Prediction History
#     user_id = session['user_id']
#     conn = get_db_connection()
#     if conn:
#         cursor = conn.cursor()
#         try:
#             cursor.execute("""
#                 INSERT INTO predictions (user_id, ticker, predicted_price, predicted_days, actual_data, predicted_data)
#                 VALUES (%s, %s, %s, %s, %s, %s)
#             """, (
#                 user_id,
#                 ticker,
#                 prediction_result['final_price'],
#                 days,
#                 prediction_result['past_data_json'],
#                 prediction_result['predicted_data_json']
#             ))
#             conn.commit()
#         except mysql.connector.Error as err:
#             print(f"DB save error: {err}")
#             flash('Prediction history could not be saved.', 'warning')
#         finally:
#             cursor.close()
#             conn.close()

#     # 3. Generate Plotly Graph
#     graph_html = create_prediction_plot(
#         prediction_result['past_data_json'],
#         prediction_result['predicted_data_json'],
#         ticker
#     )

#     return render_template('result.html', 
#                            ticker=ticker, 
#                            days=days, 
#                            predicted_price=f"{prediction_result['final_price']:.2f}",
#                            graph_html=graph_html)

# # # --- History Route ---
# # @app.route('/history')
# # @login_required
# # def history():
# #     user_id = session['user_id']
# #     history_data = []
    
# #     conn = get_db_connection()
# #     if conn:
# #         cursor = conn.cursor(dictionary=True)
# #         cursor.execute("""
# #             SELECT id, ticker, predicted_price, predicted_days, prediction_date 
# #             FROM predictions 
# #             WHERE user_id = %s 
# #             ORDER BY prediction_date DESC
# #         """, (user_id,))
# #         history_data = cursor.fetchall()
# #         cursor.close()
# #         conn.close()
        
# #     return render_template('history.html', history=history_data)# CORRECTED CODE:
# @app.route('/history')
# @login_required
# def history():
#     user_id = session['user_id']
#     history_data = []
    
#     conn = get_db_connection()
#     if conn:
#         cursor = conn.cursor(dictionary=True)
#         cursor.execute("""
#             SELECT id, ticker, predicted_price, predicted_days, prediction_date 
#             FROM predictions 
#             WHERE user_id = %s 
#             ORDER BY prediction_date DESC
#         """, (user_id,))
        
#         history_data = cursor.fetchall()
#         cursor.close()
#         conn.close()
        
#     return render_template('history.html', history=history_data)


# # --- Admin Dashboard Route ---
# @app.route('/admin')
# @login_required
# @admin_required
# def admin_dashboard():
#     # MOCK/PLACEHOLDER ADMIN DATA
#     total_users = 120
#     total_predictions = 850
#     most_searched_stock = "TCS.NS (78 times)"

#     # Simple Plotly Chart for illustrative purpose
#     data = [
#         go.Bar(x=['TCS.NS', 'RELIANCE.NS', 'INFY.NS', 'HDFCBANK.NS',], y=[78, 55, 40, 30])
#     ]
#     layout = go.Layout(
#         title='Top 4 Most Predicted Stocks',
#         xaxis_title='Stock Ticker',
#         yaxis_title='Prediction Count',
#         template='plotly_white'
#     )
#     fig = go.Figure(data=data, layout=layout)
#     admin_chart_html = fig.to_html(full_html=False, include_plotlyjs='cdn')

#     return render_template('admin_dashboard.html', 
#                            total_users=total_users, 
#                            total_predictions=total_predictions, 
#                            most_searched_stock=most_searched_stock,
#                            admin_chart_html=admin_chart_html)


# if __name__ == '__main__':
#     # Ensure the model directory exists (though the model is trained in memory)
#     os.makedirs('model', exist_ok=True)
#     print("Application is running. Use /login to access the authentication page.")
#     # For actual deployment, use '0.0.0.0' and a production WSGI server
#     app.run(debug=True, port=5000)
