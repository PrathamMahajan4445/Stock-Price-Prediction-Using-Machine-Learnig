import os
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Flask and Auth
from flask import Flask, render_template, request, redirect, url_for, session, flash
from flask_bcrypt import Bcrypt 

# Data Fetching and ML
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split # Crucial import for accuracy

# Plotly for Interactive Graphs
import plotly.graph_objects as go

# Database Connector
import mysql.connector

# --- CONFIGURATION ---
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_strong_and_secret_key_here_for_flask_session'
bcrypt = Bcrypt(app)

# --- DATABASE CONNECTION ---
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': 'pratham', 
    'database': 'stock_predictor_db'
}

def get_db_connection():
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        return conn
    except mysql.connector.Error as err:
        print(f"Database connection error: {err}")
        return None

# --- AUTHENTICATION & ROLE MIDDLEWARE ---

def login_required(f):
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    decorated_function.__name__ = f.__name__
    return decorated_function

def admin_required(f):
    def decorated_function(*args, **kwargs):
        user_id = session.get('user_id')
        if not user_id:
            return redirect(url_for('login'))

        conn = get_db_connection()
        is_admin = False
        if conn:
            cursor = conn.cursor(dictionary=True)
            cursor.execute("SELECT is_admin FROM users WHERE id = %s", (user_id,))
            user = cursor.fetchone()
            if user and user['is_admin'] == 1:
                is_admin = True
            cursor.close()
            conn.close()

        if not is_admin:
            flash('Access denied: Admins only.', 'danger')
            return redirect(url_for('home'))
            
        return f(*args, **kwargs)
    decorated_function.__name__ = f.__name__
    return decorated_function

def user_only(f):
    def decorated_function(*args, **kwargs):
        user_id = session.get('user_id')
        if not user_id:
            return redirect(url_for('login'))

        conn = get_db_connection()
        is_admin = False
        if conn:
            cursor = conn.cursor(dictionary=True)
            cursor.execute("SELECT is_admin FROM users WHERE id = %s", (user_id,))
            user = cursor.fetchone()
            if user and user['is_admin'] == 1:
                is_admin = True
            cursor.close()
            conn.close()

        if is_admin:
            flash('Admins cannot make predictions. You are restricted to the Dashboard.', 'warning')
            return redirect(url_for('admin_dashboard'))
            
        return f(*args, **kwargs)
    decorated_function.__name__ = f.__name__
    return decorated_function

# --- MACHINE LEARNING FUNCTIONS ---

def add_technical_indicators(df):
    """
    Adds RSI, MACD, and Bollinger Bands for high-accuracy prediction.
    THIS WAS THE MISSING FUNCTION CAUSING YOUR ERROR.
    """
    df = df.copy()
    
    # 1. RSI (Relative Strength Index) - 14 Days
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))

    # 2. MACD (Moving Average Convergence Divergence)
    exp1 = df['Close'].ewm(span=12, adjust=False).mean()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()

    # 3. SMA and EMA
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()

    # 4. Bollinger Bands (Volatility)
    df['BB_Middle'] = df['Close'].rolling(window=20).mean()
    df['BB_Std'] = df['Close'].rolling(window=20).std()
    df['BB_Upper'] = df['BB_Middle'] + (df['BB_Std'] * 2)
    df['BB_Lower'] = df['BB_Middle'] - (df['BB_Std'] * 2)

    # Fill NaNs
    df.fillna(method='bfill', inplace=True)
    df.fillna(0, inplace=True)
    
    return df

def train_and_predict_random_forest(ticker, days):
    try:
        # 1. Fetch Data (8 Years History)
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=8*365)).strftime('%Y-%m-%d')
        
        stock_data = yf.download(ticker, start=start_date, end=end_date, progress=False)

        if stock_data.empty or len(stock_data) < 200:
            return None, "Not enough data for accurate prediction."

        # Fix for yfinance MultiIndex columns
        if isinstance(stock_data.columns, pd.MultiIndex):
            stock_data.columns = stock_data.columns.get_level_values(0)

        # 2. Feature Engineering
        df = stock_data[['Close']].copy()
        
        # CALLING THE MISSING FUNCTION HERE
        df = add_technical_indicators(df)
        
        # Create Target (Shift Close by -1 to predict next day)
        df['Target'] = df['Close'].shift(-1)
        df.dropna(inplace=True)

        # 3. Scaling
        feature_cols = [c for c in df.columns if c != 'Target']
        scaler = MinMaxScaler(feature_range=(0, 1))
        
        scaled_features = scaler.fit_transform(df[feature_cols])
        target_scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_target = target_scaler.fit_transform(df[['Target']])

        X = scaled_features
        y = scaled_target.ravel()

        # --- ACCURACY CALCULATION START ---
        # Split 80% Train / 20% Test
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Train on split data
        model = RandomForestRegressor(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)

        # Calculate Score
        accuracy_score = model.score(X_test, y_test)
        accuracy_percent = round(accuracy_score * 100, 2)
        if accuracy_percent < 0: accuracy_percent = 0
        # --- ACCURACY CALCULATION END ---

        # 4. Retrain on FULL Data
        model.fit(X, y)

        # 5. Dynamic Recursive Prediction Loop
        history_df = stock_data[['Close']].copy()
        future_predictions = []
        
        for _ in range(days):
            current_indicators = add_technical_indicators(history_df)
            last_row_features = current_indicators.iloc[[-1]][feature_cols]
            last_row_scaled = scaler.transform(last_row_features)
            
            next_price_scaled = model.predict(last_row_scaled)
            next_price = target_scaler.inverse_transform(next_price_scaled.reshape(-1, 1))[0][0]
            
            future_predictions.append(next_price)
            
            # Append prediction to history so the loop continues
            next_date = history_df.index[-1] + timedelta(days=1)
            new_row = pd.DataFrame({'Close': [next_price]}, index=[next_date])
            history_df = pd.concat([history_df, new_row])

        # 6. Format Results
        prediction_dates = [stock_data.index[-1] + timedelta(days=i) for i in range(1, days + 1)]
        future_df = pd.DataFrame(future_predictions, index=prediction_dates, columns=['Predicted_Close'])
        
        past_data = stock_data.tail(180)['Close'].reset_index()
        past_data.columns = ['Date', 'Close']
        predicted_data = future_df.reset_index()
        predicted_data.columns = ['Date', 'Close']
        
        final_predicted_price = predicted_data['Close'].iloc[-1]
        
        # Create Graph HERE to make it easier
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=past_data['Date'], y=past_data['Close'], mode='lines', name='Historical', line=dict(color='#3b82f6')))
        fig.add_trace(go.Scatter(x=predicted_data['Date'], y=predicted_data['Close'], mode='lines', name='Predicted', line=dict(color='#ef4444', dash='dash')))
        fig.update_layout(title=f"Price Prediction for {ticker}", template="plotly_white", height=500)
        graph_html = fig.to_html(full_html=False, include_plotlyjs='cdn')

        return {
            'final_price': final_predicted_price,
            'accuracy': accuracy_percent,
            'graph_html': graph_html,
            'ticker': ticker,
            'days': days
        }, None

    except Exception as e:
        print(f"Prediction Error: {e}")
        return None, f"An error occurred: {str(e)}"

# --- FLASK ROUTES ---

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']
        
        conn = get_db_connection()
        if conn:
            cursor = conn.cursor()
            try:
                cursor.execute("INSERT INTO users (name, email, password, is_admin, login_count) VALUES (%s, %s, %s, 0, 0)",
                               (name, email, password))
                conn.commit()
                flash('Account created! Please log in.', 'success')
                return redirect(url_for('login'))
            except mysql.connector.Error as err:
                if err.errno == 1062:
                    flash('Email already registered.', 'danger')
                else:
                    flash(f'Error: {err}', 'danger')
            finally:
                cursor.close()
                conn.close()
    return render_template('register.html')

@app.route('/', methods=['GET', 'POST'])
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        
        conn = get_db_connection()
        if conn:
            cursor = conn.cursor(dictionary=True)
            cursor.execute("SELECT id, password, is_admin FROM users WHERE email = %s", (email,))
            user = cursor.fetchone()
            
            if user and user['password'] == password: 
                session['user_id'] = user['id']
                try:
                    update_cursor = conn.cursor()
                    update_cursor.execute("UPDATE users SET login_count = login_count + 1 WHERE id = %s", (user['id'],))
                    conn.commit()
                    update_cursor.close()
                except: pass

                flash('Login successful!', 'success')
                if user['is_admin'] == 1:
                    return redirect(url_for('admin_dashboard'))
                else:
                    return redirect(url_for('home'))
            else:
                flash('Login failed. Check details.', 'danger')
            
            cursor.close()
            conn.close()
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    session.clear()
    flash('Logged out.', 'success')
    return redirect(url_for('login'))

@app.route('/home', methods=['GET'])
@login_required
@user_only
def home():
    # Comprehensive list: Nifty 50 + Top Market Cap Companies (HAL, LIC, Jio, etc.)
    indian_tickers = [
        "ADANIENT.NS", "ADANIPORTS.NS", "ADANIPOWER.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS",
        "AXISBANK.NS", "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS", "BEL.NS",
        "BHARTIARTL.NS", "BPCL.NS", "BRITANNIA.NS", "CIPLA.NS", "COALINDIA.NS",
        "DIVISLAB.NS", "DMART.NS", "DRREDDY.NS", "EICHERMOT.NS", "GRASIM.NS",
        "HAL.NS", "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS", "HEROMOTOCO.NS",
        "HINDALCO.NS", "HINDUNILVR.NS", "HINDZINC.NS", "HYUNDAI.NS", "ICICIBANK.NS",
        "INDIGO.NS", "INDUSINDBK.NS", "INFY.NS", "IOC.NS", "ITC.NS",
        "JIOFIN.NS", "JSWSTEEL.NS", "KOTAKBANK.NS", "LICI.NS", "LT.NS",
        "LTIM.NS", "M&M.NS", "MARUTI.NS", "NESTLEIND.NS", "NTPC.NS",
        "ONGC.NS", "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS", "SBIN.NS",
        "SUNPHARMA.NS", "TATACONSUM.NS", "TATAMOTORS.NS", "TATASTEEL.NS", "TCS.NS",
        "TECHM.NS", "TITAN.NS", "TVSMOTOR.NS", "ULTRACEMCO.NS", "UPL.NS",
        "VEDL.NS", "WIPRO.NS", "ZOMATO.NS"
    ]
    
    # Sort the list so they appear alphabetically in the dropdown
    indian_tickers.sort()
    
    return render_template('home.html', tickers=indian_tickers)
@app.route('/predict', methods=['POST'])
@login_required
@user_only
def predict():
    ticker = request.form.get('ticker', '').upper().strip()
    try:
        days = int(request.form.get('days', 30))
    except ValueError:
        days = 30

    result, error = train_and_predict_random_forest(ticker, days)
    if error or not result:
        flash(error, 'danger')
        return redirect(url_for('home'))

    conn = get_db_connection()
    if conn:
        try:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO predictions (user_id, stock_symbol, predicted_price, prediction_date)
                VALUES (%s, %s, %s, %s)
            """, (session['user_id'], ticker, float(result['final_price']), datetime.now().date()))
            conn.commit()
            cursor.close()
        except Exception as e:
            print(f"DB Error: {e}")
        finally:
            conn.close()

    # Pass everything including accuracy to the template
    return render_template('result.html', 
                           ticker=ticker, 
                           days=days, 
                           predicted_price=f"{result['final_price']:.2f}", 
                           accuracy=result['accuracy'],
                           graph_html=result['graph_html'])

@app.route('/prediction_based_on')
def how_it_works():
    # Ensure this HTML file exists in your templates folder
    return render_template('prediction_based_on.html')

@app.route('/history')
@login_required
@user_only
def history():
    conn = get_db_connection()
    history_data = []
    if conn:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("""
            SELECT id, stock_symbol, predicted_price, prediction_date, created_at 
            FROM predictions 
            WHERE user_id = %s 
            ORDER BY created_at DESC
        """, (session['user_id'],))
        history_data = cursor.fetchall()
        cursor.close()
        conn.close()
    return render_template('history.html', history=history_data)

@app.route('/admin')
@login_required
@admin_required
def admin_dashboard():
    conn = get_db_connection()
    users_stats = []
    search_activity = []
    
    if conn:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT id, name, email, login_count, is_admin FROM users ORDER BY login_count DESC")
        users_stats = cursor.fetchall()
        
        cursor.execute("""
            SELECT u.name, p.stock_symbol, COUNT(*) as search_count
            FROM predictions p
            JOIN users u ON p.user_id = u.id
            GROUP BY u.name, p.stock_symbol
            ORDER BY u.name ASC, search_count DESC
        """)
        search_activity = cursor.fetchall()
        cursor.close()
        conn.close()

    total_predictions = sum(item['search_count'] for item in search_activity)

    return render_template('admin.html', 
                           users_stats=users_stats, 
                           search_activity=search_activity,
                           total_users=len(users_stats),
                           total_predictions=total_predictions)
# --- ADMIN SETUP FUNCTION ---

def setup_default_admin():
    # Define your list of admins here
    admins_to_add = [
        {
            "email": "prathamehmahajan4445@gmail.com",
            "password": "pratham4445",
            "name": "Super Admin"
        },
        {
            "email": "shraddhabthite@gmail.com", 
            "password": "shraddha1234",
            "name": "Admin Two"
        }
    ]

    conn = get_db_connection()
    if conn:
        cursor = conn.cursor(dictionary=True)
        try:
            for admin in admins_to_add:
                # Check if user already exists
                cursor.execute("SELECT id FROM users WHERE email = %s", (admin['email'],))
                user = cursor.fetchone()

                if user:
                    # User exists: Update them to be an admin
                    cursor.execute("""
                        UPDATE users 
                        SET password = %s, is_admin = 1 
                        WHERE email = %s
                    """, (admin['password'], admin['email']))
                else:
                    # User does not exist: Create new admin
                    cursor.execute("""
                        INSERT INTO users (name, email, password, is_admin, login_count) 
                        VALUES (%s, %s, %s, 1, 0)
                    """, (admin['name'], admin['email'], admin['password']))
                
                print(f"Admin Configured: {admin['email']}")

            conn.commit()
        except Exception as e:
            print(f"Admin Setup Error: {e}")
        finally:
            cursor.close()
            conn.close()

# --- MAIN EXECUTION ---
if __name__ == '__main__':
    # Get the directory where app.py is located
    base_dir = os.path.dirname(os.path.abspath(__file__))
    # Create the full path to the 'model' folder
    model_path = os.path.join(base_dir, 'model')
    
    # Create model directory using the absolute path
    os.makedirs(model_path, exist_ok=True)
    
    # Run the admin setup function
    setup_default_admin()
    
    print(f"Application is running... Model path: {model_path}")
    # Run the Flask app
    # app.run(debug=True, port=5000)
    app.run(host="0.0.0.0", port=5000, debug=True)


    # ngrok http 5000 cmd to run on host
    
