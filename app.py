from flask import Flask, render_template, request, jsonify, session, make_response, redirect, url_for
import pickle
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
import plotly.graph_objects as go
import plotly.express as px
import plotly
import json
import io
import os
from functools import wraps

app = Flask(__name__)
app.secret_key = 'toxic_classifier_secret_key_2024'

# --- Persistent User Store ---
USER_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'users.json')

def load_users():
    if not os.path.exists(USER_DB_PATH):
        # Default admin account
        with open(USER_DB_PATH, 'w') as f:
            json.dump({"admin": "admin123"}, f)
    with open(USER_DB_PATH, 'r') as f:
        return json.load(f)

def save_user(username, password):
    users = load_users()
    users[username] = password
    with open(USER_DB_PATH, 'w') as f:
        json.dump(users, f)

# --- Auth Decorator ---
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# ─── Constants ───────────────────────────────────────────────────────────────
TOXIC_WORDS = {
    'profanity':    ['fuck', 'shit', 'ass', 'damn', 'bitch'],
    'hate_speech':  ['racist', 'nigger', 'nazi', 'faggot', 'retard'],
    'insults':      ['idiot', 'stupid', 'dumb', 'moron', 'loser'],
    'threats':      ['kill', 'die', 'murder', 'hurt', 'attack'],
    'harassment':   ['stalker', 'creep', 'pervert', 'harassment'],
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ─── Model loader (lazy, cached in app context) ───────────────────────────────
_model = None
_vectorizer = None

def get_model():
    global _model, _vectorizer
    if _model is None:
        _model = load_model(os.path.join(BASE_DIR, 'toxic_comment_model.h5'))
        with open(os.path.join(BASE_DIR, 'tfidf_vectorizer.pkl'), 'rb') as f:
            _vectorizer = pickle.load(f)
    return _model, _vectorizer

# ─── Core ML helpers ──────────────────────────────────────────────────────────
def predict_toxicity(text, model, vectorizer):
    vec = vectorizer.transform([text])
    return float(model.predict(vec.toarray())[0][0])

def identify_toxic_words(text):
    text_lower = text.lower()
    found = {}
    for category, words in TOXIC_WORDS.items():
        hits = [w for w in words if w in text_lower]
        if hits:
            found[category] = hits
    return found

# ─── Chart builders ───────────────────────────────────────────────────────────
def make_gauge(probability):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': '#aaa'},
            'bar': {'color': '#ff4757' if probability > 0.5 else '#2ed573'},
            'bgcolor': 'rgba(0,0,0,0)',
            'steps': [
                {'range': [0, 50],  'color': 'rgba(46,213,115,0.15)'},
                {'range': [50, 100],'color': 'rgba(255,71,87,0.15)'},
            ],
            'threshold': {
                'line': {'color': '#ff4757', 'width': 3},
                'thickness': 0.75,
                'value': 50,
            },
        },
        title={'text': 'Toxicity Probability (%)', 'font': {'color': '#e0e0e0', 'size': 16}},
        number={'font': {'color': '#ff4757' if probability > 0.5 else '#2ed573', 'size': 40}},
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': '#e0e0e0'},
        margin=dict(l=20, r=20, t=60, b=20),
        height=280,
    )
    return json.loads(plotly.io.to_json(fig))

def make_toxic_bar(toxic_words_dict):
    colors = ['#ff4757', '#ff6b81', '#ffa502', '#eccc68', '#a29bfe']
    categories = list(toxic_words_dict.keys())
    counts = [len(v) for v in toxic_words_dict.values()]
    fig = go.Figure(go.Bar(
        x=categories,
        y=counts,
        marker_color=colors[:len(categories)],
        marker_line_color='rgba(255,255,255,0.3)',
        marker_line_width=1,
    ))
    fig.update_layout(
        title={'text': 'Toxic Words by Category', 'font': {'color': '#e0e0e0'}},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': '#aaa'},
        xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
        margin=dict(l=20, r=20, t=50, b=20),
        height=260,
    )
    return json.loads(plotly.io.to_json(fig))

def make_history_chart(history):
    fig = go.Figure()
    
    # Add flow area
    fig.add_trace(go.Scatter(
        x=list(range(len(history))),
        y=history['probability'],
        mode='lines+markers',
        name='Toxicity',
        fill='tozeroy',
        fillcolor='rgba(83, 82, 237, 0.15)',
        line=dict(color='#5352ed', width=3, shape='spline'),
        marker=dict(
            size=8, 
            color='#5352ed', 
            line=dict(color='#fff', width=1)
        ),
        hovertemplate='Prediction %{x}<br>Probability: %{y:.2%}<extra></extra>'
    ))
    
    fig.update_layout(
        title={'text': 'Toxicity Flow History', 'font': {'color': '#e0e0e0'}},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': '#aaa'},
        xaxis=dict(
            title='Prediction Sequential', 
            gridcolor='rgba(255,255,255,0.05)',
            showgrid=True,
            zeroline=False
        ),
        yaxis=dict(
            title='Toxicity Level', 
            range=[0, 1], 
            gridcolor='rgba(255,255,255,0.05)',
            tickformat='.0%',
            showgrid=True,
            zeroline=False
        ),
        margin=dict(l=20, r=20, t=50, b=20),
        height=280,
        hovermode='x unified'
    )
    return json.loads(plotly.io.to_json(fig))

def make_word_trend_chart(history):
    # Flatten history into a word frequency map over time
    word_series = {}
    
    for i, entry in enumerate(history):
        # entry['toxic_words'] might be a dict: {category: [words]}
        words_this_step = []
        if 'toxic_words' in entry:
            for words in entry['toxic_words'].values():
                words_this_step.extend(words)
        
        # Track counts for each unique word found in the entire history
        for word in words_this_step:
            if word not in word_series:
                word_series[word] = [0] * len(history)
            word_series[word][i] += 1

    fig = go.Figure()
    colors = ['#ff4757', '#2ed573', '#5352ed', '#ffa502', '#7bed9f', '#ff6b81']
    
    for idx, (word, counts) in enumerate(word_series.items()):
        # Cumulative sum to show trend? Or just frequency at each step?
        # Let's do frequency with a rolling average or just raw peaks
        fig.add_trace(go.Scatter(
            x=list(range(len(history))),
            y=counts,
            mode='lines+markers',
            name=word,
            line=dict(shape='spline', width=2, color=colors[idx % len(colors)]),
            marker=dict(size=6)
        ))

    fig.update_layout(
        title={'text': 'Word Frequency Trends', 'font': {'color': '#e0e0e0'}},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': '#aaa'},
        xaxis=dict(title='Prediction #', gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(title='Frequency', gridcolor='rgba(255,255,255,0.05)', dtick=1),
        margin=dict(l=20, r=20, t=50, b=20),
        height=280,
        legend=dict(font=dict(size=10, color='#eee'), bgcolor='rgba(0,0,0,0)')
    )
    return json.loads(plotly.io.to_json(fig))

# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        users = load_users()
        if username in users and users[username] == password:
            session['user'] = username
            if 'history' not in session:
                session['history'] = []
            return redirect(url_for('index'))
        else:
            return render_template('login.html', error="Invalid username or password")
            
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if not username or not password:
            return render_template('register.html', error="Username and password are required")
        
        users = load_users()
        if username in users:
            return render_template('register.html', error="Username already exists")
        
        save_user(username, password)
        return render_template('login.html', success="Registration successful! Please log in with your new account.")
        
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.pop('user', None)
    session.pop('history', None)
    return redirect(url_for('login'))

@app.route('/')
@login_required
def index():
    if 'history' not in session:
        session['history'] = []
    return render_template('index.html')

@app.route('/report')
@login_required
def report():
    history = session.get('history', [])
    if not history:
        return redirect(url_for('index'))
    
    df = pd.DataFrame(history)
    stats = {
        'total': len(history),
        'toxic': sum(1 for h in history if h['probability'] > 0.5),
        'non_toxic': sum(1 for h in history if h['probability'] <= 0.5),
    }
    
    # Pass objects directly so Jinja can check truthiness correctly
    gauge = make_gauge(history[-1]['probability']) if history else None
    flow = make_history_chart(df) if len(history) > 1 else None
    trends = make_word_trend_chart(history) if any('toxic_words' in h for h in history) else None
    
    return render_template('report.html', 
                           history=history, 
                           stats=stats, 
                           gauge=gauge, 
                           flow=flow,
                           trends=trends)

@app.route('/analyze', methods=['POST'])
@login_required
def analyze():
    data = request.get_json()
    comment = (data or {}).get('comment', '').strip()

    if not comment:
        return jsonify({'error': 'Please enter a comment to analyze.'}), 400

    word_count = len(comment.split())
    if word_count > 200:
        return jsonify({'error': f'Please limit your text to 200 words. Current word count: {word_count}'}), 400

    try:
        model, vectorizer = get_model()
    except Exception as e:
        return jsonify({'error': f'Model load error: {str(e)}'}), 500

    probability  = predict_toxicity(comment, model, vectorizer)
    toxic_words  = identify_toxic_words(comment)

    # Update session history
    history = session.get('history', [])
    history.append({
        'text': comment, 
        'probability': round(probability, 4),
        'toxic_words': toxic_words
    })
    session['history'] = history
    session.modified = True

    # Build response
    result = {
        'probability': probability,
        'probability_pct': f'{probability:.2%}',
        'is_toxic': probability > 0.5,
        'toxic_words': toxic_words,
        'gauge_chart': make_gauge(probability),
        'history': history,
        'stats': {
            'total': len(history),
            'toxic': sum(1 for h in history if h['probability'] > 0.5),
            'non_toxic': sum(1 for h in history if h['probability'] <= 0.5),
        },
    }

    if toxic_words:
        result['toxic_bar_chart'] = make_toxic_bar(toxic_words)
    if len(history) > 1:
        df = pd.DataFrame(history)
        result['history_chart'] = make_history_chart(df)
        result['word_trend_chart'] = make_word_trend_chart(history)

    return jsonify(result)

@app.route('/clear', methods=['POST'])
@login_required
def clear():
    session['history'] = []
    session.modified = True
    return jsonify({'ok': True})

@app.route('/download')
def download():
    history = session.get('history', [])
    if not history:
        return jsonify({'error': 'No history'}), 400
    df = pd.DataFrame(history)
    csv = df.to_csv(index=False)
    resp = make_response(csv)
    resp.headers['Content-Disposition'] = 'attachment; filename=prediction_history.csv'
    resp.headers['Content-Type'] = 'text/csv'
    return resp

if __name__ == '__main__':
    app.run(debug=True, port=5000, use_reloader=False)
