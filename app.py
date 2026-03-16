from flask import Flask, render_template, request, jsonify, session
import numpy as np
import joblib
import os
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'fake-account-detector-secret-key-2024'

# Global variables
model = None
label_encoder = None
feature_columns = None
reports = []

def load_model():
    """Load the trained model"""
    global model, label_encoder, feature_columns
    try:
        if not os.path.exists('fake_account_model.pkl'):
            print("❌ Model file not found. Please run model_training.py first.")
            return False
            
        model_data = joblib.load('fake_account_model.pkl')
        model = model_data['model']
        label_encoder = model_data['label_encoder']
        feature_columns = model_data['feature_columns']
        print("✅ Model loaded successfully!")
        return True
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

def predict_account(account_data):
    """Predict account type"""
    if model is None:
        return {'error': 'Model not loaded. Please train the model first.'}
    
    try:
        # Prepare features in the correct order
        features = np.array([[
            account_data['followers'],
            account_data['following'],
            account_data['following_followers_ratio'],
            account_data['posts'],
            account_data['posts_followers_ratio'],
            account_data['has_bio'],
            account_data['has_profile_pic'],
            account_data['has_external_link'],
            account_data['mutual_friends'],
            account_data['has_threads']
        ]])
        
        # Make prediction
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0]
        
        result = {
            'prediction': label_encoder.inverse_transform([prediction])[0],
            'confidence': round(max(probability) * 100, 2),
            'probabilities': {
                label: round(prob * 100, 2) 
                for label, prob in zip(label_encoder.classes_, probability)
            },
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        return result
    except Exception as e:
        return {'error': f'Prediction error: {str(e)}'}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['GET', 'POST'])
def detect():
    if request.method == 'POST':
        try:
            # Get form data with defaults
            account_data = {
                'followers': int(request.form.get('followers', 0)),
                'following': int(request.form.get('following', 0)),
                'posts': int(request.form.get('posts', 0)),
                'mutual_friends': int(request.form.get('mutual_friends', 0)),
                'has_bio': 1 if request.form.get('has_bio') == 'yes' else 0,
                'has_profile_pic': 1 if request.form.get('has_profile_pic') == 'yes' else 0,
                'has_external_link': 1 if request.form.get('has_external_link') == 'yes' else 0,
                'has_threads': 1 if request.form.get('has_threads') == 'yes' else 0,
            }
            
            # Calculate ratios (handle division by zero)
            followers = max(account_data['followers'], 1)  # Avoid division by zero
            account_data['following_followers_ratio'] = account_data['following'] / followers
            account_data['posts_followers_ratio'] = account_data['posts'] / followers
            
            # Make prediction
            result = predict_account(account_data)
            
            if 'error' in result:
                return render_template('detect.html', error=result['error'])
            
            # Store in session
            session['last_prediction'] = result
            session['account_data'] = account_data
            
            return render_template('result.html', result=result, account_data=account_data)
            
        except Exception as e:
            return render_template('detect.html', error=f"Error: {str(e)}")
    
    return render_template('detect.html')

@app.route('/report', methods=['GET', 'POST'])
def report_account():
    if request.method == 'POST':
        try:
            report_data = {
                'id': len(reports) + 1,
                'username': request.form.get('username', '').strip(),
                'platform': request.form.get('platform', 'instagram'),
                'reason': request.form.get('reason', ''),
                'description': request.form.get('description', ''),
                'evidence': request.form.get('evidence', ''),
                'reporter_email': request.form.get('reporter_email', ''),
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'status': 'Pending'
            }
            
            # Add prediction if available
            if 'last_prediction' in session:
                report_data['prediction'] = session['last_prediction']
            
            reports.append(report_data)
            
            return render_template('report.html', success=True, report_id=len(reports))
        
        except Exception as e:
            return render_template('report.html', error=str(e))
    
    return render_template('report.html')

@app.route('/admin')
def admin_dashboard():
    return render_template('admin.html', reports=reports, total_reports=len(reports))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Prepare account data with defaults
        account_data = {
            'followers': int(data.get('followers', 0)),
            'following': int(data.get('following', 0)),
            'posts': int(data.get('posts', 0)),
            'mutual_friends': int(data.get('mutual_friends', 0)),
            'has_bio': 1 if data.get('has_bio', False) else 0,
            'has_profile_pic': 1 if data.get('has_profile_pic', True) else 0,
            'has_external_link': 1 if data.get('has_external_link', False) else 0,
            'has_threads': 1 if data.get('has_threads', False) else 0,
        }
        
        # Calculate ratios
        followers = max(account_data['followers'], 1)
        account_data['following_followers_ratio'] = account_data['following'] / followers
        account_data['posts_followers_ratio'] = account_data['posts'] / followers
        
        result = predict_account(account_data)
        
        if 'error' in result:
            return jsonify(result), 500
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/stats')
def api_stats():
    """API endpoint for statistics"""
    status_count = {}
    for report in reports:
        status = report.get('status', 'Pending')
        status_count[status] = status_count.get(status, 0) + 1
    
    return jsonify({
        'total_reports': len(reports),
        'reports_by_status': status_count,
        'model_loaded': model is not None
    })

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'total_reports': len(reports),
        'timestamp': datetime.now().isoformat()
    })

if __name__ == '__main__':
    # Load model when starting the app
    print("🚀 Starting Fake Account Detector...")
    if load_model():
        print("✅ Application ready!")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("❌ Failed to load model. Please check if model_training.py was run successfully.")