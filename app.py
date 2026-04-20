from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify, send_from_directory
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from ml_recommender import get_recommendations, train_model
from datetime import datetime
import os

app = Flask(__name__)
app.secret_key = 'elearn_secret_2024'
app.config['APP_NAME'] = os.getenv('APP_NAME', 'EduShare')
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///elearn.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

ALLOWED_EXTENSIONS = {'pdf', 'ppt', 'pptx', 'doc', 'docx', 'txt', 'mp4', 'jpg', 'png'}

db = SQLAlchemy(app)

# ─── Models ────────────────────────────────────────────────────────────────────

class User(db.Model):
    id        = db.Column(db.Integer, primary_key=True)
    username  = db.Column(db.String(80), unique=True, nullable=False)
    email     = db.Column(db.String(120), unique=True, nullable=False)
    password  = db.Column(db.String(200), nullable=False)
    role      = db.Column(db.String(20), default='student')   # student / instructor
    joined    = db.Column(db.DateTime, default=datetime.utcnow)

class Resource(db.Model):
    id          = db.Column(db.Integer, primary_key=True)
    title       = db.Column(db.String(200), nullable=False)
    description = db.Column(db.Text)
    subject     = db.Column(db.String(100))
    difficulty  = db.Column(db.String(20))   # easy / medium / hard
    tags        = db.Column(db.String(300))  # comma-separated
    filename    = db.Column(db.String(300))
    filetype    = db.Column(db.String(20))
    uploader_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow)
    views       = db.Column(db.Integer, default=0)
    downloads   = db.Column(db.Integer, default=0)

class Interaction(db.Model):
    id          = db.Column(db.Integer, primary_key=True)
    user_id     = db.Column(db.Integer, db.ForeignKey('user.id'))
    resource_id = db.Column(db.Integer, db.ForeignKey('resource.id'))
    action      = db.Column(db.String(20))  # view / download / rate
    rating      = db.Column(db.Float, default=0)
    timestamp   = db.Column(db.DateTime, default=datetime.utcnow)

# ─── Helpers ──────────────────────────────────────────────────────────────────

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def current_user():
    if 'user_id' in session:
        return User.query.get(session['user_id'])
    return None


@app.context_processor
def inject_app_name():
    return {'app_name': app.config['APP_NAME']}

# ─── Auth Routes ──────────────────────────────────────────────────────────────

@app.route('/')
def index():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return redirect(url_for('dashboard'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username'].strip()
        email    = request.form['email'].strip()
        password = request.form['password']
        role     = request.form.get('role', 'student')
        if User.query.filter_by(username=username).first():
            flash('Username already taken.', 'error')
            return redirect(url_for('register'))
        user = User(username=username, email=email,
                    password=generate_password_hash(password), role=role)
        db.session.add(user)
        db.session.commit()
        flash('Account created! Please log in.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username'].strip()
        password = request.form['password']
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            session['user_id'] = user.id
            return redirect(url_for('dashboard'))
        flash('Invalid credentials.', 'error')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

# ─── Dashboard ────────────────────────────────────────────────────────────────

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    user = current_user()
    resources = Resource.query.order_by(Resource.uploaded_at.desc()).limit(12).all()
    # ML Recommendations
    recommendations = []
    try:
        rec_ids = get_recommendations(user.id, db, Interaction, Resource, n=6)
        recommendations = Resource.query.filter(Resource.id.in_(rec_ids)).all()
    except Exception:
        pass
    subjects = db.session.query(Resource.subject).distinct().all()
    subjects = [s[0] for s in subjects if s[0]]
    return render_template('dashboard.html', user=user, resources=resources,
                           recommendations=recommendations, subjects=subjects)

# ─── Resource Routes ──────────────────────────────────────────────────────────

@app.route('/resources')
def resources():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    q          = request.args.get('q', '')
    subject    = request.args.get('subject', '')
    difficulty = request.args.get('difficulty', '')
    query = Resource.query
    if q:
        query = query.filter(Resource.title.ilike(f'%{q}%') | Resource.tags.ilike(f'%{q}%'))
    if subject:
        query = query.filter_by(subject=subject)
    if difficulty:
        query = query.filter_by(difficulty=difficulty)
    all_resources = query.order_by(Resource.uploaded_at.desc()).all()
    subjects = db.session.query(Resource.subject).distinct().all()
    subjects = [s[0] for s in subjects if s[0]]
    return render_template('resources.html', resources=all_resources,
                           subjects=subjects, q=q, subject=subject, difficulty=difficulty)

@app.route('/resource/<int:rid>')
def resource_detail(rid):
    if 'user_id' not in session:
        return redirect(url_for('login'))
    resource = Resource.query.get_or_404(rid)
    resource.views += 1
    interaction = Interaction(user_id=session['user_id'], resource_id=rid, action='view')
    db.session.add(interaction)
    db.session.commit()
    uploader = User.query.get(resource.uploader_id)
    return render_template('resource_detail.html', resource=resource, uploader=uploader)

@app.route('/resource/<int:rid>/download')
def download_resource(rid):
    if 'user_id' not in session:
        return redirect(url_for('login'))
    resource = Resource.query.get_or_404(rid)

    # Record the download interaction
    resource.downloads += 1
    interaction = Interaction(user_id=session['user_id'], resource_id=rid, action='download', rating=1.0)
    db.session.add(interaction)
    db.session.commit()

    # Actually send the file to the browser
    if resource.filename:
        uploads_dir = os.path.join(app.root_path, app.config['UPLOAD_FOLDER'])
        filepath = os.path.join(uploads_dir, resource.filename)
        if os.path.exists(filepath):
            return send_from_directory(
                uploads_dir,
                resource.filename,
                as_attachment=True,          # forces browser to download
                download_name=resource.filename
            )
        else:
            flash('File not found on server. It may have been removed.', 'error')
            return redirect(url_for('resource_detail', rid=rid))
    else:
        flash('This resource has no file attached.', 'error')
        return redirect(url_for('resource_detail', rid=rid))

@app.route('/resource/<int:rid>/delete', methods=['POST'])
def delete_resource(rid):
    if 'user_id' not in session:
        return redirect(url_for('login'))
    resource = Resource.query.get_or_404(rid)
    # Only the uploader can delete
    if resource.uploader_id != session['user_id']:
        flash('You can only delete your own uploads.', 'error')
        return redirect(url_for('resource_detail', rid=rid))
    # Delete physical file if exists
    if resource.filename:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], resource.filename)
        if os.path.exists(filepath):
            os.remove(filepath)
    # Delete all interactions linked to this resource
    Interaction.query.filter_by(resource_id=rid).delete()
    # Delete the resource from DB
    db.session.delete(resource)
    db.session.commit()
    flash(f'"{resource.title}" has been deleted.', 'success')
    return redirect(url_for('profile'))

@app.route('/resource/<int:rid>/rate', methods=['POST'])
def rate_resource(rid):
    if 'user_id' not in session:
        return jsonify({'error': 'not logged in'}), 401
    rating = float(request.json.get('rating', 3))
    interaction = Interaction(user_id=session['user_id'], resource_id=rid,
                              action='rate', rating=rating)
    db.session.add(interaction)
    db.session.commit()
    return jsonify({'status': 'ok', 'rating': rating})

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    if request.method == 'POST':
        title      = request.form['title'].strip()
        desc       = request.form['description'].strip()
        subject    = request.form['subject'].strip()
        difficulty = request.form['difficulty']
        tags       = request.form['tags'].strip()
        file       = request.files.get('file')
        filename   = ''
        filetype   = ''
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
            file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))
            filetype = filename.rsplit('.', 1)[1].lower()
        resource = Resource(title=title, description=desc, subject=subject,
                            difficulty=difficulty, tags=tags, filename=filename,
                            filetype=filetype, uploader_id=session['user_id'])
        db.session.add(resource)
        db.session.commit()
        flash('Resource uploaded successfully!', 'success')
        return redirect(url_for('dashboard'))
    return render_template('upload.html')

# ─── ML retrain endpoint ───────────────────────────────────────────────────────

@app.route('/admin/retrain')
def retrain():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    try:
        train_model(db, Interaction, Resource)
        flash('ML model retrained successfully!', 'success')
    except Exception as e:
        flash(f'Retrain failed: {e}', 'error')
    return redirect(url_for('dashboard'))

# ─── Profile ──────────────────────────────────────────────────────────────────

@app.route('/profile')
def profile():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    user = current_user()
    my_resources = Resource.query.filter_by(uploader_id=user.id).all()
    interactions = Interaction.query.filter_by(user_id=user.id).order_by(Interaction.timestamp.desc()).limit(20).all()
    return render_template('profile.html', user=user,
                           my_resources=my_resources, interactions=interactions)

# ─── Seed sample data ─────────────────────────────────────────────────────────

def seed_data():
    if Resource.query.count() > 0:
        return
    # Create sample instructor
    if not User.query.filter_by(username='admin').first():
        admin = User(username='admin', email='admin@elearn.com',
                     password=generate_password_hash('admin123'), role='instructor')
        db.session.add(admin)
        db.session.commit()
    admin = User.query.filter_by(username='admin').first()
    sample_resources = [
        ('Introduction to Python', 'Beginner Python programming notes with examples', 'Programming', 'easy', 'python,beginner,coding'),
        ('Machine Learning Basics', 'Core ML concepts: regression, classification, clustering', 'Machine Learning', 'medium', 'ml,scikit-learn,ai'),
        ('Data Structures & Algorithms', 'Arrays, linked lists, trees, sorting algorithms', 'Computer Science', 'medium', 'dsa,algorithms,coding'),
        ('Database Management Systems', 'SQL, normalization, ER diagrams, transactions', 'Database', 'medium', 'sql,dbms,database'),
        ('Web Development with Flask', 'Build REST APIs and web apps using Flask', 'Web Dev', 'easy', 'flask,python,web'),
        ('Deep Learning with TensorFlow', 'Neural networks, CNNs, RNNs using TensorFlow', 'Machine Learning', 'hard', 'deep-learning,tensorflow,ai'),
        ('Operating Systems Concepts', 'Process management, memory, file systems', 'Computer Science', 'hard', 'os,processes,memory'),
        ('Linear Algebra for ML', 'Vectors, matrices, eigenvalues for ML applications', 'Mathematics', 'medium', 'math,linear-algebra,ml'),
        ('React.js Fundamentals', 'Component-based UI development with React', 'Web Dev', 'easy', 'react,javascript,frontend'),
        ('Computer Networks', 'TCP/IP, routing, DNS, HTTP protocols explained', 'Networking', 'medium', 'networks,tcp-ip,protocols'),
        ('Statistics for Data Science', 'Probability, distributions, hypothesis testing', 'Mathematics', 'medium', 'statistics,data-science,math'),
        ('Cybersecurity Fundamentals', 'Encryption, firewalls, ethical hacking basics', 'Security', 'hard', 'security,hacking,encryption'),
    ]
    for title, desc, subject, diff, tags in sample_resources:
        r = Resource(title=title, description=desc, subject=subject,
                     difficulty=diff, tags=tags, filetype='pdf',
                     uploader_id=admin.id)
        db.session.add(r)
    db.session.commit()

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        seed_data()
    app.run(debug=True)
