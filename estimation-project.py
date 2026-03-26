from flask import Flask, request, jsonify
import mysql.connector
import pandas as pd
import joblib
from datetime import datetime, timedelta

app = Flask(__name__)

# Charger le modèle ML
model = joblib.load('ton_modele_trained.pkl')

# Connexion MySQL
def get_db_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="",
        database="timedb1"
    )

# 🔹 Predict Endpoint
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    project_id = data.get('project_id')

    if not project_id:
        return jsonify({"error": "Missing project_id"}), 400

    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    cursor.execute("""
        SELECT start_date, deadline, status, estimated_hours
        FROM task
        WHERE project_id = %s
    """, (project_id,))

    tasks = cursor.fetchall()
    connection.close()

    if not tasks:
        return jsonify({"error": "No tasks found"}), 404

    df = pd.DataFrame(tasks).dropna(subset=["start_date", "deadline", "status"])
    df['start_date'] = pd.to_datetime(df['start_date'])
    df['deadline'] = pd.to_datetime(df['deadline'])
    df['duration_days'] = (df['deadline'] - df['start_date']).dt.days

    task_duration = df['duration_days'].sum()
    blocked_duration = df[df['status'] == 'BLOCKED']['duration_days'].sum()
    project_duration = (df['deadline'].max() - df['start_date'].min()).days if not df.empty else 0

    status_mapping = {'TODO': 0, 'IN_PROGRESS': 1, 'DONE': 2, 'BLOCKED': 3}
    task_status = status_mapping.get(df['status'].mode()[0], 0) if not df['status'].mode().empty else 0

    features = pd.DataFrame([{
        'task_duration': task_duration,
        'task_status': task_status,
        'blocked_duration': blocked_duration,
        'project_duration': project_duration
    }])

    predicted_days = model.predict(features)[0]
    estimated_end_date = datetime.today() + timedelta(days=int(predicted_days))

    return jsonify({
        "estimated_end_date": estimated_end_date.strftime('%Y-%m-%d')
    })

# 🔹 Suggest Solution Endpoint
@app.route('/suggest-solution', methods=['POST'])
def suggest_solution():
    data = request.get_json()
    project_deadline = data.get('project_deadline')
    estimated_end_date = data.get('estimated_end_date')

    if not project_deadline or not estimated_end_date:
        return jsonify({"error": "Missing data"}), 400

    project_deadline = datetime.strptime(project_deadline, "%Y-%m-%d").date()
    estimated_end_date = datetime.strptime(estimated_end_date, "%Y-%m-%d").date()

    if estimated_end_date > project_deadline:
        delay_days = (estimated_end_date - project_deadline).days
        return jsonify({
            "needs_extension": True,
            "proposed_new_deadline": estimated_end_date.strftime('%Y-%m-%d'),
            "delay_days": delay_days,
            "solution": f"Prolonger la deadline de {delay_days} jours."
        })
    else:
        return jsonify({
            "needs_extension": False,
            "solution": "Pas de retard. Aucune action nécessaire."
        })

# 🔹 Apply Solution Endpoint
@app.route('/apply-solution', methods=['POST'])
def apply_solution():
    data = request.get_json()
    project_id = data.get('project_id')
    new_deadline = data.get('new_deadline')

    if not project_id or not new_deadline:
        return jsonify({"error": "Missing project_id or new_deadline"}), 400

    new_deadline = datetime.strptime(new_deadline, "%Y-%m-%d").date()

    connection = get_db_connection()
    cursor = connection.cursor()

    # Save old deadline, then update
    cursor.execute("""
        UPDATE project
        SET old_deadline = deadline,
            deadline = %s
        WHERE projectid = %s
    """, (new_deadline, project_id))

    connection.commit()
    cursor.close()
    connection.close()

    return jsonify({"message": f"Deadline mise à jour à {new_deadline}"})

if __name__ == '__main__':
    app.run(debug=True)
