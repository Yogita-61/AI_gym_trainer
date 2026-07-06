"""
Flask Web Dashboard
View workout history at http://localhost:5000
"""
from flask import Flask, render_template, jsonify
from trainer.src.session_manager import load_history

app = Flask(__name__, template_folder="templates")


@app.route("/")
def index():
    history = load_history()
    return render_template("dashboard.html", history=history)


@app.route("/api/history")
def api_history():
    return jsonify(load_history())


if __name__ == "__main__":
    app.run(debug=True, port=5000)
