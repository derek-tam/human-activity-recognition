# Human Activity Recognition Desktop App
# Technologies: Python, Tkinter, Pandas, NumPy, Scikit-learn, Matplotlib
# This is a simplified but complete example project

import tkinter as tk
from tkinter import filedialog, messagebox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ----------------------------
# Feature Extraction
# ----------------------------
def extract_features(df):
    """
    Extract simple statistical features from accelerometer data
    Expected columns: time, acc_x, acc_y, acc_z
    """
    features = {}
    for axis in ['acc_x', 'acc_y', 'acc_z']:
        features[f'{axis}_mean'] = df[axis].mean()
        features[f'{axis}_std'] = df[axis].std()
        features[f'{axis}_max'] = df[axis].max()
        features[f'{axis}_min'] = df[axis].min()
    return pd.DataFrame([features])

# ----------------------------
# Main Application Class
# ----------------------------
class HARApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Human Activity Recognition")
        self.root.geometry("900x600")

        self.model = LogisticRegression(max_iter=1000)
        self.trained = False

        self.create_widgets()

    def create_widgets(self):
        # Buttons
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="Load Training CSV", command=self.load_training_data).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Load Test CSV", command=self.predict_activity).pack(side=tk.LEFT, padx=5)

        # Output label
        self.result_label = tk.Label(self.root, text="Prediction: -", font=("Arial", 14))
        self.result_label.pack(pady=10)

        # Plot area
        self.fig, self.ax = plt.subplots(figsize=(6, 4))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # ----------------------------
    # Load and Train Model
    # ----------------------------
    def load_training_data(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if not file_path:
            return

        try:
            df = pd.read_csv(file_path)
            # Expected columns: time, acc_x, acc_y, acc_z, label
            X = []
            y = []

            for label, segment in df.groupby('label'):
                features = extract_features(segment)
                X.append(features)
                y.append(label)

            X = pd.concat(X)
            y = np.array(y)

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            self.model.fit(X_train, y_train)
            preds = self.model.predict(X_test)
            acc = accuracy_score(y_test, preds)

            self.trained = True
            messagebox.showinfo("Training Complete", f"Model trained successfully!\nAccuracy: {acc:.2f}")

        except Exception as e:
            messagebox.showerror("Error", str(e))

    # ----------------------------
    # Predict Activity
    # ----------------------------
    def predict_activity(self):
        if not self.trained:
            messagebox.showwarning("Warning", "Train the model first!")
            return

        file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if not file_path:
            return

        try:
            df = pd.read_csv(file_path)
            features = extract_features(df)
            prediction = self.model.predict(features)[0]

            self.result_label.config(text=f"Prediction: {prediction}")
            self.plot_signal(df)

        except Exception as e:
            messagebox.showerror("Error", str(e))

    # ----------------------------
    # Plot Accelerometer Signal
    # ----------------------------
    def plot_signal(self, df):
        self.ax.clear()
        self.ax.plot(df['time'], df['acc_x'], label='Acc X')
        self.ax.plot(df['time'], df['acc_y'], label='Acc Y')
        self.ax.plot(df['time'], df['acc_z'], label='Acc Z')
        self.ax.set_title("Accelerometer Data")
        self.ax.set_xlabel("Time")
        self.ax.set_ylabel("Acceleration")
        self.ax.legend()
        self.canvas.draw()


# ----------------------------
# Run App
# ----------------------------
if __name__ == '__main__':
    root = tk.Tk()
    app = HARApp(root)
    root.mainloop()
