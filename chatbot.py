import tkinter as tk
from sklearn.metrics.pairwise import cosine_similarity
from train import load_model

# Load ML model
vectorizer, X, answers = load_model()

# Chat Function
def send_message():
    user_input = entry.get().lower()
    entry.delete(0, tk.END)

    if user_input == "bye":
        chat_box.insert(tk.END, "You: bye\n")
        chat_box.insert(tk.END, "Lotty: Goodbye!\n")
        return

    user_vec = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vec, X)
    best_match = similarity.argmax()

    chat_box.insert(tk.END, f"You: {user_input}\n")
    chat_box.insert(tk.END, f"Lotty: {answers.iloc[best_match]}\n\n")


# GUI Window
root = tk.Tk()
root.title("ML Chatbot, Lotty")
root.geometry("500x550")

chat_box = tk.Text(root, font=("Arial", 11))
chat_box.pack(pady=10)
chat_box.insert(tk.END, "Lotty: Chatbot ready! Type 'bye' to exit.\n\n")

entry = tk.Entry(root, font=("Arial", 11))
entry.pack(pady=5, fill=tk.X, padx=10)

send_btn = tk.Button(root, text="Send", command=send_message)
send_btn.pack()

root.mainloop()