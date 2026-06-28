Project Url : https://markspredictor-gtmgzngm3hzio65sdfskfh.streamlit.app/
# Student Marks Prediction Using Machine Learning

A beginner-friendly AI/ML mini project that predicts a student's marks
based on the number of hours studied, using **Linear Regression**.

## What it does

You give it study hours, it gives you a predicted mark — trained on a
small sample dataset using Scikit-learn.

## Tech used

- Python
- Pandas
- Scikit-learn (Linear Regression)
- Matplotlib (for the graph)
- Streamlit (for the web app UI)

## Folder structure

```
student-marks-prediction/
│
├── study_data.csv          # sample dataset (study hours vs marks)
├── train_model.py          # trains the model and saves it
├── app.py                  # Streamlit web app for predictions
├── model.pkl               # saved trained model (created after training)
├── prediction_graph.png    # graph of the model (created after training)
├── requirements.txt        # list of Python packages needed
└── README.md
## Learning outcomes

- Understanding the basics of Machine Learning
- Working with a dataset using Pandas
- Training and testing a regression model
- Saving/loading a trained model
- Building a simple UI with Streamlit
- Using Git and GitHub to publish a project
- Deploying a Python app online for free

## Possible improvements

- Add more features (attendance, sleep hours, previous scores) for a more
  realistic prediction
- Try other models (Polynomial Regression, Decision Trees) and compare accuracy
- Add a CSV upload option so users can test the model on their own data

