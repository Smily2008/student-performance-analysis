# Student Performance Prediction

A Streamlit application that predicts a student's final score using a scikit-learn Random Forest model.

## Run locally

```bash
python -m pip install -r requirements.txt
python model/train_model.py
streamlit run app.py
```

## Pages

- **Student Details**: enter and review student information
- **Performance Prediction**: predict a final score
- **Performance Analysis**: explore dataset trends

The application automatically creates `data/student_data.csv` if it does not already exist when the training script is run.
