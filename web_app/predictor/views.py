from django.shortcuts import render

# Create your views here.
import pandas as pd
import joblib
from django.shortcuts import render

# Load model once
model = joblib.load("model.pkl")

def home(request):
    return render(request, "index.html")


def predict(request):
    if request.method == "POST":

        # Get data from form
        gender = request.POST.get("gender")
        married = request.POST.get("married")
        education = request.POST.get("education")
        income = float(request.POST.get("income"))
        loan = float(request.POST.get("loan"))
        credit = int(request.POST.get("credit"))
        area = request.POST.get("area")

        # Convert to dataframe
        data = pd.DataFrame([{
            "ApplicantIncome": income,
            "LoanAmount": loan,
            "CreditHistory": credit,
            "Gender_Male": 1 if gender == "Male" else 0,
            "Married_Yes": 1 if married == "Yes" else 0,
            "Education_Not Graduate": 1 if education == "Not Graduate" else 0,
            "PropertyArea_Semiurban": 1 if area == "Semiurban" else 0,
            "PropertyArea_Urban": 1 if area == "Urban" else 0
        }])

        # Predict
        result = model.predict(data)[0]

        return render(request, "index.html", {"result": result})

    return render(request, "index.html")