import os
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from src.DiamondPricePrediction.utils.utils import load_object


class ModelEvaluation:
    def __init__(self):
        pass

    def eval_metrics(self, actual, pred):
        rmse = np.sqrt(mean_squared_error(actual, pred))
        mae = mean_absolute_error(actual, pred)
        r2 = r2_score(actual, pred)
        return rmse, mae, r2

    def initiate_model_evaluation(self, train_array, test_array):
        X_test, y_test = test_array[:, :-1], test_array[:, -1]

        model_path = os.path.join("Artifacts", "Model.pkl")
        model = load_object(model_path)

        predicted = model.predict(X_test)

        rmse, mae, r2 = self.eval_metrics(y_test, predicted)

        print("\n==============================")
        print("Model Evaluation")
        print("==============================")
        print(f"RMSE : {rmse}")
        print(f"MAE  : {mae}")
        print(f"R2   : {r2}")
        print("==============================")