import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from task_1 import df

# Припускаємо, що DataFrame (df) вже існує з попередніх завдань
# Якщо потрібно, ось код генерації для повноти:
# np.random.seed(42)
# X = np.random.normal(0, 1, 100)
# Y = 2 * X + np.random.normal(0, np.sqrt(0.5), 100)
# df = pd.DataFrame({'X': X, 'Y': Y})

# 1. Ініціалізуємо модель лінійної регресії
model = LinearRegression()

# 2. Навчаємо модель.
# scikit-learn очікує 2D масив для X, тому беремо df[['X']]
model.fit(df[['X']], df['Y'])

# Отримуємо коефіцієнти a (нахил) та b (зсув)
a = model.coef_[0]
b = model.intercept_

# Отримуємо оцінку моделі (коефіцієнт детермінації R^2)
score = model.score(df[['X']], df['Y'])

# Рахуємо кореляцію для порівняння
corr_xy = df['X'].corr(df['Y'])

# Виводимо результати
print(f"Коефіцієнт нахилу (a): {a:.4f}")
print(f"Вільний член (b): {b:.4f}")
print(f"Оцінка моделі (score / R^2): {score:.4f}")
print("-" * 30)
print(f"Кореляція corr(X, Y): {corr_xy:.4f}")
print(f"Квадрат кореляції corr(X, Y)^2: {corr_xy**2:.4f}")