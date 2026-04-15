import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Для відтворюваності результатів
np.random.seed(42)

# 1. Створюємо вибірку X: 100 точок рівномірно від -3 до 3
X = np.linspace(-3, 3, 100)

# 2. Створюємо Y як квадратичну функцію (X^2) з додаванням нормального шуму
Y = X**2 + np.random.normal(0, 1, 100)

# Створимо DataFrame для зручності
df = pd.DataFrame({'X': X, 'Y': Y})

# 3. Знаходимо коефіцієнт кореляції
corr_xy = df['X'].corr(df['Y'])
print(f"Коефіцієнт кореляції Пірсона: {corr_xy:.4f}")

# 4. Застосовуємо лінійну регресію
X_reshaped = df[['X']]  # Перетворюємо у 2D масив для scikit-learn
model = LinearRegression()
model.fit(X_reshaped, df['Y'])

score = model.score(X_reshaped, df['Y'])
print(f"Оцінка моделі (score / R^2): {score:.4f}")

# Додатково: Побудуємо графік, щоб побачити це наочно
plt.figure(figsize=(8, 5))
plt.scatter(X, Y, color='blue', label='Дані (Y = X^2 + шум)')
plt.plot(X, model.predict(X_reshaped), color='red', linewidth=2, label='Лінійна регресія')
plt.title('Нелінійна залежність та спроба лінійної апроксимації')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()