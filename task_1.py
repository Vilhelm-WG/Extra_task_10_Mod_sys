import numpy as np
import pandas as pd

# Задаємо обсяг вибірки згідно із завданням
n = 100

# Для відтворюваності результатів можна задати seed (необов'язково)
np.random.seed(42)

# 1. Генеруємо X ~ N(0, 1)
X = np.random.normal(loc=0.0, scale=1.0, size=n)

# 2. Генеруємо Y = 2X + ε1, де ε1 ~ N(0, 0.5)
# scale дорівнює кореню з дисперсії (sqrt(0.5))
eps1 = np.random.normal(loc=0.0, scale=np.sqrt(0.5), size=n)
Y = 2 * X + eps1

# 3. Генеруємо Z = 0.3X + ε2, де ε2 ~ N(0, 1)
eps2 = np.random.normal(loc=0.0, scale=1.0, size=n)
Z = 0.3 * X + eps2

# 4. Генеруємо W ~ N(0, 1)
W = np.random.normal(loc=0.0, scale=1.0, size=n)

# Створюємо DataFrame, об'єднуючи всі 4 вибірки
df = pd.DataFrame({
    'X': X,
    'Y': Y,
    'Z': Z,
    'W': W
})

# Виводимо перші 10 рядків (як вказано у вашому текстовому запиті)
print("Перші 10 рядків згенерованого DataFrame:")
print(df.head(10))