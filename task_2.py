import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from task_1 import df

# Припускаємо, що DataFrame (df) вже згенеровано з попереднього завдання
# Кореляційна матриця (коефіцієнт Пірсона)
corr_matrix = df.corr()

# 1. Виведення матриці у текстовому вигляді
print("Кореляційна матриця:")
print(corr_matrix.round(2))

# 2. Візуалізація матриці (як на слайді)
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix,
            annot=True,        # показувати значення
            cmap='coolwarm',   # кольорова палітра від синього до червоного
            vmin=-1, vmax=1,   # межі для кореляції
            center=0,          # центр палітри на 0
            square=True,       # квадратні клітинки
            linewidths=.5)

plt.title('Кореляційна матриця змінних X, Y, Z, W')
plt.show()