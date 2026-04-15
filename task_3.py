import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Відтворюємо дані з Завдання 1
np.random.seed(42)
n = 100
X = np.random.normal(0, 1, n)
Y = 2 * X + np.random.normal(0, np.sqrt(0.5), n)
Z = 0.3 * X + np.random.normal(0, 1, n)
W = np.random.normal(0, 1, n)

df = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z, 'W': W})

# Будуємо scatter plots
plt.figure(figsize=(15, 5))

# Графік 1: X та Y
plt.subplot(1, 3, 1)
sns.scatterplot(x='X', y='Y', data=df, color='blue')
plt.title('X та Y (Сильний зв\'язок)')
plt.grid(True, linestyle='--', alpha=0.7)

# Графік 2: X та Z
plt.subplot(1, 3, 2)
sns.scatterplot(x='X', y='Z', data=df, color='green')
plt.title('X та Z (Слабкий зв\'язок)')
plt.grid(True, linestyle='--', alpha=0.7)

# Графік 3: X та W
plt.subplot(1, 3, 3)
sns.scatterplot(x='X', y='W', data=df, color='red')
plt.title('X та W (Немає зв\'язку)')
plt.grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig('scatter_plots.png')