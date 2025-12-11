import numpy as np
import pandas as pd

def vikor_method(matrix, weights, v=0.5):
    """
    Реализация метода VIKOR
    matrix - альтернативы × критерии
    weights - веса критериев
    v - коэффициент компромиса (0.5 по умолчанию)
    """
    
    # Преобразование в numpy array
    X = np.array(matrix)
    w = np.array(weights)
    
    # Определение идеальных и надидеальных значений
    ideal_best = np.max(X, axis=0)
    ideal_worst = np.min(X, axis=0)
    
    #Нормализация матрицы
    norm_matrix = np.zeros(X.shape)
    for j in range(X.shape[1]):
        norm_matrix[:, j] = (ideal_best[j] - X[:, j]) / (ideal_best[j] - ideal_worst[j])
    
    #Расчет S и R
    S = np.zeros(X.shape[0])
    R = np.zeros(X.shape[0])
    
    for i in range(X.shape[0]):
        S[i] = np.sum(w * norm_matrix[i, :])
        R[i] = np.max(w * norm_matrix[i, :])
    
    #Расчет Q
    S_best = np.min(S)
    S_worst = np.max(S)
    R_best = np.min(R)
    R_worst = np.max(R)
    
    Q = v * ((S - S_best) / (S_worst - S_best)) + \
        (1 - v) * ((R - R_best) / (R_worst - R_best))
    
    results = pd.DataFrame({
        'Alternative': [f'A{i+1}' for i in range(X.shape[0])],
        'S': S,
        'R': R,
        'Q': Q
    })
    
    # Ранжирование по Q 
    results = results.sort_values('Q')
    results['Rank'] = range(1, len(results) + 1)
    
    return results.reset_index(drop=True)

# Данные
matrix = [
    [9, 9, 9, 9, 9, 7],  # A1: Zarina
    [8, 9, 8, 8, 9, 8],  # A2: Sela
    [10, 7, 9, 8, 8, 9], # A3: Lime
    [10, 8, 8, 9, 9, 8], # A4: Love Republic
    [8, 8, 9, 8, 7, 9],  # A5: befree
    [8, 10, 10, 9, 10, 6], # A6: Ostin
    [9, 8, 9, 8, 9, 8],  # A7: BAON
    [7, 9, 8, 10, 9, 6]  # A8: Gloria Jeans
]

weights = [0.15, 0.20, 0.18, 0.12, 0.25, 0.10] 

# Запуск 
results = vikor_method(matrix, weights)
print("Результаты метода VIKOR:")
print(results)