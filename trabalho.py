import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

# seto os datasets para variaveis e deixo claro que os datasets usam ; para separar colunas e . para separar numeros decimais
arquivo_base = pd.read_csv("dataset.csv", sep=";", decimal=".");
arquivo_treino = pd.read_csv("just_features.csv", sep=";", decimal=".");

# printo o tamanho de ambos os datasets
print("\ndataset.csv:", arquivo_base.shape)
print("just_features.csv:", arquivo_treino.shape)

# verifico quantos duplicados tem em cada dataset
print("\nQuantidade de duplicados no dataset: ", arquivo_base.duplicated().sum())
print("Quantidade de duplicados no just_feature: ", arquivo_treino.duplicated().sum())

# crio uma lista e printo os nulos de cada dataset
variaveis_preditivas = [
    "area_util",
    "numero_residentes",
    "idade_habitacao",
    "nivel_isolamento",
    "temperatura_media_exterior",
    "horas_presenca_diaria",
    "numero_eletrodomesticos",
    "aquecimento_eletrico",
    "ar_condicionado",
    "agua_quente_eletrica",
]
print("\n---- Nulos no dataset.csv ----")
print(arquivo_base[variaveis_preditivas + ["consumo_kwh"]].isna().sum())

print("\n---- Nulos no just_features.csv ----")
print(arquivo_treino[variaveis_preditivas].isna().sum())


# lista respectivamente, "menor valor", "mediana", "maior valor", "media", "desvio padrao em linhas para análise de possíveis dados que não façam sentido com o conceito da previsão
print("\n---- Resumo estatístico ----")
print(
    arquivo_base[variaveis_preditivas + ["consumo_kwh"]].describe()
    .T[["min", "50%", "max", "mean", "std"]]
)

# defino quais itens quero ver dados distintos para ver se existem valores fora dos padrões que devem estar
for coluna in [
    "nivel_isolamento",
    "aquecimento_eletrico",
    "ar_condicionado",
    "agua_quente_eletrica",
]:
    print(
        f"\nValores em {coluna} (dataset.csv)",
        sorted(arquivo_base[coluna].dropna().unique()),
    )
    print(
        f"Valores em {coluna} (just_features.csv):",
        sorted(arquivo_treino[coluna].dropna().unique()),
    )

# copio os datasets para limpar os valores impossiveis
base_limpa = arquivo_base.copy()
previsao_limpa = arquivo_treino.copy()

# crie uma lista com os itens que so podem ter valores binarios
colunas_binarias = [
    "aquecimento_eletrico",
    "ar_condicionado",
    "agua_quente_eletrica",
]

# troca os dados impossivel por NaN nas colunas que devem ter dados com um padrão estabelecido
for tabela in [base_limpa, previsao_limpa]:
    tabela.loc[~tabela["nivel_isolamento"].isin([1, 2, 3, 4]), "nivel_isolamento"] = np.nan

    for coluna in colunas_binarias:
        tabela.loc[~tabela[coluna].isin([0, 1]), coluna] = np.nan

    tabela.loc[(tabela["area_util"] <= 0) | (tabela["area_util"] > 1000), "area_util"] = np.nan
    tabela.loc[(tabela["numero_residentes"] < 0) | (tabela["numero_residentes"] > 20), "numero_residentes"] = np.nan
    tabela.loc[(tabela["idade_habitacao"] < 0) | (tabela["idade_habitacao"] > 200), "idade_habitacao"] = np.nan
    tabela.loc[(tabela["horas_presenca_diaria"] < 0) | (tabela["horas_presenca_diaria"] > 24), "horas_presenca_diaria",] = np.nan
    tabela.loc[(tabela["numero_eletrodomesticos"] < 0) | (tabela["numero_eletrodomesticos"] > 50), "numero_eletrodomesticos"] = np.nan
    tabela.loc[(tabela["temperatura_media_exterior"] < -50) | (tabela["temperatura_media_exterior"] > 60), "temperatura_media_exterior"] = np.nan


# printo os nulos como feito anteriormente porém agora com um aumento de nulo pois fizemos a limpeza de dados impossíveis
print("\n---- Nulos após marcar inválidos como NaN (dataset.csv) ----")
print(base_limpa[variaveis_preditivas + ["consumo_kwh"]].isna().sum())

print("\n---- Nulos após marcar inválidos como NaN (just_features.csv) ----")
print(previsao_limpa[variaveis_preditivas].isna().sum())

# defino as features (variaveis preditoras), alvo e dados para previsão 
X = base_limpa[variaveis_preditivas].copy()
y = base_limpa["consumo_kwh"].copy()
X_previsao = previsao_limpa[variaveis_preditivas].copy()

# separo treino e validação dos datasets com e sem consumo_kwh para treino e comparação com y_validacao
X_treino, X_validacao, y_treino, y_validacao = train_test_split(
    X, y, test_size=0.2, random_state=32
)

X_treino = X_treino.copy()
X_validacao = X_validacao.copy()
X_previsao = X_previsao.copy()


# crio uma lista com as colunas que precisam do preenchimento dos dados nulos anteriormente alterados, separo colunas numericas com grandezas continuas e colunas categoricas com valores padrao como: binarios (0,1) ou 1 ate 4 no caso de nivel isolamento
colunas_numericas_com_nulos = [
    "area_util",
    "numero_residentes",
    "idade_habitacao",
    "temperatura_media_exterior",
    "horas_presenca_diaria",
    "numero_eletrodomesticos",
]

colunas_categoricas_com_nulos = [
    "nivel_isolamento",
    "aquecimento_eletrico",
    "ar_condicionado",
    "agua_quente_eletrica",
]


# # troco os valores de NaN de cada coluna numerica com nulo para a mediana pois em grandezas numericas faz mais sentido preencher com a mediana do que com o valor que mais aparece (moda)
for coluna in colunas_numericas_com_nulos:
    mediana_treino = X_treino[coluna].median()
    X_treino[coluna] = X_treino[coluna].fillna(mediana_treino)
    X_validacao[coluna] = X_validacao[coluna].fillna(mediana_treino)
    X_previsao[coluna] = X_previsao[coluna].fillna(mediana_treino)


# # troco os valores das colunas categoricas com nulos pra moda e atribuo a variavel moda para a moda da coluna, pego o primeiro indice como escolah de desempate das serie (se houver )
for coluna in colunas_categoricas_com_nulos:
    moda_treino = X_treino[coluna].mode()[0]
    X_treino[coluna] = X_treino[coluna].fillna(moda_treino)
    X_validacao[coluna] = X_validacao[coluna].fillna(moda_treino)
    X_previsao[coluna] = X_previsao[coluna].fillna(moda_treino)

# checo o tamanho dos datasets para conferir se as linhas sao 70k e 30k respectivamente depois da alteração
print("Linhas em X_previsao:", len(X_previsao))
print("Nulos restantes em X_treino:", X_treino.isna().sum().sum())
print("Nulos restantes em X_validacao:", X_validacao.isna().sum().sum())
print("Nulos restantes em X_previsao:", X_previsao.isna().sum().sum())

resultados_modelos = []
modelos_poli_treinados = {}

for grau in [2, 3, 4, 5]:
    gerador = PolynomialFeatures(degree=grau, include_bias=False)
    X_tr_p = gerador.fit_transform(X_treino)
    X_va_p = gerador.transform(X_validacao)

    mod = LinearRegression()
    scores_cv = cross_val_score(mod, X_tr_p, y_treino, scoring="r2", cv=5)
    r2_cv_medio = scores_cv.mean()

    mod.fit(X_tr_p, y_treino)
    pred_val = mod.predict(X_va_p)
    r2_val = r2_score(y_validacao, pred_val)

    print(f"\nDegree {grau} | CV5 R2 médio: {r2_cv_medio:.4f} | Val R2: {r2_val:.4f}")
    resultados_modelos.append((f"Polynomial (grau {grau})", r2_cv_medio))
    modelos_poli_treinados[grau] = (gerador, mod)


print("\n--- Decision Tree Regressor ---")
param_grid_dt = {
    "max_depth": [8, 10, 12, 15],
    "min_samples_leaf": [5, 10, 20],
}

grid_dt = GridSearchCV(
    DecisionTreeRegressor(random_state=38),
    param_grid=param_grid_dt,
    scoring="r2",
    cv=5,
)
grid_dt.fit(X_treino, y_treino)

melhor_modelo_dt = grid_dt.best_estimator_
melhores_params_dt = grid_dt.best_params_
melhor_r2_dt_cv = grid_dt.best_score_
r2_dt_val = r2_score(y_validacao, melhor_modelo_dt.predict(X_validacao)) 

print(f"Best params: {melhores_params_dt}")
print(f"Best CV5 R2 médio: {melhor_r2_dt_cv:.4f} | Val R2: {r2_dt_val:.4f}")
resultados_modelos.append(("Decision Tree", melhor_r2_dt_cv))

print("\n---KNN Regressor ---")
scaler = StandardScaler()
X_treino_esc = scaler.fit_transform(X_treino)
X_validacao_esc = scaler.transform(X_validacao)

param_grid_knn = {
    "n_neighbors": [5, 9, 11, 15],
    "weights": ["uniform", "distance"],
}

grid_knn = GridSearchCV(
    KNeighborsRegressor(),
    param_grid=param_grid_knn,
    scoring="r2",
    cv=5,
)
grid_knn.fit(X_treino_esc, y_treino)

melhor_modelo_knn = grid_knn.best_estimator_
melhores_params_knn = grid_knn.best_params_
melhor_r2_knn_cv = grid_knn.best_score_
r2_knn_val = r2_score(y_validacao, melhor_modelo_knn.predict(X_validacao_esc)) 

print(f"Best params: {melhores_params_knn}")
print(f"Best CV5 R2 médio: {melhor_r2_knn_cv:.4f} | Val R2: {r2_knn_val:.4f}")
resultados_modelos.append(("KNN Regressor", melhor_r2_knn_cv))

df_comparacao = pd.DataFrame(
    resultados_modelos, columns=["Modelo", "R2_CV5"]
).sort_values(by="R2_CV5", ascending=False)

print("\n--- Comparação Geral na Validação ---")
print(df_comparacao.to_string(index=False))

melhor_nome = df_comparacao.iloc[0]["Modelo"]
print(f"\nModelo escolhido para previsão final: {melhor_nome}")

if melhor_nome.startswith("Polynomial"):
    grau_escolhido = int(melhor_nome.split("grau")[1].replace(")", ""))
    gerador_final, modelo_final = modelos_poli_treinados[grau_escolhido]
    X_previsao_final = gerador_final.transform(X_previsao)
    previsoes_finais = modelo_final.predict(X_previsao_final)
elif melhor_nome == "Decision Tree":
    previsoes_finais = melhor_modelo_dt.predict(X_previsao)
else:
    X_previsao_esc = scaler.transform(X_previsao)
    previsoes_finais = melhor_modelo_knn.predict(X_previsao_esc)

consumos_estimados = pd.DataFrame({"consumo_kwh": previsoes_finais})

print("\nTotal de linhas em consumos estimados:", len(consumos_estimados))
print("Nulos em consumos estimados:", consumos_estimados.isna().sum().sum())
print(consumos_estimados.head())

consumos_estimados.to_csv(
    "consumos_estimados.csv", sep=";", decimal=".", index=False
)

ger_base = PolynomialFeatures(degree=3, include_bias=False)
X_tr_base_p = ger_base.fit_transform(X_treino)
X_va_base_p = ger_base.transform(X_validacao)

modelo_base = LinearRegression()
modelo_base.fit(X_tr_base_p, y_treino)
pred_base = modelo_base.predict(X_va_base_p)
r2_base = r2_score(y_validacao, pred_base)

print(f"R2 de referência (todas as 10 variáveis): {r2_base:.4f}\n")

importancias_lofo = []

for col in variaveis_preditivas:
    X_tr_sem_col = X_treino.drop(columns=[col])
    X_va_sem_col = X_validacao.drop(columns=[col])

    ger_lofo = PolynomialFeatures(degree=3, include_bias=False)
    X_tr_lofo_p = ger_lofo.fit_transform(X_tr_sem_col)
    X_va_lofo_p = ger_lofo.transform(X_va_sem_col)

    mod_lofo = LinearRegression()
    mod_lofo.fit(X_tr_lofo_p, y_treino)
    pred_lofo = mod_lofo.predict(X_va_lofo_p)

    r2_sem_col = r2_score(y_validacao, pred_lofo)
    queda_r2 = r2_base - r2_sem_col

    importancias_lofo.append({
        "variavel": col,
        "r2_sem_variavel": r2_sem_col,
        "queda_r2": queda_r2,
    })
    print(f"Sem {col:28s} | R2: {r2_sem_col:.4f} | Queda R2: {queda_r2:+.4f}")

df_lofo = pd.DataFrame(importancias_lofo).sort_values(
    by="queda_r2", ascending=True
)

plt.figure(figsize=(9,5))
plt.barh(df_lofo["variavel"], df_lofo["queda_r2"])
plt.axvline(0, linestyle="--", linewidth=1)
plt.xlabel("Queda no R2 de Validação ao Remover a Variável (R2_base - R2_sem)")
plt.ylabel("Variável Preditiva:")
plt.title(
    "Importância das Variáveis - Leave-One-Feature-Out (Polinomial Grau 3)"
)
plt.tight_layout()
plt.show()






