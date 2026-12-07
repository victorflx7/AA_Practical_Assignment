# Previsão de Consumo Residencial de Energia Elétrica (30 dias)

Projeto de Machine Learning desenvolvido para estimar o consumo mensal de energia elétrica (`consumo_kwh`) de residências a partir de características físicas do imóvel, hábitos de ocupação, clima e equipamentos instalados.

## Visão Geral do Problema

O objetivo é treinar um modelo de regressão a partir de uma base histórica com 70.000 registos (`dataset.csv`) e gerar previsões para 30.000 novas residências (`just_features.csv`), mantendo exatamente a ordem original das linhas e exportando os resultados em `consumos_estimados.csv`.

### Variáveis Preditivas Utilizadas
* **Características do imóvel:** `area_util`, `idade_habitacao`, `nivel_isolamento`
* **Ocupação e rotina:** `numero_residentes`, `horas_presenca_diaria`
* **Clima:** `temperatura_media_exterior`
* **Equipamentos elétricos:** `numero_eletrodomesticos`, `aquecimento_eletrico`, `ar_condicionado`, `agua_quente_eletrica`

---

## Metodologia e Etapas

### 1. Limpeza e Tratamento de Dados
Na análise exploratória inicial foram identificados valores fisicamente impossíveis ou fora de domínio em ambos os conjuntos de dados (como áreas negativas ou acima de $1000\text{ m}^2$, temperaturas externas em $-90^\circ\text{C}$ ou $95^\circ\text{C}$, idades negativas ou de $900$ anos, mais de $24\text{ h}$ de presença diária e valores inválidos nas variáveis binárias/categóricas).

* Todos os valores fora de domínio foram convertidos para `NaN`.
* A divisão entre treino ($80\%$) e validação ($20\%$) foi feita antes da imputação para evitar vazamento de dados (*data leakage*).
* Os valores ausentes das variáveis numéricas foram preenchidos com a **mediana** calculada apenas no conjunto de treino, e os das variáveis categóricas/binárias com a **moda** do treino.

### 2. Seleção de Modelo
Foram avaliados diferentes algoritmos de regressão com validação cruzada de 5 *folds* (`cv=5`) usando o coeficiente de determinação ($R^2$) como métrica principal:

| Modelo | $R^2$ Médio (CV 5-fold) | $R^2$ Validação |
| :--- | :---: | :---: |
| **Regressão Polinomial (Grau 3)** | **0.8532** | **0.8558** |
| KNN Regressor | 0.8221 | 0.8263 |
| Decision Tree Regressor | 0.8195 | 0.8269 |
| Regressão Polinomial (Grau 4) | 0.8130 | 0.8182 |
| Regressão Polinomial (Grau 2) | 0.8123 | 0.8122 |

A **Regressão Polinomial de grau 3** apresentou o melhor desempenho geral, capturando bem as interações não lineares entre clima e uso de equipamentos sem sofrer sobreajuste.

### 3. Importância das Variáveis (LOFO)
Para interpretar o impacto de cada atributo no modelo vencedor, foi aplicada a técnica **Leave-One-Feature-Out (LOFO)**, medindo a queda no $R^2$ de validação ao remover uma variável de cada vez:

1. `temperatura_media_exterior` ($\Delta R^2 = +0.3031$)
2. `aquecimento_eletrico` ($\Delta R^2 = +0.2741$)
3. `agua_quente_eletrica` ($\Delta R^2 = +0.1201$)
4. `numero_residentes` ($\Delta R^2 = +0.0333$)
5. `horas_presenca_diaria` ($\Delta R^2 = +0.0285$)

Os resultados mostram que a temperatura exterior e os sistemas elétricos de climatização/aquecimento de água são os fatores que mais influenciam o consumo mensal.

---

## Estrutura do Repositório

```text
├── trabalho.py           # Script principal com limpeza, comparação de modelos, previsão e LOFO
├── solucao.ipynb         # Notebook com o fluxo completo, análises e gráficos
├── consumos_estimados.csv # Saída final com 30.000 previsões (coluna consumo_kwh)
├── dataset.csv           # Base de treino/validação (70.000 linhas)
├── just_features.csv     # Base para previsão final (30.000 linhas)
└── README.md             # Documentação do projeto
```

## Como Executar

1. Certifique-se de ter Python 3.10+ instalado com as bibliotecas `numpy`, `pandas`, `matplotlib` e `scikit-learn`.
2. Coloque os ficheiros `dataset.csv` e `just_features.csv` na raiz do projeto.
3. Abra o notebook `solucao.ipynb` e execute todas as células do início ao fim (**Restart Kernel and Run All**).